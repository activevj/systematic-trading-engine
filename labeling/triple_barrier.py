"""Triple-barrier labeling for detected setups.

Labels ARE intentionally forward-looking: they describe the *outcome* of a
trade entry, not a feature known at the decision bar.  The no-lookahead rule
applies to features/signals only (see .cursor/rules/no-lookahead.mdc).

For each detection the labeler starts at the bar immediately after the trigger
and walks forward until one of three barriers is touched:

  1. Target barrier  — detection.target_ref; win  (label = 1)
  2. Stop barrier    — detection.stop_ref;   loss (label = 0)
  3. Vertical (time) — params["max_bars"] bars; label by return sign

Long directions check bar *highs* for the target and bar *lows* for the stop
so that any intrabar touch is captured.  Short is the mirror.

If both barriers are touched on the same bar the *stop* takes priority
(conservative / realistic for live execution).

If the trigger bar is the last bar in `bars` (no forward data at all) the row
is returned with label=NaN and bars_held=0 so the caller can filter or handle
it without a crash.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_PARAMS: dict[str, Any] = {
    "max_bars": 20,
}

_NEW_COLS: list[str] = ["label", "realized_return", "r_multiple", "bars_held", "exit_barrier"]


def _label_one(
    direction: str,
    entry_close: float,
    target: float,
    stop: float,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    max_bars: int,
) -> tuple[float, float, float, int, str]:
    """Walk forward and return (label, realized_return, r_multiple, bars_held, exit_barrier).

    Args:
        direction:    ``"long"`` or ``"short"``.
        entry_close:  Close price at the trigger bar (entry reference).
        target:       Target barrier price.
        stop:         Stop barrier price.
        highs:        Bar highs from trigger+1 onward (may be shorter than max_bars).
        lows:         Bar lows  from trigger+1 onward.
        closes:       Bar closes from trigger+1 onward.
        max_bars:     Maximum bars to hold before the vertical barrier fires.
    """
    n = min(len(highs), max_bars)

    label: float = float("nan")
    exit_price: float = float("nan")
    exit_idx: int = 0        # offset into the forward slice
    barrier: str = "time"

    for i in range(n):
        h, lo = highs[i], lows[i]
        if direction == "long":
            stop_hit = lo <= stop
            target_hit = h >= target
        else:
            stop_hit = h >= stop
            target_hit = lo <= target

        if stop_hit:
            label, exit_price, exit_idx, barrier = 0.0, stop, i, "stop"
            break
        if target_hit:
            label, exit_price, exit_idx, barrier = 1.0, target, i, "target"
            break
    else:
        # Vertical barrier: use close of last available bar.
        last = n - 1
        if last < 0:
            # No forward bars at all.
            return float("nan"), float("nan"), float("nan"), 0, "none"
        exit_price = closes[last]
        exit_idx = last
        barrier = "time"
        if direction == "long":
            label = 1.0 if exit_price > entry_close else 0.0
        else:
            label = 1.0 if exit_price < entry_close else 0.0

    # --- metrics ---
    if direction == "long":
        realized_return = (exit_price - entry_close) / entry_close
    else:
        realized_return = (entry_close - exit_price) / entry_close

    risk = abs(entry_close - stop) / entry_close
    r_multiple = realized_return / risk if risk > 0 else float("nan")
    bars_held = exit_idx + 1  # trigger+1 .. trigger+1+exit_idx, inclusive

    return label, realized_return, r_multiple, bars_held, barrier


def label_setups(
    detections: pd.DataFrame,
    bars: pd.DataFrame,
    params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Attach triple-barrier labels to every row in *detections*.

    Args:
        detections: Output of ``detection.double_top.detect`` — one row per signal.
        bars:       The original OHLC DataFrame passed to the detector (same index
                    alignment, i.e. integer bar positions in *detections* map into
                    ``bars.iloc[...]``).
        params:     Labeling parameters; missing keys fall back to
                    :data:`DEFAULT_PARAMS`.

    Returns:
        A copy of *detections* with the five extra columns defined in
        :data:`_NEW_COLS`.  Rows are returned in the same order as *detections*.
    """
    merged: dict[str, Any] = {**DEFAULT_PARAMS, **(params or {})}
    max_bars = int(merged["max_bars"])

    highs_all = bars["high"].to_numpy(dtype=float)
    lows_all = bars["low"].to_numpy(dtype=float)
    closes_all = bars["close"].to_numpy(dtype=float)
    n_bars = len(bars)

    labels: list[float] = []
    returns: list[float] = []
    r_mults: list[float] = []
    bars_held_list: list[int] = []
    barriers: list[str] = []

    for _, row in detections.iterrows():
        trigger = int(row["trigger_idx"])
        direction = str(row["direction"])
        target = float(row["target_ref"])
        stop = float(row["stop_ref"])

        entry_close = closes_all[trigger]
        start = trigger + 1

        if start >= n_bars:
            # No forward bars: graceful fallback.
            labels.append(float("nan"))
            returns.append(float("nan"))
            r_mults.append(float("nan"))
            bars_held_list.append(0)
            barriers.append("none")
            continue

        # Slice forward bars up to max_bars (or end of data).
        end = min(start + max_bars, n_bars)
        h_slice = highs_all[start:end]
        l_slice = lows_all[start:end]
        c_slice = closes_all[start:end]

        lbl, ret, rm, bh, bar_name = _label_one(
            direction, entry_close, target, stop,
            h_slice, l_slice, c_slice, max_bars,
        )
        labels.append(lbl)
        returns.append(ret)
        r_mults.append(rm)
        bars_held_list.append(bh)
        barriers.append(bar_name)

    result = detections.copy()
    result["label"] = labels
    result["realized_return"] = returns
    result["r_multiple"] = r_mults
    result["bars_held"] = bars_held_list
    result["exit_barrier"] = barriers
    return result

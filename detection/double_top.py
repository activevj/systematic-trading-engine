"""Causal double-top / double-bottom reversal detector.

Detection ONLY: no labeling, backtesting, or execution. The detector emits one
row per confirmed signal at the bar where the neckline break is confirmed.

Look-ahead policy (see .cursor/rules/no-lookahead.mdc):
A swing high at bar ``i`` is confirmed by comparing the window ``[i-K, i+K]``,
so it cannot be *known* until bar ``i+K``. We therefore only allow a signal to
fire on a bar ``t`` once the second peak ``P2`` is usable (``t >= i2 + K``).
This guarantees that re-running ``detect`` on ``df.iloc[:t+1]`` reproduces the
identical signal and that no emitted record references a bar index later than
``t``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_PARAMS: dict[str, Any] = {
    "swing_lookback": 3,
    "price_tol": 0.005,
    "min_sep": 5,
    "max_sep": 50,
    "min_depth": 0.01,
}

OUTPUT_COLUMNS: list[str] = [
    "signal_time",
    "pattern",
    "direction",
    "p1_idx",
    "neckline_idx",
    "p2_idx",
    "trigger_idx",
    "neckline_price",
    "peak_price",
    "pattern_height",
    "stop_ref",
    "target_ref",
]


def _confirmed_swing_highs(high: np.ndarray, k: int) -> list[int]:
    """Indices ``i`` with ``high[i] == max(high[i-k : i+k+1])`` (full window)."""
    n = high.shape[0]
    out: list[int] = []
    for i in range(k, n - k):
        if high[i] == high[i - k : i + k + 1].max():
            out.append(i)
    return out


def _confirmed_swing_lows(low: np.ndarray, k: int) -> list[int]:
    """Indices ``i`` with ``low[i] == min(low[i-k : i+k+1])`` (full window)."""
    n = low.shape[0]
    out: list[int] = []
    for i in range(k, n - k):
        if low[i] == low[i - k : i + k + 1].min():
            out.append(i)
    return out


def _first_trigger(close: np.ndarray, start: int, level: float, *, below: bool) -> int | None:
    """First bar ``t >= start`` whose close breaks ``level`` (below or above)."""
    n = close.shape[0]
    for t in range(start, n):
        if (close[t] < level) if below else (close[t] > level):
            return t
    return None


def _detect_double_top(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    timestamp: pd.Series,
    k: int,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    price_tol = float(params["price_tol"])
    min_sep = int(params["min_sep"])
    max_sep = int(params["max_sep"])
    min_depth = float(params["min_depth"])

    signals: list[dict[str, Any]] = []
    peaks = _confirmed_swing_highs(high, k)

    for a in range(len(peaks) - 1):
        i1, i2 = peaks[a], peaks[a + 1]
        sep = i2 - i1
        if not (min_sep <= sep <= max_sep):
            continue

        h1, h2 = float(high[i1]), float(high[i2])
        if abs(h1 - h2) / h1 > price_tol:
            continue

        # Neckline = lowest low strictly between the two peaks.
        interior = low[i1 + 1 : i2]
        if interior.size == 0:
            continue
        neckline_idx = i1 + 1 + int(interior.argmin())
        neckline_price = float(low[neckline_idx])

        if (min(h1, h2) - neckline_price) / neckline_price < min_depth:
            continue

        # P2 is only usable from i2 + k; the trigger must also be strictly > i2.
        start = i2 + max(k, 1)
        trigger = _first_trigger(close, start, neckline_price, below=True)
        if trigger is None:
            continue

        peak_price = max(h1, h2)
        pattern_height = peak_price - neckline_price
        signals.append(
            {
                "signal_time": timestamp.iloc[trigger],
                "pattern": "double_top",
                "direction": "short",
                "p1_idx": i1,
                "neckline_idx": neckline_idx,
                "p2_idx": i2,
                "trigger_idx": trigger,
                "neckline_price": neckline_price,
                "peak_price": peak_price,
                "pattern_height": pattern_height,
                "stop_ref": peak_price,
                "target_ref": neckline_price - pattern_height,
            }
        )

    return signals


def _detect_double_bottom(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    timestamp: pd.Series,
    k: int,
    params: dict[str, Any],
) -> list[dict[str, Any]]:
    price_tol = float(params["price_tol"])
    min_sep = int(params["min_sep"])
    max_sep = int(params["max_sep"])
    min_depth = float(params["min_depth"])

    signals: list[dict[str, Any]] = []
    troughs = _confirmed_swing_lows(low, k)

    for a in range(len(troughs) - 1):
        i1, i2 = troughs[a], troughs[a + 1]
        sep = i2 - i1
        if not (min_sep <= sep <= max_sep):
            continue

        l1, l2 = float(low[i1]), float(low[i2])
        if abs(l1 - l2) / l1 > price_tol:
            continue

        # Neckline = highest high strictly between the two troughs.
        interior = high[i1 + 1 : i2]
        if interior.size == 0:
            continue
        neckline_idx = i1 + 1 + int(interior.argmax())
        neckline_price = float(high[neckline_idx])

        if (neckline_price - max(l1, l2)) / neckline_price < min_depth:
            continue

        start = i2 + max(k, 1)
        trigger = _first_trigger(close, start, neckline_price, below=False)
        if trigger is None:
            continue

        # "peak_price" holds the pattern's price extreme: the trough for a bottom.
        trough_price = min(l1, l2)
        pattern_height = neckline_price - trough_price
        signals.append(
            {
                "signal_time": timestamp.iloc[trigger],
                "pattern": "double_bottom",
                "direction": "long",
                "p1_idx": i1,
                "neckline_idx": neckline_idx,
                "p2_idx": i2,
                "trigger_idx": trigger,
                "neckline_price": neckline_price,
                "peak_price": trough_price,
                "pattern_height": pattern_height,
                "stop_ref": trough_price,
                "target_ref": neckline_price + pattern_height,
            }
        )

    return signals


def detect(df: pd.DataFrame, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Detect double-top and double-bottom signals on an OHLC series.

    Args:
        df: Ascending-by-time frame with columns ``timestamp, open, high, low,
            close, volume``.
        params: Detector parameters; missing keys fall back to
            :data:`DEFAULT_PARAMS`.

    Returns:
        One row per detected signal using :data:`OUTPUT_COLUMNS`. Index columns
        are integer bar positions into ``df``; rows are sorted by trigger bar.
    """
    merged: dict[str, Any] = {**DEFAULT_PARAMS, **(params or {})}
    k = int(merged["swing_lookback"])

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    timestamp = df["timestamp"].reset_index(drop=True)

    rows: list[dict[str, Any]] = []
    rows.extend(_detect_double_top(high, low, close, timestamp, k, merged))
    rows.extend(_detect_double_bottom(high, low, close, timestamp, k, merged))

    result = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    if not result.empty:
        result = result.sort_values("trigger_idx").reset_index(drop=True)
    return result

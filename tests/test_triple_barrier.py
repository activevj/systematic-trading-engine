"""Tests for labeling/triple_barrier.py.

Each test builds a minimal synthetic OHLC frame and a hand-crafted detections
row so that the expected barrier hit is unambiguous.

Entry price is always the close at the trigger bar.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest

from labeling.triple_barrier import label_setups

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _bars(
    highs: list[float],
    lows: list[float],
    closes: list[float],
) -> pd.DataFrame:
    """Build a minimal OHLC frame (opens == closes for simplicity)."""
    n = len(highs)
    assert len(lows) == n and len(closes) == n
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="D"),
            "open": closes,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [1_000] * n,
        }
    )


def _detection(
    *,
    trigger_idx: int,
    direction: str,
    target_ref: float,
    stop_ref: float,
) -> pd.DataFrame:
    """Return a single-row detections frame with the fields labeler reads."""
    return pd.DataFrame(
        [
            {
                "signal_time": pd.Timestamp("2024-01-01"),
                "pattern": "double_bottom" if direction == "long" else "double_top",
                "direction": direction,
                "p1_idx": 0,
                "neckline_idx": 1,
                "p2_idx": 2,
                "trigger_idx": trigger_idx,
                "neckline_price": 100.0,
                "peak_price": 90.0 if direction == "long" else 110.0,
                "pattern_height": 10.0,
                "stop_ref": stop_ref,
                "target_ref": target_ref,
            }
        ]
    )


# ---------------------------------------------------------------------------
# Test 1 — Long clearly hits target first
# ---------------------------------------------------------------------------

def test_long_target_hit() -> None:
    # entry_close = 100 (trigger bar 5)
    # target = 115, stop = 85
    # bar 6: high = 120 -> target touched first
    highs  = [100]*5 + [100, 120, 100, 100, 100, 100]
    lows   = [100]*5 + [100,  98,  98,  98,  98,  98]
    closes = [100]*5 + [100, 110, 105, 103, 102, 101]
    df = _bars(highs, lows, closes)
    det = _detection(trigger_idx=5, direction="long", target_ref=115.0, stop_ref=85.0)

    result = label_setups(det, df, params={"max_bars": 20})
    row = result.iloc[0]

    assert row["label"] == 1.0
    assert row["exit_barrier"] == "target"
    assert row["bars_held"] == 1
    # realized_return = (115 - 100) / 100 = 0.15
    assert abs(row["realized_return"] - 0.15) < 1e-9
    # risk = (100 - 85) / 100 = 0.15; r_multiple = 0.15 / 0.15 = 1.0
    assert abs(row["r_multiple"] - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# Test 2 — Long hits stop first
# ---------------------------------------------------------------------------

def test_long_stop_hit() -> None:
    # entry_close = 100 (trigger bar 5)
    # target = 130, stop = 85
    # bar 6: low = 83 -> stop hit
    highs  = [100]*5 + [100,  95,  95,  95,  95,  95]
    lows   = [100]*5 + [100,  83,  88,  88,  88,  88]
    closes = [100]*5 + [100,  90,  92,  93,  94,  95]
    df = _bars(highs, lows, closes)
    det = _detection(trigger_idx=5, direction="long", target_ref=130.0, stop_ref=85.0)

    result = label_setups(det, df, params={"max_bars": 20})
    row = result.iloc[0]

    assert row["label"] == 0.0
    assert row["exit_barrier"] == "stop"
    assert row["bars_held"] == 1
    # realized_return = (85 - 100) / 100 = -0.15
    assert abs(row["realized_return"] - (-0.15)) < 1e-9
    # risk = 0.15; r_multiple = -1.0
    assert abs(row["r_multiple"] - (-1.0)) < 1e-9


# ---------------------------------------------------------------------------
# Test 3 — Time limit fires; labeled by return sign
# ---------------------------------------------------------------------------

def test_time_limit_favorable() -> None:
    # entry_close = 100 (trigger bar 0)
    # target = 200, stop = 10 (unreachably far)
    # max_bars = 5; price drifts up gently -> close at bar 5 = 108 > 100 -> label 1
    n = 6
    highs  = [100, 103, 105, 107, 108, 109]
    lows   = [100, 101, 102, 103, 104, 105]
    closes = [100, 102, 104, 106, 107, 108]
    df = _bars(highs, lows, closes)
    det = _detection(trigger_idx=0, direction="long", target_ref=200.0, stop_ref=10.0)

    result = label_setups(det, df, params={"max_bars": 5})
    row = result.iloc[0]

    assert row["exit_barrier"] == "time"
    assert row["label"] == 1.0
    assert row["bars_held"] == 5
    # realized_return = (108 - 100) / 100 = 0.08
    assert abs(row["realized_return"] - 0.08) < 1e-9


def test_time_limit_unfavorable() -> None:
    # Exactly the same structure but price drifts DOWN -> label 0
    highs  = [100,  99,  98,  97,  96,  95]
    lows   = [100,  97,  96,  95,  94,  93]
    closes = [100,  98,  97,  96,  95,  94]
    df = _bars(highs, lows, closes)
    det = _detection(trigger_idx=0, direction="long", target_ref=200.0, stop_ref=10.0)

    result = label_setups(det, df, params={"max_bars": 5})
    row = result.iloc[0]

    assert row["exit_barrier"] == "time"
    assert row["label"] == 0.0


# ---------------------------------------------------------------------------
# Test 4 — Short direction mirror
# ---------------------------------------------------------------------------

def test_short_target_hit() -> None:
    # entry_close = 100 (trigger bar 5)
    # For a double-top short: target is below (e.g. 85), stop is above (e.g. 115)
    # bar 6: low = 83 -> target hit first
    highs  = [100]*5 + [100,  98,  98,  98,  98,  98]
    lows   = [100]*5 + [100,  83,  88,  88,  88,  88]
    closes = [100]*5 + [100,  90,  92,  93,  94,  95]
    df = _bars(highs, lows, closes)
    det = _detection(trigger_idx=5, direction="short", target_ref=85.0, stop_ref=115.0)

    result = label_setups(det, df, params={"max_bars": 20})
    row = result.iloc[0]

    assert row["label"] == 1.0
    assert row["exit_barrier"] == "target"
    assert row["bars_held"] == 1
    # realized_return = (100 - 85) / 100 = 0.15
    assert abs(row["realized_return"] - 0.15) < 1e-9


def test_short_stop_hit() -> None:
    # entry_close = 100 (trigger bar 5); stop at 115, target at 70
    # bar 6: high = 118 -> stop triggered
    highs  = [100]*5 + [100, 118, 110, 110, 110, 110]
    lows   = [100]*5 + [100, 102, 104, 105, 106, 107]
    closes = [100]*5 + [100, 108, 106, 105, 104, 103]
    df = _bars(highs, lows, closes)
    det = _detection(trigger_idx=5, direction="short", target_ref=70.0, stop_ref=115.0)

    result = label_setups(det, df, params={"max_bars": 20})
    row = result.iloc[0]

    assert row["label"] == 0.0
    assert row["exit_barrier"] == "stop"
    # realized_return = (100 - 115) / 100 = -0.15
    assert abs(row["realized_return"] - (-0.15)) < 1e-9


# ---------------------------------------------------------------------------
# Test 5 — Detection at end of data: graceful, no crash
# ---------------------------------------------------------------------------

def test_near_end_of_data_no_crash() -> None:
    # 6-bar frame; trigger_idx = 5 (last bar) -> no forward bars at all.
    highs  = [100]*6
    lows   = [100]*6
    closes = [100]*6
    df = _bars(highs, lows, closes)
    det = _detection(trigger_idx=5, direction="long", target_ref=120.0, stop_ref=80.0)

    result = label_setups(det, df, params={"max_bars": 20})
    row = result.iloc[0]

    assert math.isnan(row["label"])
    assert row["bars_held"] == 0
    assert row["exit_barrier"] == "none"


def test_near_end_partial_bars_no_crash() -> None:
    # trigger_idx = 4, max_bars = 20, but only 1 forward bar exists (bar 5).
    # target and stop both unreachable -> vertical barrier fires on bar 5.
    highs  = [100]*5 + [102]
    lows   = [100]*5 + [ 99]
    closes = [100]*5 + [101]
    df = _bars(highs, lows, closes)
    det = _detection(trigger_idx=4, direction="long", target_ref=200.0, stop_ref=10.0)

    result = label_setups(det, df, params={"max_bars": 20})
    row = result.iloc[0]

    assert row["exit_barrier"] == "time"
    assert row["bars_held"] == 1
    assert row["label"] == 1.0   # close 101 > entry 100

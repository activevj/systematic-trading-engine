"""Tests for the causal double-top / double-bottom detector.

Each synthetic series is built from explicit monotonic up/down legs so that the
only confirmed swings are the intended peaks/troughs (flat highs would create
ties and spurious swings).
"""

from __future__ import annotations

import pandas as pd

from detection.double_top import detect

INDEX_COLUMNS: list[str] = ["p1_idx", "neckline_idx", "p2_idx", "trigger_idx"]


def _make_df(
    highs: list[float],
    lows: list[float],
    closes: list[float],
    start: str = "2024-01-01",
) -> pd.DataFrame:
    n = len(highs)
    assert len(lows) == n and len(closes) == n
    return pd.DataFrame(
        {
            "timestamp": pd.date_range(start, periods=n, freq="D"),
            "open": closes,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [1_000] * n,
        }
    )


def _double_top_df() -> pd.DataFrame:
    # Peaks at bars 5 and 12 (both high == 111), trough/neckline low == 100 at
    # bar 8, and the close first breaks below 100 at bar 16 (>= i2 + K = 15).
    highs = [
        101, 103, 105, 107, 109, 111, 108, 105, 102, 104, 106, 108,
        111, 108, 105, 103, 101, 99, 97, 95, 93, 91,
    ]
    lows = [h - 2 for h in highs]
    closes = [h - 1 for h in highs]
    closes[16] = 99  # neckline break (low[16] == 99, so still valid OHLC)
    return _make_df(highs, lows, closes)


def _double_bottom_df() -> pd.DataFrame:
    # Troughs at bars 5 and 12 (both low == 89), neckline high == 100 at bar 8,
    # and the close first breaks above 100 at bar 17 (>= i2 + K = 15).
    lows = [
        99, 97, 95, 93, 91, 89, 92, 95, 98, 96, 94, 92,
        89, 92, 95, 97, 99, 101, 103, 105, 107, 109,
    ]
    highs = [low + 2 for low in lows]
    closes = [low + 1 for low in lows]
    return _make_df(highs, lows, closes)


def test_double_top_detected_with_correct_trigger() -> None:
    result = detect(_double_top_df())

    tops = result[result["pattern"] == "double_top"]
    assert len(tops) == 1
    row = tops.iloc[0]

    assert row["direction"] == "short"
    assert int(row["p1_idx"]) == 5
    assert int(row["neckline_idx"]) == 8
    assert int(row["p2_idx"]) == 12
    assert int(row["trigger_idx"]) == 16
    assert row["neckline_price"] == 100.0
    assert row["peak_price"] == 111.0
    assert row["pattern_height"] == 11.0
    assert row["stop_ref"] == 111.0
    assert row["target_ref"] == 89.0
    assert row["signal_time"] == pd.Timestamp("2024-01-17")


def test_double_bottom_detected() -> None:
    result = detect(_double_bottom_df())

    bottoms = result[result["pattern"] == "double_bottom"]
    assert len(bottoms) == 1
    row = bottoms.iloc[0]

    assert row["direction"] == "long"
    assert int(row["p1_idx"]) == 5
    assert int(row["neckline_idx"]) == 8
    assert int(row["p2_idx"]) == 12
    assert int(row["trigger_idx"]) == 17
    assert row["neckline_price"] == 100.0
    assert row["peak_price"] == 89.0  # pattern extreme (trough) for a bottom
    assert row["pattern_height"] == 11.0
    assert row["stop_ref"] == 89.0
    assert row["target_ref"] == 111.0


def test_no_signal_on_monotonic_uptrend() -> None:
    n = 40
    highs = [100.0 + i for i in range(n)]
    lows = [h - 1 for h in highs]
    closes = [h - 0.5 for h in highs]
    result = detect(_make_df(highs, lows, closes))
    assert result.empty


def test_causality_truncated_reruns_match() -> None:
    for df in (_double_top_df(), _double_bottom_df()):
        full = detect(df)
        assert not full.empty

        for _, signal in full.iterrows():
            t = int(signal["trigger_idx"])

            # No record may reference a bar later than its own trigger bar.
            for col in INDEX_COLUMNS:
                assert int(signal[col]) <= t

            # Re-running on data only up to and including bar t is identical.
            rerun = detect(df.iloc[: t + 1])
            same = rerun[rerun["trigger_idx"] == t]
            assert len(same) == 1
            reproduced = same.iloc[0]

            for col in full.columns:
                assert reproduced[col] == signal[col]
            assert int(rerun[INDEX_COLUMNS].to_numpy().max()) <= t


def _double_top_df_with_p2_high(p2_high: float) -> pd.DataFrame:
    df = _double_top_df()
    highs = df["high"].astype(float).tolist()
    highs[12] = p2_high
    lows = [h - 2 for h in highs]
    closes = [h - 1 for h in highs]
    closes[16] = 99
    return _make_df(highs, lows, closes)


def test_price_tol_boundary() -> None:
    # Just inside tolerance: |111 - 110.5| / 111 == 0.0045 <= 0.005 -> matched.
    matched = detect(_double_top_df_with_p2_high(110.5))
    assert (matched["pattern"] == "double_top").sum() == 1

    # Just outside tolerance: |111 - 110.4| / 111 == 0.0054 > 0.005 -> rejected.
    rejected = detect(_double_top_df_with_p2_high(110.4))
    assert (rejected["pattern"] == "double_top").sum() == 0

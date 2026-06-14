"""Tests for backtest/baseline.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from backtest.baseline import run_backtest


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_labeled(
    directions: list[str],
    realized_returns: list[float],
    r_multiples: list[float],
    labels: list[float | None],
    signal_times: list[str] | None = None,
) -> pd.DataFrame:
    """Build a minimal labeled frame with only the columns run_backtest reads."""
    n = len(directions)
    if signal_times is None:
        signal_times = [f"2024-01-{i+1:02d}" for i in range(n)]
    return pd.DataFrame(
        {
            "signal_time": pd.to_datetime(signal_times),
            "direction": directions,
            "realized_return": realized_returns,
            "r_multiple": r_multiples,
            "label": [float("nan") if v is None else float(v) for v in labels],
        }
    )


# ---------------------------------------------------------------------------
# Test 1 — Metrics computed correctly
# ---------------------------------------------------------------------------

def test_metrics_computed_correctly() -> None:
    # 4 trades, zero cost so net == gross:
    #   trade 0: long  win   +0.10
    #   trade 1: long  loss  -0.05
    #   trade 2: short win   +0.08
    #   trade 3: short loss  -0.04
    labeled = _make_labeled(
        directions=     ["long", "long",  "short", "short"],
        realized_returns=[0.10,  -0.05,    0.08,   -0.04],
        r_multiples=    [1.0,   -0.5,     0.8,    -0.4],
        labels=         [1,      0,        1,       0],
    )
    result = run_backtest(labeled, {"cost_per_trade": 0.0})
    ov = result["overall"]

    assert ov["n_trades"] == 4
    assert abs(ov["win_rate"] - 0.5) < 1e-9
    assert abs(ov["avg_win"]  - 0.09) < 1e-9     # (0.10 + 0.08) / 2
    assert abs(ov["avg_loss"] - (-0.045)) < 1e-9  # (-0.05 + -0.04) / 2
    assert abs(ov["expectancy"] - 0.0225) < 1e-9  # (0.10 - 0.05 + 0.08 - 0.04) / 4
    # profit_factor = (0.10 + 0.08) / (0.05 + 0.04) = 0.18 / 0.09 = 2.0
    assert abs(ov["profit_factor"] - 2.0) < 1e-9
    assert abs(ov["total_return"] - 0.09) < 1e-9


def test_long_short_split_matches_filtered_subsets() -> None:
    labeled = _make_labeled(
        directions=      ["long", "long",  "short", "short"],
        realized_returns=[ 0.10,  -0.05,    0.08,   -0.04],
        r_multiples=     [ 1.0,   -0.5,     0.8,    -0.4],
        labels=          [ 1,      0,        1,       0],
    )
    result = run_backtest(labeled, {"cost_per_trade": 0.0})

    assert result["long"]["n_trades"] == 2
    assert result["short"]["n_trades"] == 2
    # Long total = 0.10 - 0.05 = 0.05
    assert abs(result["long"]["total_return"] - 0.05) < 1e-9
    # Short total = 0.08 - 0.04 = 0.04
    assert abs(result["short"]["total_return"] - 0.04) < 1e-9


# ---------------------------------------------------------------------------
# Test 2 — Costs are subtracted (net < gross)
# ---------------------------------------------------------------------------

def test_cost_subtracted() -> None:
    labeled = _make_labeled(
        directions=      ["long", "long"],
        realized_returns=[ 0.05,   0.05],
        r_multiples=     [ 1.0,    1.0],
        labels=          [ 1,      1],
    )
    cost = 0.001
    result_gross = run_backtest(labeled, {"cost_per_trade": 0.0})
    result_net   = run_backtest(labeled, {"cost_per_trade": cost})

    gross_exp = result_gross["overall"]["expectancy"]
    net_exp   = result_net["overall"]["expectancy"]

    assert net_exp < gross_exp
    assert abs(gross_exp - net_exp - cost) < 1e-9


# ---------------------------------------------------------------------------
# Test 3 — Empty / all-NaN input -> zeros, no crash
# ---------------------------------------------------------------------------

def test_empty_input_no_crash() -> None:
    empty = _make_labeled([], [], [], [])
    result = run_backtest(empty)
    ov = result["overall"]
    assert ov["n_trades"] == 0
    assert ov["win_rate"] == 0.0
    assert ov["total_return"] == 0.0
    assert result["equity_curve"].empty


def test_all_nan_labels_no_crash() -> None:
    labeled = _make_labeled(
        directions=      ["long", "short"],
        realized_returns=[ 0.05,  -0.03],
        r_multiples=     [ 1.0,   -0.5],
        labels=          [None,   None],   # all NaN
    )
    result = run_backtest(labeled)
    assert result["overall"]["n_trades"] == 0
    assert result["equity_curve"].empty


# ---------------------------------------------------------------------------
# Test 4 — Equity curve length == number of valid trades
# ---------------------------------------------------------------------------

def test_equity_curve_length_equals_n_trades() -> None:
    labeled = _make_labeled(
        directions=      ["long", "short", "long", "short", "long"],
        realized_returns=[ 0.05,  -0.02,   0.03,  -0.01,   0.04],
        r_multiples=     [ 1.0,   -0.5,    0.6,   -0.2,    0.8],
        labels=          [ 1,      0,       1,      0,       1],
    )
    result = run_backtest(labeled, {"cost_per_trade": 0.0})
    n = result["overall"]["n_trades"]
    assert len(result["equity_curve"]) == n


def test_equity_curve_final_value_equals_total_return() -> None:
    labeled = _make_labeled(
        directions=      ["long", "short", "long"],
        realized_returns=[ 0.05,  -0.02,   0.03],
        r_multiples=     [ 1.0,   -0.4,    0.6],
        labels=          [ 1,      0,       1],
    )
    result = run_backtest(labeled, {"cost_per_trade": 0.0})
    assert abs(result["equity_curve"].iloc[-1] - result["overall"]["total_return"]) < 1e-9


# ---------------------------------------------------------------------------
# Test 5 — Max drawdown is non-negative and <= abs(min equity)
# ---------------------------------------------------------------------------

def test_max_drawdown_non_negative() -> None:
    labeled = _make_labeled(
        directions=      ["long", "long", "long"],
        realized_returns=[ 0.05,  -0.10,  0.03],
        r_multiples=     [ 1.0,   -2.0,   0.6],
        labels=          [ 1,      0,      1],
    )
    result = run_backtest(labeled, {"cost_per_trade": 0.0})
    dd = result["overall"]["max_drawdown"]
    assert dd >= 0.0
    # The equity goes: 0 -> 0.05 -> -0.05 -> -0.02; peak=0.05, trough=-0.05, dd=0.10
    assert abs(dd - 0.10) < 1e-9

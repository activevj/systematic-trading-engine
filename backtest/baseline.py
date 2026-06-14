"""Baseline backtest: aggregate triple-barrier labeled trades into performance metrics.

No ML, no parameter fitting — a straight statistical summary of the raw
double-top / double-bottom rule on the supplied labeled detections.

Walk-forward / purged CV comes in once params are tuned or an ML model is added.

Equity-curve convention
-----------------------
Trades are ordered by ``signal_time``.  The equity curve is the *cumulative sum*
of ``net_return`` values, starting from 0.  ``max_drawdown`` is the largest
peak-to-trough drop (in return units, not percentage of capital).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

DEFAULT_PARAMS: dict[str, Any] = {
    "cost_per_trade": 0.0010,   # 10 bps round trip (brokerage + slippage)
}

# Keys present in every metrics sub-dict.
METRIC_KEYS: list[str] = [
    "n_trades",
    "win_rate",
    "avg_win",
    "avg_loss",
    "expectancy",
    "profit_factor",
    "avg_r_multiple",
    "total_return",
    "max_drawdown",
]


def _equity_max_drawdown(net_returns: np.ndarray) -> tuple[np.ndarray, float]:
    """Return (equity_curve, max_drawdown) from an ordered array of net returns."""
    equity = np.concatenate([[0.0], np.cumsum(net_returns)])
    peak = np.maximum.accumulate(equity)
    drawdown = peak - equity
    return equity[1:], float(drawdown.max())   # strip the leading 0 sentinel


def _compute_metrics(net_returns: np.ndarray, r_multiples: np.ndarray) -> dict[str, Any]:
    """Compute scalar performance metrics for an array of net returns."""
    n = len(net_returns)
    if n == 0:
        return {k: 0.0 for k in METRIC_KEYS}

    wins = net_returns[net_returns > 0]
    losses = net_returns[net_returns <= 0]

    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(abs(losses.sum())) if len(losses) else 0.0

    if gross_loss > 0:
        profit_factor = gross_win / gross_loss
    elif gross_win > 0:
        profit_factor = float("inf")
    else:
        profit_factor = 0.0

    _, max_dd = _equity_max_drawdown(net_returns)

    valid_rm = r_multiples[np.isfinite(r_multiples)]

    return {
        "n_trades": n,
        "win_rate": float(len(wins) / n),
        "avg_win": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss": float(losses.mean()) if len(losses) else 0.0,
        "expectancy": float(net_returns.mean()),
        "profit_factor": profit_factor,
        "avg_r_multiple": float(valid_rm.mean()) if len(valid_rm) else float("nan"),
        "total_return": float(net_returns.sum()),
        "max_drawdown": max_dd,
    }


def run_backtest(
    labeled: pd.DataFrame,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate labeled trades into performance metrics.

    Args:
        labeled: Output of ``labeling.triple_barrier.label_setups`` — must have
                 columns ``signal_time``, ``direction``, ``realized_return``,
                 ``r_multiple``, ``label``.
        params:  Backtest parameters; missing keys fall back to
                 :data:`DEFAULT_PARAMS`.

    Returns:
        Dict with keys ``"overall"``, ``"long"``, ``"short"`` (each a metrics
        sub-dict) and ``"equity_curve"`` (a ``pd.Series`` of cumulative net
        return indexed by ``signal_time``).
    """
    merged: dict[str, Any] = {**DEFAULT_PARAMS, **(params or {})}
    cost = float(merged["cost_per_trade"])

    # Drop rows with no forward data.
    valid = labeled.dropna(subset=["label"]).copy()
    valid = valid.sort_values("signal_time").reset_index(drop=True)

    valid["net_return"] = valid["realized_return"] - cost

    def _slice_metrics(df: pd.DataFrame) -> dict[str, Any]:
        net = df["net_return"].to_numpy(dtype=float)
        rm = df["r_multiple"].to_numpy(dtype=float)
        return _compute_metrics(net, rm)

    overall_metrics = _slice_metrics(valid)
    long_metrics = _slice_metrics(valid[valid["direction"] == "long"])
    short_metrics = _slice_metrics(valid[valid["direction"] == "short"])

    # Equity curve over all valid trades in time order.
    if len(valid):
        equity_values, _ = _equity_max_drawdown(valid["net_return"].to_numpy(dtype=float))
        equity_curve = pd.Series(
            equity_values,
            index=valid["signal_time"].values,
            name="equity",
        )
    else:
        equity_curve = pd.Series([], dtype=float, name="equity")

    return {
        "overall": overall_metrics,
        "long": long_metrics,
        "short": short_metrics,
        "equity_curve": equity_curve,
    }

"""Baseline backtest runner.

Pipeline:
  load_bars -> detect (tight params) -> label_setups -> run_backtest

Outputs:
  - Console metrics table (overall + long/short split)
  - equity_curve.png (saved and displayed)

Usage:
    python scripts/run_backtest.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from data.load_data import load_bars
from detection.double_top import detect
from labeling.triple_barrier import label_setups
from backtest.baseline import run_backtest

SOURCE   = "kite"
SYMBOL   = "NIFTY BANK"
INTERVAL = "5minute"
PERIOD   = "5y"
OUTPUT_PNG = Path(__file__).resolve().parent.parent / "equity_curve.png"

DETECT_PARAMS = {
    "swing_lookback": 3,
    "price_tol":      0.005,   # tight: default spec values
    "min_sep":        5,
    "max_sep":        50,
    "min_depth":      0.01,
}

LABEL_PARAMS   = {"max_bars": 20}
BACKTEST_PARAMS = {"cost_per_trade": 0.0010}


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def _fmt(v: object) -> str:
    if isinstance(v, float):
        if v != v:          # NaN
            return "   nan"
        if abs(v) == float("inf"):
            return "   inf" if v > 0 else "  -inf"
        if isinstance(v, float) and v == int(v) and abs(v) < 1e6:
            return f"{int(v):>6}"
        return f"{v:>8.4f}"
    return f"{v!s:>8}"


def _print_metrics(label: str, m: dict) -> None:
    print(f"\n  {label}")
    print(f"  {'':->40}")
    rows = [
        ("n_trades",       m["n_trades"]),
        ("win_rate",       f"{m['win_rate']:.1%}"),
        ("avg_win",        f"{m['avg_win']:.4f}"),
        ("avg_loss",       f"{m['avg_loss']:.4f}"),
        ("expectancy",     f"{m['expectancy']:.4f}"),
        ("profit_factor",  f"{m['profit_factor']:.3f}" if m['profit_factor'] != float('inf') else "inf"),
        ("avg_r_multiple", f"{m['avg_r_multiple']:.3f}" if str(m['avg_r_multiple']) != 'nan' else "nan"),
        ("total_return",   f"{m['total_return']:.4f}  ({m['total_return']*100:.2f}%)"),
        ("max_drawdown",   f"{m['max_drawdown']:.4f}  ({m['max_drawdown']*100:.2f}%)"),
    ]
    for name, val in rows:
        print(f"  {name:<20} {val}")


def _print_table(result: dict) -> None:
    print("\n" + "=" * 46)
    print(f"  BASELINE BACKTEST RESULTS  --  {SYMBOL} {INTERVAL} {PERIOD}")
    print("  Detection: tight defaults | Cost: 10 bps RT")
    print("=" * 46)
    _print_metrics("OVERALL", result["overall"])
    _print_metrics("LONG  (double bottom)", result["long"])
    _print_metrics("SHORT (double top)",    result["short"])
    print()


def _plot_equity(equity: pd.Series) -> None:
    if equity.empty:
        print("No trades to plot.")
        return

    fig, ax = plt.subplots(figsize=(14, 5))
    dates = pd.to_datetime(equity.index)
    ax.plot(dates, equity.values * 100, color="#1f77b4", linewidth=1.2)
    ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
    ax.fill_between(dates, equity.values * 100, 0,
                    where=(equity.values >= 0), alpha=0.15, color="green")
    ax.fill_between(dates, equity.values * 100, 0,
                    where=(equity.values < 0),  alpha=0.15, color="red")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30, ha="right")
    ax.set_title(f"^NSEBANK — Baseline Equity Curve (raw rule, tight params, 10 bps cost)")
    ax.set_ylabel("Cumulative Return (%)")
    ax.set_xlabel("Signal Time")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=150)
    print(f"Equity curve saved -> {OUTPUT_PNG}")

    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps"):
        plt.show()
    plt.close(fig)


def main() -> None:
    print(f"Loading bars: source={SOURCE!r}  symbol={SYMBOL!r}  interval={INTERVAL!r}  period={PERIOD!r}")
    bars = load_bars(symbol=SYMBOL, interval=INTERVAL, period=PERIOD, source=SOURCE)
    print(f"Loaded {len(bars)} bars")

    detections = detect(bars, DETECT_PARAMS)
    print(f"Detections: {len(detections)}")

    labeled = label_setups(detections, bars, LABEL_PARAMS)
    valid = labeled.dropna(subset=["label"])
    print(f"Labeled trades (with forward data): {len(valid)}")

    result = run_backtest(labeled, BACKTEST_PARAMS)

    _print_table(result)
    _plot_equity(result["equity_curve"])


if __name__ == "__main__":
    main()

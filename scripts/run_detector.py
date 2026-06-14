"""Visual detector run: download bars, detect patterns, print table, save plot.

Usage:
    python scripts/run_detector.py

Outputs:
    - Console table: signal_time, pattern, direction, neckline_price
    - detections.png  (also displayed via matplotlib if a display is available)
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly from repo root or scripts/ folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from data.load_data import load_bars
from detection.double_top import DEFAULT_PARAMS, detect

SOURCE   = "kite"
SYMBOL   = "NIFTY BANK"
INTERVAL = "5minute"
PERIOD   = "5y"
OUTPUT_PNG = Path(__file__).resolve().parent.parent / "detections.png"

# Slightly relaxed params to confirm the mechanism fires on real data.
# These are NOT tuned values — walk-forward optimisation comes later.
RUN_PARAMS = {
    **DEFAULT_PARAMS,
    "price_tol": 0.02,    # 2 % (default 0.5 %)
    "min_depth": 0.005,   # 0.5 % (default 1 %)
}


def _print_table(signals: pd.DataFrame) -> None:
    if signals.empty:
        print("\nNo detections found with current params.")
        return

    cols = ["signal_time", "pattern", "direction", "neckline_price"]
    display = signals[cols].copy()
    display["neckline_price"] = display["neckline_price"].map("{:.2f}".format)
    display["signal_time"] = display["signal_time"].astype(str)
    # Build a simple fixed-width table.
    header = f"{'signal_time':<22}{'pattern':<16}{'direction':<12}{'neckline_price':>14}"
    sep = "-" * len(header)
    print(f"\n{sep}")
    print(header)
    print(sep)
    for _, row in display.iterrows():
        print(
            f"{row['signal_time']:<22}{row['pattern']:<16}{row['direction']:<12}"
            f"{row['neckline_price']:>14}"
        )
    print(sep)
    print(f"\nTotal detections: {len(signals)}\n")


def _plot(df: pd.DataFrame, signals: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(18, 6))
    ax.plot(df["timestamp"], df["close"], color="#1f77b4", linewidth=0.9, label="Close")

    tops = signals[signals["pattern"] == "double_top"]
    bottoms = signals[signals["pattern"] == "double_bottom"]

    def _mark(idxs: list[int], color: str, marker: str, label: str, yoff: float) -> None:
        xs = df["timestamp"].iloc[idxs].values
        ys = df["close"].iloc[idxs].values
        ax.scatter(xs, ys + yoff, color=color, marker=marker, s=60, zorder=5, label=label)

    if not tops.empty:
        p1s = tops["p1_idx"].astype(int).tolist()
        p2s = tops["p2_idx"].astype(int).tolist()
        nks = tops["neckline_idx"].astype(int).tolist()
        trs = tops["trigger_idx"].astype(int).tolist()
        _mark(p1s + p2s, "red", "v", "Top peaks", 0)
        _mark(nks, "orange", "o", "Top neckline", 0)
        _mark(trs, "darkred", "x", "Top trigger", 0)

    if not bottoms.empty:
        p1s = bottoms["p1_idx"].astype(int).tolist()
        p2s = bottoms["p2_idx"].astype(int).tolist()
        nks = bottoms["neckline_idx"].astype(int).tolist()
        trs = bottoms["trigger_idx"].astype(int).tolist()
        _mark(p1s + p2s, "green", "^", "Bottom troughs", 0)
        _mark(nks, "lime", "o", "Bottom neckline", 0)
        _mark(trs, "darkgreen", "x", "Bottom trigger", 0)

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    plt.xticks(rotation=30, ha="right")
    ax.set_title(f"{SYMBOL} — Double Top / Bottom Detections ({PERIOD}, {INTERVAL})")
    ax.set_ylabel("Close Price")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_PNG, dpi=150)
    print(f"Plot saved -> {OUTPUT_PNG}")

    # Display only when a GUI backend is available (skips headless CI).
    if matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps"):
        plt.show()
    plt.close(fig)


def main() -> None:
    print(f"Loading bars: source={SOURCE!r}  symbol={SYMBOL!r}  interval={INTERVAL!r}  period={PERIOD!r}")
    df = load_bars(symbol=SYMBOL, interval=INTERVAL, period=PERIOD, source=SOURCE)
    print(f"Loaded {len(df)} bars  ({df['timestamp'].iloc[0].date()} to {df['timestamp'].iloc[-1].date()})")

    print(f"Running detector with params: {RUN_PARAMS}")
    signals = detect(df, RUN_PARAMS)

    _print_table(signals)
    _plot(df, signals)


if __name__ == "__main__":
    main()

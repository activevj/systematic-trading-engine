# Spec: Double Top / Double Bottom Detector

## Purpose
Detect double-top (bearish) and double-bottom (bullish) reversal setups on an
OHLC price series and emit a tradeable signal at the confirmation bar. Detection
ONLY — no labeling, backtesting, or execution.

## Input contract
A function `detect(df: pd.DataFrame, params: dict) -> pd.DataFrame`.
`df` is ascending by time with columns: timestamp, open, high, low, close, volume.

## Causal swing detection (NO LOOK-AHEAD)
- A bar i is a confirmed SWING HIGH if high[i] == max(high[i-K : i+K+1]).
- A swing high at bar i is only USABLE from bar i+K onward (it cannot be "known"
  until K bars later). Same logic, mirrored, for swing lows.
- K = params["swing_lookback"].

## Double Top (direction = short)
1. Two consecutive confirmed swing highs P1 (bar i1) and P2 (bar i2), i2 > i1.
2. Equality: abs(high[i1] - high[i2]) / high[i1] <= params["price_tol"].
3. Separation: params["min_sep"] <= (i2 - i1) <= params["max_sep"].
4. Trough: neckline L = lowest low between i1 and i2 (bar it).
   Depth: (min(high[i1], high[i2]) - L) / L >= params["min_depth"].
5. Trigger: first bar t > i2 with close[t] < L. SIGNAL FIRES at close of bar t.
6. peak_price = max(high[i1], high[i2]); pattern_height = peak_price - L;
   stop_ref = peak_price; target_ref = L - pattern_height (measured move).

## Double Bottom (direction = long)
Exact mirror: two swing lows ~equal, intervening peak = neckline L,
trigger = first bar t with close[t] > L. stop_ref below the lows; target above.

## Output schema (one row per detected signal)
signal_time, pattern ('double_top'|'double_bottom'), direction ('short'|'long'),
p1_idx, neckline_idx, p2_idx, trigger_idx (= t), neckline_price, peak_price,
pattern_height, stop_ref, target_ref.

## Default params
swing_lookback=3, price_tol=0.005, min_sep=5, max_sep=50, min_depth=0.01.
(Index defaults; tunable LATER via walk-forward, not hand-tuned now.)

## Required tests (in tests/test_double_top_bottom.py)
1. Synthetic constructed double top is detected with the correct trigger bar.
2. Synthetic double bottom is detected.
3. No signal on a clean monotonic uptrend (false-positive sanity check).
4. CAUSALITY: for every signal at bar t, re-running detect() on df.iloc[:t+1]
   produces the identical signal; assert no record references any bar index > t.
5. price_tol boundary: peaks just outside tolerance are NOT matched.
# Crypto 30-minute research: market-flush BUY and laggard SELL (v1)

Research only. No bot, no workflow, no orders, no Telegram alerts. Not financial advice.

## Result (24 December 2026)

| Rule | Verdict | Average per trade after 0.30% costs, 24-hour hold, 20 main coins, 2021 to 19 Dec 2026 |
| --- | --- | --- |
| **SELL**, laggard in a rebound | **Failed. Closed.** | -0.35%, 45.0% winners, 3,397 trades. Loses at every hold tested |
| **BUY**, market-wide flush | **Passed on past data at 24 hours only. Not ready for money.** | +0.75%, 54.7% winners, profit factor 1.41, 4,049 trades |

Why BUY is not ready:

- All of this history had been looked at before. It is not out-of-sample.
- Without the best 10 days the average falls to +0.16%. At 0.50% costs it is then negative.
- The last 12 months lost 0.04% a trade on the coins that have a Coinbase perpetual.
- Equal stake per coin: +151% of the starting account over six years, with a drop of 49% on the way.
- One flush at a time, split over the coins that fired first: -13%, with a 64% drawdown.
- Against similar falls without one sharp candle, the extra gain is +0.52% but its range includes zero (p = 0.15).

## Rules (frozen)

30-minute candles, UTC, from Binance spot 1-minute data. `z` = return / its 30-day standard deviation. Market move = median return of the other coins.

- **BUY**: z <= -4 and the market explains at least half of the fall. Exit after 24 hours.
- **SELL**: market up over 4 hours, coin down over 4 hours, coin down and below the median over 24 hours, close under the last 4-hour low.
- One signal per coin per 24 hours. Entry at the next open.

## Files

| File | Purpose |
| --- | --- |
| `crypto30_flush.pine` | TradingView strategy. 30-minute chart, BUY only by default |
| `build.py`, `count.py` | Build candles; count signals without looking at outcomes |
| `engine.py`, `run.py` | Matched comparison and block resampling; the one real test |
| `noise.py`, `noise_check.txt` | Scrambled-price check: 3 of 60 false passes for each rule |
| `money.py`, `slots.py`, `money.txt` | Costs, outliers and account results |
| `results.txt`, `results.json`, `data_quality.jsonl` | Full output |

The comparison method was repaired twice after the scrambled-price check failed, before any real outcome was opened. The scripts use fixed local paths.
Data source: https://github.com/parshant231234-eng (one repository per coin, for example BTCUSDT-Historical-Data).

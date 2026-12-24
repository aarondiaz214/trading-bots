# Crypto 30-minute signals

Research only. No bot, no workflow, no orders. Not financial advice.

| Script | Works when | Signal | Exit |
| --- | --- | --- | --- |
| `30_minute_buy_signals.pine` | BTC above its 200-day average | Second wave of a market-wide flush | 24 hours, 20% stop |
| `30_minute_sell_signals.pine` | BTC below its 200-day average | RSI 70+ bounce while the coin is still 1+ standard deviations down over 3 days | 24 hours, 10% stop |

Both scripts run on any chart timeframe; the rules always read 30-minute candles, so 30 minutes shows the most accurate trade history. A scheduled check restores them from this folder if they break.

Both locked rules on 44 coins never used before (`fresh_coins_result.txt`), raw chart moves:

| | BUY | SELL |
| --- | --- | --- |
| Signals | 1,982 | 400 |
| Average per signal | +3.07% (range 1.41 to 4.58) | +0.54% (range -0.51 to 1.61) |
| Right | 70% | 60% |

SELL is thin and not proven: its range includes zero, it was the survivor of about 47 ideas, and on sealed 2018-20 data it had only 17 market events against the 30 required.

**Correction, 24 December 2026.** Event averages below are biased upward, because event size depends on later prices. Scored on the first candle of each event, the BUY sealed result is +1.43% (+1.13% after 0.30% costs), not +2.11%. It still clears all five pass marks.

---

# BUY version 3 details

Research only. No bot, no workflow, no orders. Not financial advice.

**BUY** at a 30-minute close when all four are true: the coin falls 4+ standard deviations in one candle; the market explains at least half of it; another coin already flushed in the previous 24 hours; BTC is above its 200-day average.
**Exit** after 24 hours, with a 20% disaster stop. SELL ZONE is a visual take-profit hint only.

## Sealed test: July 2018 to December 2020, opened once

Rule and pass marks were fixed first (`v3.py`, `v3.sha`). Raw chart moves, one vote per market event.

| Pass mark | Needed | Result |
| --- | --- | --- |
| Market events | 30 | 49 |
| Average after 0.30% costs | +0.50% | +1.81% |
| Median event | above 0 | +2.44% |
| Events that rose | 55% | 67% |
| Average without the best event | above 0 | +1.86% |

Drops the rule skips, same years, average per signal: second wave under the 200-day -1.81%, first drop over it +0.24%, first drop under it -0.72%.

Limits: no signals at all in bear markets; BTC itself gained only 0.13% a signal; 2025 was nearly flat; 10 to 23 other coins in 2018-20 instead of about 34; delisted coins are missing.

`30_minute_buy_signals.pine` is the TradingView script.

---

# Version 2 (superseded)

Research only. No bot, no workflow, no orders, no Telegram alerts. Not financial advice.

## Current version (24 December 2026)

**BUY** when a coin falls 4+ standard deviations in one 30-minute candle, the market explains at least half of it, **and another coin already flushed in the previous 24 hours**. The first coin to drop is skipped.
**SELL ZONE** marks buying exhaustion: one 3+ standard deviation up candle while in profit. Sell half there and the rest at 24 hours.

After 0.30% costs, full 24-hour hold:

| Coins and dates | First drop (now skipped) | Second wave (now the BUY) |
| --- | --- | --- |
| Main 20, 2021-23 (used to choose the rule) | -0.14%, 50% winners | +1.75%, 59% winners |
| Main 20, 2024-26 | -0.26%, 48% | +2.39%, 67% |
| 15 other coins | +0.08%, 50% | +2.04%, 62% |
| 15 coins with a Coinbase perpetual, last 12 months | -0.66%, 45% | +1.07%, 66% |

Limits: the condition was the best of 11 buying features tried at two holds, all on dates looked at before. 2022 lost money (-0.46% a trade). Trades come in clusters, about 33 market events a year. Only new data can confirm it.

`crypto30_second_wave.pine` is the TradingView script. `second_wave_results.txt` has the audit and the exit comparison.

---

# Version 1 (superseded)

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

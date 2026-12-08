# trading-bots

Aaron's bots, running on GitHub Actions. No Mac, Terminal, Colab tab or IB Gateway needed.
Each bot has its **own** Telegram bot and secret, and never posts to another strategy's bot.
Alert and paper-trading tools for education only. Not financial advice.

| Bot | What it does | When (Central time, trading days) | Alerts |
| --- | --- | --- | --- |
| **Potter × Fourier** (`bots/potter`) | ITM directional option scan + options market update with chart and thesis | 8:30 AM, then hourly to 3:00 PM | @potter_and_fourier_bot |
| **Swing-Reversal × QUBO v6** (`bots/swing_qubo`) | Debit-spread swing scan + paper exits, no repeats | every 45 min while open | @swing_reversal_qubo_bot |
| **ETN** (`bots/etn`) | Natenberg × QML-Fourier volatility scan, DO / DUNNO / DON'T board | every 15 min while open | ntfy.sh/aarondiaz |
| **HUBB v4** (`bots/hubb`) | Macro (FRED) + news brain picks the watchlist; technical analysis + Fourier-vs-IV edge; BUY CALL / BUY PUT alerts with chart and thesis, tuned for a $500 account | hourly 8:35 AM-2:35 PM | @hubb_options_scanner_aaron_bot |
| **Trend Join v2** (`bots/trend_join`) | Gap-and-go day trades on **Alpaca paper** (rules in `rules.json`) | watchlist 8:15, cycles 9:05-2:35, flat 2:45, prefilter 5 PM | @trend_join_v2_aaron_bot |
| **Memecoin Flow Scanner · Launch Scalp** (`bots/memecoin_flow`) | pump.fun launches at $2K-$7K market cap with $3K+ curve liquidity with real buying (60-min launch watchlist); RugCheck safety layer; 0-100 score; alert with a 10-minute scalp plan, chart and research links (alert only) | scans every minute, status every 15 min, 24/7 | @memecoin_flow_scannerbot |

## Secrets (Settings → Secrets and variables → Actions)
| Name | Used by |
| --- | --- |
| `TELEGRAM_CHAT_ID` | all Telegram bots (your own chat) |
| `POTTER_BOT_TOKEN` | Potter × Fourier |
| `SWING_QUBO_BOT_TOKEN` | Swing-Reversal × QUBO |
| `HUBB_BOT_TOKEN` (+ variable `HUBB_BOT_USERNAME`) | HUBB |
| `FRED_API_KEY` (optional; HUBB falls back to FRED's public download) | HUBB |
| `TREND_JOIN_V2_BOT_TOKEN`, `ALPACA_API_KEY`, `ALPACA_SECRET_KEY` | Trend Join v2 (paper keys only; the bot refuses any non-paper endpoint) |
| `MEMECOIN_FLOW_BOT_TOKEN` | Memecoin Flow Scanner |

## How it works
- Each workflow in `.github/workflows` starts on a schedule; the bot decides whether a job is due
  (GitHub schedules can start late), so a run that isn't due exits in seconds.
- Each bot's memory (no-repeat logs, paper positions, journals) lives in `state/<bot>` and is committed back after every run.
- **Run one by hand:** Actions tab → pick the bot → *Run workflow* → `test` (Telegram test message) or `force` (scan now).
- Source notebooks are in `colab/` for reference; the code in `bots/` is what runs.

## Reliability
- **Trend Join stays alive all session.** A normal run during 9:00 AM-4:15 PM ET keeps working every 90 seconds
  (up to ~5.5 hours, then the next queued run takes over), saving its memory every 15 minutes. One GitHub run is
  enough to cover every cycle and the close-out, so late or skipped schedules no longer matter.
- **Stock list:** S&P 500 (Wikipedia, backup: GitHub dataset) + Nasdaq-100 (Wikipedia, backup: Nasdaq.com, then
  the last saved list, then a bundled list). A missing or empty list is rebuilt on the first morning run.
- **Backtest:** `Trend Join v2 backtest` runs every Saturday on 2 years of Alpaca data with the live rule code and
  posts PASS/FAIL to Telegram (results in `state/trend_join/backtest`).

## Honest limits
- Data is Yahoo Finance (delayed). Check live quotes before any trade.
- GitHub can delay or skip scheduled runs when it's busy. Trend Join retries the close-out on every run
  from 15 minutes before the close, and every entry carries its stop at Alpaca.
- Trend Join v2 trades a paper account only. Real money needs a backtest PASS and then 8+ weeks of paper results.

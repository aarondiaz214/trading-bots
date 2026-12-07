# Memecoin Flow Scanner · Launch Scalp (alert only)

**Objective:** catch pump.fun coins minutes after launch, while still **under $10K market cap**, once real, broad
buying shows up and the safety report is clean, and send a scalp plan. Scans every minute, alerts immediately,
status message every 15 minutes, coins or not. It never buys or sells.

## How it finds launches
Every minute it reads GeckoTerminal's new-pools feed (about 20 new pump.fun coins a minute) and puts each launch on a
**watchlist for 60 minutes**. Every scan re-checks the whole watchlist through DexScreener (30 coins per call) and pulls
live curve liquidity + unique buyers from GeckoTerminal for coins already in the $3K–$10K band.

## Launch Scalp rules (all in `config.json`)

| Step | Rule |
|---|---|
| Market cap | **$3K – $10K** (pump.fun launches start near $1.8K, so $3K means buying has started) |
| Age | 1 min – 24 h (in practice the watchlist's first hour) |
| Liquidity | ≥ $1.5K curve reserve (a curve under $10K only holds ~$1.5K–$5.5K) |
| Activity (1h) | volume ≥ $3K, ≥ 30 trades, ≥ 15 different buyers, more buys than sells, not down > 20% |
| Safety (RugCheck) | unchanged: mint + freeze revoked, curve/LP ≥ 90% locked, top 10 ≤ 30%, no wallet > 10%, creator ≤ 5%, ≤ 10 linked insiders, no danger flags |
| Score | momentum 25 · flow 25 · breadth 20 · safety 20 · presence 10; alert at ≥ 60 |
| Scalp plan | sell half at **+30%**, rest at **+100%**, stop **−30%**, out after **30 min**, skip if already up > 15% when you see it |

Scalp numbers come from the first 24 alerts (Dec 7, 2026): median peak +45% about 16 minutes after the alert,
median low −47%, 9 of 24 doubled, and the smallest market caps had the biggest runs. Re-check them as alerts pile up.

## Setup

- Telegram bot: **@memecoin_flow_scannerbot** (its own bot, never shared with another strategy).
- Secrets: `MEMECOIN_FLOW_BOT_TOKEN` (this bot's token) + the repo's shared `TELEGRAM_CHAT_ID`.
- Workflow: `.github/workflows/memecoin-flow.yml`. Each run loops ~5.6 h: scans every minute, alerts immediately, and sends a status message every 15 minutes (coins found or not, plus the closest near-misses). The 15-minute schedule only restarts it. Memory in `state/memecoin_flow/`.
- Run by hand: Actions → *Memecoin Flow Scanner* → Run workflow → `normal` (5.6 h loop), `once` (one scan), `test` (Telegram test), `dry` (one scan, print only).

## Run locally (from `bots/`)

```bash
pip install -r ../requirements.txt
python -m memecoin_flow.scanner --dry-run                    # live data, prints instead of sending
python -m unittest memecoin_flow.tests.test_offline -v       # offline tests
```

## Tuning

- Too few alerts → lower `min_alert_score` (65) or `min_volume_h1_usd`; too many → raise them.
- `state/last_run.json` shows counts at each stage and why coins were rejected.

## Limits

GitHub's schedule is every 10 min at best and can lag, so this is a research feed, not a sniper.
Passing every check doesn't make a coin safe; any memecoin can go to zero. Alert only, not financial advice.

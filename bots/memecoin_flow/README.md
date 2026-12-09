# Memecoin Flow Scanner · Launch Scalp $2K–$7K (alert only)

**Objective:** catch pump.fun coins right after launch, while still **$2K–$7K market cap** with at least $3K of curve liquidity, long before
graduation, once real, broad buying shows up and the safety report is clean, and send a fast scalp plan.
Scans every minute, alerts immediately, status message every 15 minutes, coins or not. It never buys or sells.

## How it finds launches
**Live feed (PumpPortal, free, no key):** a websocket stays open for the whole run and streams every pump.fun
launch and graduation the moment it lands on-chain. Each launch goes straight onto a **60-minute watchlist**, and
the feed also gives the creator wallet and the dev's first buy. GeckoTerminal's new-pools feed stays on as a backup.
Every scan re-checks the whole watchlist through DexScreener (30 coins per call) and pulls live curve liquidity +
unique buyers from GeckoTerminal for coins inside the band.

## Rules (all in `config.json`)

| Step | Rule |
|---|---|
| Market cap | **$2K – $7K** (launches start near $1.8K, so $2K means the first buys are in) |
| Age | 0 – 24 h (in practice minutes) |
| Liquidity | ≥ **$3K** curve reserve (raised from $1K on Dec 8 because thin curves rugged fast) |
| Activity (1h) | unchanged: volume ≥ $3K, ≥ 30 trades, ≥ 15 different buyers, more buys than sells, not down > 20% |
| Copycats | **blocked**: an older, different token already uses the same ticker or name (DexScreener search), we already alerted a same-name coin in the last 24 h, or RugCheck flags "Copycat token", or the live feed saw an earlier coin with that name |
| Last 5 minutes | **blocked** if sellers outnumber buyers, or price is down more than 15% |
| Holders | at least 30 (RugCheck) |
| Serial launchers | **blocked** if the creator launched more than 3 coins while the bot was watching (live feed) |
| Dev buy at launch | **blocked** above 10% of supply (live feed) |
| Bundles & snipers (Solana RPC) | **blocked**: more than 2 buys in the creation block, or more than 30 buys in the first 5 seconds. Free on-chain check, the same data Trojan/Aliens/GMGN show |
| Safety (RugCheck) | unchanged: mint + freeze revoked, curve/LP ≥ 90% locked, top 10 ≤ 30%, no wallet > 10%, creator ≤ 5%, ≤ 10 linked insiders, no danger flags |
| Score | momentum 25 · flow 25 · breadth 20 · safety 20 · presence 10; alert at ≥ 60 |
| Scalp plan | sell half at **+30%**, rest at **+75%**, stop **−30%**, out after **10 min**, skip if already up > 15% |

Scalp numbers come from the last 30 alerts (Dec 7, 2026): median peak +82% about 2 minutes after the alert, then most
fell to around −44%. The six alerts at or under ~$4K peaked +82% to +166% (5 of 6) within 0–4 minutes.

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

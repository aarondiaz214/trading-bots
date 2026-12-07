# Memecoin Flow Scanner · Early Bird (alert only)

**Objective:** catch Solana memecoins early: in the Final Stretch (still on the pump.fun curve, close to
graduating) or in their first hours after migrating, while buying is strong and broad. Scans every 2 minutes,
alerts the moment a coin passes everything, and sends a status message every 15 minutes, coins or not.
Each alert has a score, chart, thesis, risks and one-tap links to every research tool. It never buys or sells.

## Early Bird rules (all in `config.json`)

| Step | Rule | Why |
|---|---|---|
| Lanes | **Final Stretch** (pump.fun curve) + **Just Migrated** (PumpSwap / Raydium / Meteora) | Jairus: trade Final Stretch and Migrated, skip brand-new pairs |
| Market cap | **$10K – $750K** | early, but past the brand-new launch phase |
| Liquidity | **≥ $4K** (curve coins use GeckoTerminal's curve reserve) | DexScreener shows none for curve coins |
| Age | **3 min – 24 h** | first day only |
| Activity (1h) | volume ≥ $5K, ≥ 50 trades, ≥ 25 different buyers, buy/sell ≥ 0.8, not down > 30% | real, broad demand |
| Thin pool | market cap ≤ 25x liquidity | exits still possible |
| Safety (RugCheck) | mint + freeze revoked, LP/curve ≥ 90% locked, top 10 ≤ 30%, no wallet > 10%, creator ≤ 5%, ≤ 10 linked insiders, no danger flags | Blueprint checklist + InsightX cluster idea |
| Score | momentum 25 · flow 25 · breadth 20 · safety 20 · presence 10; alert at **≥ 60** | ranking |

Data: GeckoTerminal (curve + PumpSwap pools, trending, buyers, candles), DexScreener (market data, paid profiles/boosts),
RugCheck (safety, cached 10 min). All free, no API keys.

## Setup

- Telegram bot: **@memecoin_flow_scannerbot** (its own bot, never shared with another strategy).
- Secrets: `MEMECOIN_FLOW_BOT_TOKEN` (this bot's token) + the repo's shared `TELEGRAM_CHAT_ID`.
- Workflow: `.github/workflows/memecoin-flow.yml`. Each run loops ~5.6 h: scans every 2 minutes, alerts immediately, and sends a status message every 15 minutes (coins found or not, plus the closest near-misses). The 15-minute schedule only restarts it. Memory in `state/memecoin_flow/`.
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

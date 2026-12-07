# Memecoin Flow Scanner (alert only)

**Objective:** every 15 minutes, find newly graduated Solana memecoins that still have strong, broad buying,
throw out anything that fails the safety layer, and send the best few to Telegram with a score, a chart,
a written thesis, the risks, and one-tap links to every research tool. It never buys or sells.

## One method, no overlap

| Step | What it does | Source of the rule | Tool behind it |
|---|---|---|---|
| 1. Discover | Newest PumpSwap pools, trending Solana pools, fresh DexScreener profiles/boosts | Jairus: trade Final Stretch/Migrated, not New Pairs | GeckoTerminal, DexScreener |
| 2. Market gates | Age 10 min–72 h, liquidity ≥ $15K, FDV $60K–$20M, FDV/liquidity ≤ 15x, 1h vol ≥ $20K, 6h vol ≥ $30K, ≥ 100 txns/h, buy/sell ≥ 0.7, not dumping > 40%/h | Blueprint DexScreener tiers + Jairus volume floor | DexScreener |
| 3. Breadth | ≥ 40 different buyer wallets in 1h | Blueprint "makers" | GeckoTerminal |
| 4. Safety gates | Mint + freeze revoked, LP ≥ 90% locked/burned, top 10 ≤ 30%, no wallet > 10%, creator ≤ 5%, ≤ 10 linked insiders, no RugCheck "danger" flags | Blueprint liquidity checklist, InsightX/Bubblemaps cluster idea | RugCheck |
| 5. Score 0–100 | Momentum 25, flow 25, breadth 20, safety 20, presence 10; alert at ≥ 65 | All three sources | — |
| 6. Alert | Chart (5-min candles + EMA 20), thesis, risks, invalidation, manual checklist, links | — | Telegram |

Links in each alert: DexScreener, DEXTools, Birdeye, GeckoTerminal, Defined, RugCheck, InsightX, Solscan,
the project's X, X search by contract address, Sorsa, LunarCrush, Axiom, Photon, FOMO.
The bot can't check four things for free, so the alert lists them for you: linked-wallet map, who called it first on X,
Sorsa credibility, and attention/virality/memeability.

All data is free with no API keys. Every number lives in `config.json`.

## Setup

- Telegram bot: **@memecoin_flow_scannerbot** (its own bot, never shared with another strategy).
- Secrets: `MEMECOIN_FLOW_BOT_TOKEN` (this bot's token) + the repo's shared `TELEGRAM_CHAT_ID`.
- Workflow: `.github/workflows/memecoin-flow.yml`. Each run loops ~5.6 h, scanning every 15 minutes and sending a status message every scan (coins found or not, plus the closest near-misses); the 15-minute schedule restarts it. Memory in `state/memecoin_flow/`.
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

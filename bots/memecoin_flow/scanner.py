"""Memecoin Flow Scanner: one run = discover -> market gates -> safety gates -> score -> alert.

Usage (from the repo's bots/ folder):
    python -m memecoin_flow.scanner                 # live run, sends Telegram alerts
    python -m memecoin_flow.scanner --dry-run       # live data, prints alerts instead of sending
    python -m memecoin_flow.scanner --test-telegram # sends one test message
    python -m memecoin_flow.scanner --fixtures memecoin_flow/tests/fixtures/sample.json --dry-run
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import sources as src
from .alerts import Telegram, build_message, make_chart
from .analysis import (buyers_gate, market_gate, market_metrics, parse_rugcheck, safety_gate, score, thesis,
                       tier)

HERE = Path(__file__).parent
# Repo convention: memory lives in state/<bot> (BOT_STATE_DIR), committed back by scripts/commit_state.sh
STATE_DIR = Path(os.environ.get("BOT_STATE_DIR") or HERE.parent.parent / "state" / "memecoin_flow")
STATE = STATE_DIR / "seen.json"
LAST_RUN = STATE_DIR / "last_run.json"


def load_json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, ValueError):
        return default


def discover(http: src.Http, cfg: dict) -> tuple[dict[str, dict], dict[str, set]]:
    d = cfg["discovery"]
    gt_info: dict[str, dict] = {}
    for dex, pages in d["geckoterminal_dex_pages"].items():
        for rec in src.gt_dex_pools(http, dex, pages):
            gt_info.setdefault(rec["mint"], rec)
    for rec in src.gt_trending(http, d["geckoterminal_trending_pages"]):
        gt_info.setdefault(rec["mint"], rec)
    ds_tags = src.ds_latest_mints(http, d["use_dexscreener_profiles"], d["use_dexscreener_boosts"])
    return gt_info, ds_tags


def run(cfg: dict, http: src.Http, tg: Telegram, dry: bool, now: float | None = None) -> dict:
    now = now or time.time()
    seen: dict = load_json(STATE, {})
    cooldown = cfg["run"]["realert_cooldown_hours"] * 3600
    seen = {k: v for k, v in seen.items() if now - v < 7 * 86400}  # keep the file small

    gt_info, ds_tags = discover(http, cfg)
    universe = list(dict.fromkeys(list(gt_info) + list(ds_tags)))
    pairs = src.ds_best_pairs(http, universe, cfg["discovery"]["allowed_dexscreener_dex_ids"])

    report = {"time": int(now), "universe": len(universe), "with_pairs": len(pairs),
              "market_pass": 0, "safety_pass": 0, "alerts": [], "rejects": {}}

    # 1) market gates
    finalists = []
    for mint, pair in pairs.items():
        m = market_metrics(pair, now)
        m["ds_profile"] = "profile" in ds_tags.get(mint, set())
        if mint in gt_info and gt_info[mint].get("pool") == m["pair"]:
            m["buyers_h1"], m["sellers_h1"] = gt_info[mint]["buyers_h1"], gt_info[mint]["sellers_h1"]
        fails = market_gate(m, cfg["market_gates"])
        if fails:
            report["rejects"][m["symbol"]] = fails[:3]
            continue
        finalists.append(m)
    report["market_pass"] = len(finalists)
    # strongest flow first, so the safety budget is spent on the best candidates
    finalists.sort(key=lambda m: m["vol_h1"] / max(m["liq"], 1), reverse=True)

    # 2) safety gates + unique buyers + score
    candidates = []
    for m in finalists[: cfg["run"]["max_safety_checks_per_run"]]:
        if now - seen.get(m["mint"], 0) < cooldown:
            continue
        if m["buyers_h1"] is None and m["pair"]:
            gp = src.gt_pool(http, m["pair"])
            if gp:
                m["buyers_h1"], m["sellers_h1"] = gp["buyers_h1"], gp["sellers_h1"]
        bfail = buyers_gate(m, cfg["market_gates"])
        if bfail:
            report["rejects"][m["symbol"]] = bfail
            continue
        s = parse_rugcheck(src.rc_report(http, m["mint"]))
        sfail = safety_gate(s, cfg["safety_gates"])
        if sfail:
            report["rejects"][m["symbol"]] = sfail[:3]
            continue
        report["safety_pass"] += 1
        sc, parts = score(m, s, cfg)
        if sc < cfg["scoring"]["min_alert_score"]:
            report["rejects"][m["symbol"]] = [f"score {sc} < {cfg['scoring']['min_alert_score']}"]
            continue
        candidates.append((sc, parts, m, s))

    # 3) alerts
    candidates.sort(key=lambda t: t[0], reverse=True)
    for sc, parts, m, s in candidates[: cfg["run"]["max_alerts_per_run"]]:
        tname = tier(m)
        th = thesis(m, s, cfg)
        text = build_message(m, s, sc, parts, tname, th, cfg["run"]["risk_rule_text"])
        chart = None
        if cfg["run"]["send_chart"] and m["pair"]:
            rows = src.gt_ohlcv(http, m["pair"], cfg["run"]["chart_candle_minutes"], cfg["run"]["chart_candles"])
            chart = make_chart(rows, m, cfg["run"]["chart_candle_minutes"])
        caption = f"${m['symbol']} · score {sc}/100 · {tname}"
        if dry or not tg.ready:
            print("=" * 70 + "\n" + text + f"\n[chart: {'yes' if chart else 'no'}]\n")
        else:
            tg.send(text, chart, caption)
        seen[m["mint"]] = now
        report["alerts"].append({"symbol": m["symbol"], "mint": m["mint"], "score": sc, "tier": tname,
                                 "price": m["price_usd"], "fdv": m["fdv"], "liq": m["liq"]})

    report["api_calls"] = http.calls
    report["api_errors"] = http.errors[-10:]
    if not dry:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(seen, indent=0))
        LAST_RUN.write_text(json.dumps(report, indent=1))
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Memecoin Flow Scanner (alert only)")
    ap.add_argument("--dry-run", action="store_true", help="print alerts, don't send or save state")
    ap.add_argument("--fixtures", help="offline JSON file of API responses (testing)")
    ap.add_argument("--test-telegram", action="store_true", help="send one test message and exit")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    a = ap.parse_args(argv)

    cfg = load_json(Path(a.config), None)
    if cfg is None:
        print("config.json missing or invalid")
        return 2
    tg = Telegram()
    if a.test_telegram:
        if not tg.ready:
            print("Set MEMECOIN_FLOW_BOT_TOKEN (and TELEGRAM_CHAT_ID) first.")
            return 2
        ok = tg.send("✅ <b>Memecoin Flow Scanner</b> is connected. Alerts will arrive here.")
        return 0 if ok else 1
    if not tg.ready and not a.dry_run:
        print("Telegram secrets not set: running as --dry-run.")
        a.dry_run = True

    http = src.FixtureHttp(a.fixtures) if a.fixtures else src.Http()
    rep = run(cfg, http, tg, a.dry_run)
    print(f"universe {rep['universe']} | pairs {rep['with_pairs']} | market pass {rep['market_pass']} | "
          f"safety pass {rep['safety_pass']} | alerts {len(rep['alerts'])} | api calls {rep['api_calls']}")
    for sym, why in list(rep["rejects"].items())[:15]:
        print(f"  skip {sym}: {'; '.join(why)}")
    for err in rep["api_errors"]:
        print(f"  api: {err}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

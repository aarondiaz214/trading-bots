"""Memecoin Flow Scanner: one run = discover -> market gates -> safety gates -> score -> alert.

Usage (from the repo's bots/ folder):
    python -m memecoin_flow.scanner                 # live run, sends Telegram alerts
    python -m memecoin_flow.scanner --dry-run       # live data, prints alerts instead of sending
    python -m memecoin_flow.scanner --test-telegram # sends one test message
    python -m memecoin_flow.scanner --fixtures memecoin_flow/tests/fixtures/sample.json --dry-run
"""
from __future__ import annotations

import argparse
import html
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import sources as src
from .alerts import Telegram, build_message, build_status, make_chart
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
              "market_pass": 0, "safety_pass": 0, "alerts": [], "rejects": {}, "near": []}

    def near(m, rank, why, sc=None):
        # coins that got closest to an alert, for the 15-minute status message
        report["near"].append({"symbol": m["symbol"], "pair": m["pair"], "rank": rank, "why": why, "score": sc,
                               "fdv": m["fdv"], "liq": m["liq"], "vol_h1": m["vol_h1"], "pc_h1": m["pc_h1"]})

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
            if len(fails) == 1 and m["liq"] >= 5000:
                near(m, 0, "missed 1 market rule: " + fails[0])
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
            near(m, 1, bfail[0])
            continue
        s = parse_rugcheck(src.rc_report(http, m["mint"]))
        sfail = safety_gate(s, cfg["safety_gates"])
        if sfail:
            report["rejects"][m["symbol"]] = sfail[:3]
            near(m, 2, "safety: " + "; ".join(sfail[:2]))
            continue
        report["safety_pass"] += 1
        sc, parts = score(m, s, cfg)
        if sc < cfg["scoring"]["min_alert_score"]:
            report["rejects"][m["symbol"]] = [f"score {sc} < {cfg['scoring']['min_alert_score']}"]
            near(m, 3, f"passed every check, score {sc}/100 (alert needs {cfg['scoring']['min_alert_score']})", sc)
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

    report["near"].sort(key=lambda x: (x["rank"], x["score"] or 0, x["vol_h1"]), reverse=True)
    report["near"] = report["near"][:5]
    report["api_calls"] = http.calls
    report["api_errors"] = http.errors[-10:]
    if not dry:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(seen, indent=0))
        LAST_RUN.write_text(json.dumps(report, indent=1))
    return report


def print_report(rep: dict) -> None:
    print(f"universe {rep['universe']} | pairs {rep['with_pairs']} | market pass {rep['market_pass']} | "
          f"safety pass {rep['safety_pass']} | alerts {len(rep['alerts'])} | api calls {rep['api_calls']}")
    for sym, why in list(rep["rejects"].items())[:15]:
        print(f"  skip {sym}: {'; '.join(why)}")
    for err in rep["api_errors"]:
        print(f"  api: {err}")


def save_state_to_repo() -> None:
    """Commit state/memecoin_flow back to the repo between scans (GitHub runs only)."""
    cmd = os.environ.get("COMMIT_STATE_CMD")
    if cmd:
        subprocess.run(cmd, shell=True, check=False, timeout=120)


def loop(cfg: dict, tg: Telegram, dry: bool, hours: float) -> int:
    """Scan on the quarter hour (or every run.interval_minutes) until `hours` have passed.
    One GitHub run covers ~5.6 h, so late or skipped GitHub schedules no longer matter."""
    step = cfg["run"].get("interval_minutes", 15) * 60
    end = time.time() + hours * 3600
    errors_in_row = 0
    while True:
        started = time.time()
        try:
            rep = run(cfg, src.Http(), tg, dry)
            print_report(rep)
            errors_in_row = 0
        except Exception as e:  # never let one bad API response kill the session
            errors_in_row += 1
            rep = None
            print(f"scan failed: {e!r}")
            if tg.ready and not dry and errors_in_row in (1, 4):
                tg.send(f"⚠️ <b>Memecoin scan error</b>: {html.escape(repr(e))[:300]}\nRetrying next scan.")
        nxt = (int(time.time() // step) + 1) * step
        if nxt - time.time() < 60:
            nxt += step
        last = nxt > end
        if rep is not None and cfg["run"].get("send_status_every_scan") and tg.ready and not dry:
            tg.send(build_status(rep, cfg, next_scan=None if last else nxt))
        if not dry:
            save_state_to_repo()
        if last:
            print("loop finished; the next scheduled run takes over")
            return 0
        time.sleep(max(0, nxt - time.time()))
        print(f"--- scan at {time.strftime('%H:%M:%S')} (previous took {time.time() - started:.0f}s incl. wait)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Memecoin Flow Scanner (alert only)")
    ap.add_argument("--dry-run", action="store_true", help="print alerts, don't send or save state")
    ap.add_argument("--fixtures", help="offline JSON file of API responses (testing)")
    ap.add_argument("--test-telegram", action="store_true", help="send one test message and exit")
    ap.add_argument("--config", default=str(HERE / "config.json"))
    ap.add_argument("--loop", type=float, default=0, metavar="HOURS",
                    help="keep scanning every run.interval_minutes for this many hours (GitHub runs: 5.6)")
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

    if a.loop:
        return loop(cfg, tg, a.dry_run, a.loop)
    http = src.FixtureHttp(a.fixtures) if a.fixtures else src.Http()
    rep = run(cfg, http, tg, a.dry_run)
    print_report(rep)
    if cfg["run"].get("send_status_every_scan") and tg.ready and not a.dry_run:
        tg.send(build_status(rep, cfg, next_scan=None))
    return 0


if __name__ == "__main__":
    sys.exit(main())

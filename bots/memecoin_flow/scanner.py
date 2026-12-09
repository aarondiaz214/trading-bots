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
from . import stream
from .alerts import Telegram, build_message, build_status, make_chart
from .analysis import (money, norm_name, buyers_gate, market_gate, market_metrics, parse_rugcheck, safety_gate, score, thesis,
                       tier)

HERE = Path(__file__).parent
# Repo convention: memory lives in state/<bot> (BOT_STATE_DIR), committed back by scripts/commit_state.sh
# Launch watchlist: every pump.fun launch seen in the new-pools feed, re-checked each scan for
# discovery.watch_minutes. It lives in memory for the whole ~5.6 h GitHub run.
WATCH: dict[str, float] = {}

STATE_DIR = Path(os.environ.get("BOT_STATE_DIR") or HERE.parent.parent / "state" / "memecoin_flow")
STATE = STATE_DIR / "seen.json"
LAST_RUN = STATE_DIR / "last_run.json"
ALERTED_NAMES = STATE_DIR / "alerted_names.json"


def load_json(p: Path, default):
    try:
        return json.loads(p.read_text())
    except (FileNotFoundError, ValueError):
        return default


def discover(http: src.Http, cfg: dict, now: float | None = None) -> tuple[dict[str, dict], dict[str, set]]:
    d = cfg["discovery"]
    now = now or time.time()
    gt_info: dict[str, dict] = {}
    for dex, pages in d["geckoterminal_dex_pages"].items():
        for rec in src.gt_dex_pools(http, dex, pages):
            gt_info.setdefault(rec["mint"], rec)
    for rec in src.gt_new_pools(http, d.get("geckoterminal_new_pool_pages", 0), d.get("new_pool_dexes", [])):
        gt_info.setdefault(rec["mint"], rec)
        WATCH.setdefault(rec["mint"], now)
    if stream.FEED is not None:
        for mint, t in stream.FEED.recent_mints(d.get("watch_minutes", 0) * 60, now).items():
            WATCH.setdefault(mint, t)
    keep = d.get("watch_minutes", 0) * 60
    for mint in [m for m, t in WATCH.items() if now - t > keep]:
        del WATCH[mint]
    for rec in src.gt_trending(http, d["geckoterminal_trending_pages"]):
        gt_info.setdefault(rec["mint"], rec)
    ds_tags = src.ds_latest_mints(http, d["use_dexscreener_profiles"], d["use_dexscreener_boosts"])
    return gt_info, ds_tags


def copycat_reason(http: src.Http, m: dict, cfg: dict, names: dict, now: float) -> str | None:
    """A coin is a copycat if an older, different token already uses its ticker or name:
    one we alerted on in the last N hours, or any older Solana pair DexScreener knows about."""
    cc = cfg.get("copycat", {})
    if not cc.get("enabled"):
        return None
    keys = {k for k in (norm_name(m["symbol"]), norm_name(m["name"])) if len(k) >= 2}
    window = cc.get("own_alerts_hours", 24) * 3600
    for k in keys:
        prev = names.get(k)
        if prev and prev["mint"] != m["mint"] and now - prev["t"] < window:
            return f"copycat: ${prev['symbol']} already alerted (different coin)"
    if stream.FEED is not None:
        first = stream.FEED.first_with_name(m["mint"], m["name"], m["symbol"])
        mine = stream.FEED.info(m["mint"])
        if first and (mine is None or first["t"] < mine["t"]):
            return f"copycat: ${first['symbol']} launched earlier with the same name (live feed)"
    if cc.get("check_dexscreener"):
        born = now - m["age_h"] * 3600
        for q in dict.fromkeys([m["symbol"], m["name"]]):
            for p in src.ds_search(http, q):
                b = p.get("baseToken") or {}
                if p.get("chainId") != "solana" or b.get("address") == m["mint"]:
                    continue
                if not ({norm_name(b.get("symbol")), norm_name(b.get("name"))} & keys):
                    continue
                created = float(p.get("pairCreatedAt") or 0) / 1000
                if created and created < born - 60:
                    mc = float(p.get("marketCap") or p.get("fdv") or 0)
                    return f"copycat of older ${b.get('symbol')} ({money(mc)} MC)"
    return None


def run(cfg: dict, http: src.Http, tg: Telegram, dry: bool, now: float | None = None) -> dict:
    now = now or time.time()
    seen: dict = load_json(STATE, {})
    cooldown = cfg["run"]["realert_cooldown_hours"] * 3600
    seen = {k: v for k, v in seen.items() if now - v < 7 * 86400}  # keep the file small
    names: dict = load_json(ALERTED_NAMES, {})
    names = {k: v for k, v in names.items() if now - v.get("t", 0) < 3 * 86400}

    gt_info, ds_tags = discover(http, cfg, now)
    universe = list(dict.fromkeys(list(gt_info) + list(ds_tags) + list(WATCH)))
    pairs = src.ds_best_pairs(http, universe, cfg["discovery"]["allowed_dexscreener_dex_ids"])

    report = {"time": int(now), "universe": len(universe), "watchlist": len(WATCH), "with_pairs": len(pairs),
              "market_pass": 0, "safety_pass": 0, "alerts": [], "rejects": {}, "near": [], "lanes": {}}

    def near(m, rank, why, sc=None):
        # coins that got closest to an alert, for the 15-minute status message
        report["near"].append({"symbol": m["symbol"], "pair": m["pair"], "rank": rank, "why": why, "score": sc,
                               "fdv": m["fdv"], "liq": m["liq"], "vol_h1": m["vol_h1"], "pc_h1": m["pc_h1"]})

    # 1) market gates. Curve coins have no DexScreener liquidity: fetch live curve reserve + buyers
    #    from GeckoTerminal (30 pools per call) for the ones already inside the market-cap/activity band.
    g_ = cfg["market_gates"]
    live: dict[str, dict] = {}
    need = [p["pairAddress"] for p in pairs.values()
            if p.get("dexId") == "pumpfun" and not (p.get("liquidity") or {}).get("usd")
            and g_["min_fdv_usd"] <= float(p.get("fdv") or p.get("marketCap") or 0) <= g_["max_fdv_usd"]
            and float(((p.get("volume") or {}).get("h1")) or 0) >= g_["min_volume_h1_usd"]]
    if need:
        live = src.gt_pools_multi(http, need[: cfg["run"].get("max_live_curve_checks", 90)])
    report["curve_checked"] = len(live)
    finalists = []
    for mint, pair in pairs.items():
        m = market_metrics(pair, now)
        lv = live.get(m["pair"])
        if lv:
            m["liq"] = lv.get("reserve_usd") or 0.0
            m["fdv_liq"] = m["fdv"] / m["liq"] if m["liq"] else 999.0
            m["buyers_h1"], m["sellers_h1"] = lv["buyers_h1"], lv["sellers_h1"]
        m["ds_profile"] = "profile" in ds_tags.get(mint, set())
        g = gt_info.get(mint)
        if g and g.get("pool") == m["pair"]:
            m["buyers_h1"], m["sellers_h1"] = g["buyers_h1"], g["sellers_h1"]
        if not m["liq"] and g and g.get("reserve_usd"):
            # DexScreener gives no liquidity for bonding-curve pairs: use GeckoTerminal's curve reserve
            m["liq"] = g["reserve_usd"]
            m["fdv_liq"] = m["fdv"] / m["liq"] if m["liq"] else 999.0
        report["lanes"][m["lane"]] = report["lanes"].get(m["lane"], 0) + 1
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
        lf = cfg.get("live_feed", {})
        fi = stream.FEED.info(m["mint"]) if stream.FEED is not None else None
        if fi:
            m["creator_launches"], m["dev_buy_pct"] = fi["creator_launches"], fi["dev_buy_pct"]
            why = None
            if fi["creator_launches"] > lf.get("max_creator_launches", 999):
                why = (f"serial launcher: creator launched {fi['creator_launches']} coins in the last "
                       f"{stream.FEED.status()['minutes'] // 60 or 1} h")
            elif fi["dev_buy_pct"] > lf.get("max_dev_buy_pct", 100):
                why = f"dev bought {fi['dev_buy_pct']:.1f}% of supply at launch"
            if why:
                report["rejects"][m["symbol"]] = [why]
                near(m, 1, why)
                continue
        cc = copycat_reason(http, m, cfg, names, now)
        if cc:
            report["rejects"][m["symbol"]] = [cc]
            near(m, 1, cc)
            continue
        s = parse_rugcheck(src.rc_report(http, m["mint"], cfg["run"].get("rugcheck_cache_minutes", 0)))
        sfail = safety_gate(s, cfg["safety_gates"])
        if sfail:
            report["rejects"][m["symbol"]] = sfail[:3]
            near(m, 2, "safety: " + "; ".join(sfail[:2]))
            continue
        ch = cfg.get("chain_checks", {})
        if ch.get("enabled"):
            act = src.launch_activity(http, os.environ.get("SOLANA_RPC_URL") or ch["rpc_url"], m["mint"],
                                      ch.get("max_pages", 2))
            if act:
                m["launch_block_buys"], m["first_5s_buys"] = act["launch_block_buys"], act["first_5s_buys"]
                why = None
                if act["launch_block_buys"] > ch.get("max_launch_block_buys", 99):
                    why = f"bundled launch: {act['launch_block_buys']} buys in the same block as creation"
                elif act["first_5s_buys"] > ch.get("max_first_5s_buys", 99):
                    why = f"sniped: {act['first_5s_buys']} buys in the first 5 seconds"
                if why:
                    report["rejects"][m["symbol"]] = [why]
                    near(m, 2, why)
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
        caption = f"🐣 ${m['symbol']} · score {sc}/100 · {tname}"
        if dry or not tg.ready:
            print("=" * 70 + "\n" + text + f"\n[chart: {'yes' if chart else 'no'}]\n")
        else:
            tg.send(text, chart, caption)
        seen[m["mint"]] = now
        for k in (norm_name(m["symbol"]), norm_name(m["name"])):
            if len(k) >= 2:
                names[k] = {"mint": m["mint"], "symbol": m["symbol"], "t": now}
        report["alerts"].append({"symbol": m["symbol"], "mint": m["mint"], "score": sc, "tier": tname,
                                 "price": m["price_usd"], "fdv": m["fdv"], "liq": m["liq"]})

    report["near"].sort(key=lambda x: (x["rank"], x["score"] or 0, x["vol_h1"]), reverse=True)
    report["near"] = report["near"][:5]
    report["live_feed"] = stream.FEED.status() if stream.FEED is not None else None
    report["api_calls"] = http.calls
    report["api_errors"] = http.errors[-10:]
    if not dry:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(seen, indent=0))
        ALERTED_NAMES.write_text(json.dumps(names, indent=0))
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
    """Scan every run.interval_minutes (2) and alert immediately; send a status message every
    run.status_every_minutes (15) on the quarter hour, coins or not. One GitHub run covers ~5.6 h,
    so late or skipped GitHub schedules no longer matter."""
    lf = cfg.get("live_feed", {})
    if lf.get("enabled") and stream.FEED is None:
        stream.FEED = stream.LaunchFeed(lf.get("keep_hours", 6)).start()
        time.sleep(5)  # let the first launches arrive
    step = cfg["run"].get("interval_minutes", 15) * 60
    status_step = cfg["run"].get("status_every_minutes", 15) * 60
    end = time.time() + hours * 3600
    next_status = (int(time.time() // status_step) + 1) * status_step
    window_alerts = window_scans = errors_in_row = 0
    first = True
    last_rep = None
    while True:
        try:
            rep = run(cfg, src.Http(), tg, dry)
            print_report(rep)
            last_rep = rep
            errors_in_row = 0
        except Exception as e:  # never let one bad API response kill the session
            errors_in_row += 1
            rep = None
            print(f"scan failed: {e!r}")
            if tg.ready and not dry and errors_in_row in (1, 10):
                tg.send(f"⚠️ <b>Memecoin scan error</b>: {html.escape(repr(e))[:300]}\nRetrying in "
                        f"{cfg['run'].get('interval_minutes', 15)} min.")
        window_scans += 1
        new_alerts = len(rep["alerts"]) if rep else 0
        window_alerts += new_alerts
        now = time.time()
        finishing = now + step > end
        status_due = first or now >= next_status - 30 or finishing
        if status_due and last_rep is not None:
            if cfg["run"].get("send_status_every_scan") and tg.ready and not dry:
                shown = dict(last_rep, window_alerts=window_alerts, window_scans=window_scans)
                while next_status <= now + 30:
                    next_status += status_step
                tg.send(build_status(shown, cfg, next_scan=None if finishing else next_status))
            window_alerts = window_scans = 0
        while next_status <= now + 30:
            next_status += status_step
        if not dry and (status_due or new_alerts):
            save_state_to_repo()
        first = False
        if finishing:
            print("loop finished; the next scheduled run takes over")
            return 0
        nxt = (int(time.time() // step) + 1) * step
        time.sleep(max(0, nxt - time.time()))
        print(f"--- scan at {time.strftime('%H:%M:%S')}")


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

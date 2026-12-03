"""
SWING-REVERSAL x QUBO  v6  (45-minute auto mode)
===============================================
Runs on top of the v2 engine and v3 / v4 / v5. Strategy rules are unchanged (v5).

 EVERY 45 MIN  While the US market is open (holidays / early closes respected),
               each cycle runs the exit check on open paper spreads AND the new
               entry scan at the same time (two threads), then reports.
 NO REPEATS    Every option ever alerted is written to alerted_v6.json and is
               never alerted again, across scans, days and Colab restarts (if
               Google Drive is mounted the log lives on Drive).
 TELEGRAM      After every cycle: BUY cards for new options, SELL cards for
               exits, and a status line. If nothing new was found:
               "No new options have been discovered" with the 45-minute
               window, in Central Time.
               Alerts go only to this strategy's bot (SWING_QUBO_BOT_TOKEN).

Alert/scan tool only. It never places orders. Educational, not advice.
"""
import datetime as dt
import html
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import pandas as pd

import swing_qubo_engine as E
import swing_qubo_v3 as V3
import swing_qubo_v4 as V4
import swing_qubo_v5 as V5
from swing_qubo_v3 import NY

CT = ZoneInfo("America/Chicago")
CFG = dict(V5.CFG)
CFG.update(every_min=45)


# ---------------------------------------------------------------- no-repeat log
def _log_path(cfg):
    return os.path.join(V3.data_dir(cfg), "alerted_v6.json")


def load_alerted(cfg):
    p = _log_path(cfg)
    return json.load(open(p)) if os.path.exists(p) else {}


def save_alerted(log, cfg):
    json.dump(log, open(_log_path(cfg), "w"), indent=1)


def ct_time(t):
    return t.astimezone(CT).strftime("%I:%M %p").lstrip("0")


def window_text(start, end):
    if abs((end - start).total_seconds()) < 120:
        return "as of %s CT" % ct_time(end)
    return "%s - %s CT" % (ct_time(start), ct_time(end))


# ---------------------------------------------------------------- one cycle
def cycle(data, cfg, manual, start, now=None, send=True):
    """Exit check and entry scan run simultaneously; new options are alerted once, ever."""
    now = now or dt.datetime.now(NY)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f_exit = pool.submit(V4.check_exits, data, cfg, now)
        f_scan = pool.submit(V5.scan, data, cfg, manual, now, False)
        n_exit = f_exit.result()
        out, edge, mkt = f_scan.result()
    log = load_alerted(cfg)
    held = set(V4.load_positions(cfg).query("status == 'OPEN'")["contract"])
    buys = out[out["verdict"].isin(["BUY CALL SPREAD", "BUY PUT SPREAD"])]
    if len(buys) and "contract" in buys.columns:
        fresh = buys[~buys["contract"].isin(set(log) | held)].drop_duplicates("contract")
    else:
        fresh = buys.iloc[0:0]
    win = window_text(start, now)
    n_new = 0
    if len(fresh):
        n_new = V5.alert_buys(fresh, mkt, cfg, now) if send else len(fresh)
        if n_new:
            for c in fresh["contract"]:
                log[c] = now.isoformat()
            save_alerted(log, cfg)
    fails = out["failed"].value_counts().head(3).to_dict() if "failed" in out else {}
    status = "%d stocks scanned | calls %s, puts %s | open spreads %d | %s" % (
        len(out), "ON" if mkt["calls_ok"] else "OFF", "ON" if mkt["puts_ok"] else "OFF",
        int((V4.load_positions(cfg)["status"] == "OPEN").sum()), V4.track_record(V4.load_positions(cfg)))
    if n_new:
        text = "<b>Scan %s</b>\n%d new option(s) sent above. %d exit alert(s).\n%s" % (
            html.escape(win), n_new, n_exit, html.escape(status))
    else:
        text = ("<b>No new options have been discovered</b> (%s).\n%d exit alert(s).\n%s\nTop filters: %s" %
                (html.escape(win), n_exit, html.escape(status),
                 html.escape(", ".join("%s %d" % kv for kv in fails.items()))))
    sent = E.tg_send(text) if send else True
    print("[%s] new %d | exits %d | %s | telegram %s" % (win, n_new, n_exit, status, "sent" if sent else "FAILED"))
    return dict(new=n_new, exits=n_exit, out=out, mkt=mkt, text=text)


# ---------------------------------------------------------------- loop
def run_every(data, cfg, manual=(), every_min=None):
    """Every 45 min while the market is open. Keep the Colab tab open; stop with the stop button."""
    every = every_min or cfg["every_min"]
    print("Auto mode v6: scans every %d min while the market is open. No-repeat log: %s" %
          (every, _log_path(cfg)))
    start = dt.datetime.now(NY)
    while True:
        now = dt.datetime.now(NY)
        if V3.market_open(now):
            if start is None:       # first scan of the day covers the time since the open
                start = now.replace(hour=9, minute=30, second=0, microsecond=0)
            t0 = time.time()
            try:
                cycle(data, cfg, manual, start, now)
            except Exception as e:
                print(ct_time(now), "error:", str(e)[:150])
                try:
                    E.tg_send("Scan error at %s CT: %s" % (ct_time(now), html.escape(str(e)[:150])))
                except Exception:
                    pass
            start = now
            time.sleep(max(60, every * 60 - (time.time() - t0)))
        else:
            start = None
            time.sleep(300)

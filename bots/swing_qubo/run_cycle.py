#!/usr/bin/env python3
"""
Swing-Reversal x QUBO v6 - GitHub Actions edition.
GitHub starts this every 15 minutes on weekdays. It runs ONE v6 cycle (exit check + entry
scan, same as the Colab auto mode) only when the market is open and at least 40 minutes
have passed since the last cycle, so the bot keeps its 45-minute rhythm.
Alerts go ONLY to @swing_reversal_qubo_bot (secret SWING_QUBO_BOT_TOKEN, Telegram lock in the engine).
Memory (paper spreads, no-repeat log) lives in state/swing_qubo and is committed after each run.
Alert/scan tool only. It never places orders. Educational, not advice.
"""
import datetime as dt
import html
import os
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
STATE = pathlib.Path(os.environ.get("BOT_STATE_DIR", HERE / "state")).resolve()
STATE.mkdir(parents=True, exist_ok=True)
os.chdir(STATE)

import swing_qubo_engine as E   # noqa: E402
import swing_qubo_v3 as V3      # noqa: E402
import swing_qubo_v4 as V4      # noqa: E402
import swing_qubo_v6 as V6      # noqa: E402
from swing_qubo_v3 import NY    # noqa: E402

# Snapshot list from the notebook (Nov 27 close). The bot ALSO pulls ~250 liquid stocks from Yahoo every scan.
MANUAL = """
NVDA TSLA AAPL MU SPCX AMZN MSTR AMD GOOGL SNDK INTC META MSFT PLTR IREN SOFI CRWV NFLX MARA ORCL
MRNA ANT OXY UNM PINS AI XYZ HPQ SMCI LUNR
ZIM MCHP WU B DOW ABSI YPF BG PONY ALK ANF
IP KYIV QNT PROF INTR HYMC LEGN AESI LSCC HCC ANVS VRTX RLAY KNTK NWL GAU JMIA
DC HLF HBM CDNL LVWR KAI DY JHX MCBS CPA BOC
RVTY XP YUMC SLM QSR WIX BBD GUNN NIO MRVL
""".split()

EVERY_MIN = 45
MIN_GAP_MIN = 40          # GitHub schedules drift; anything 40+ min after the last cycle counts
LAST = STATE / "last_cycle.txt"


def main():
    now = dt.datetime.now(NY)
    if "--test" in sys.argv:
        ok = E.tg_send("<b>Swing-Reversal x QUBO now runs on GitHub</b> - a scan every 45 min while the "
                       "market is open. Alerts only; no option is ever sent twice. No Mac or Colab needed.")
        print("Telegram test", "sent" if ok else "NOT sent")
        return 0 if ok else 1
    force = "--force" in sys.argv
    if not force and not V3.market_open(now):
        print("Market is %s - nothing to do." % V3.session(now))
        return 0
    last = None
    if LAST.exists():
        try:
            last = dt.datetime.fromisoformat(LAST.read_text().strip())
        except ValueError:
            last = None
    if not force and last and last.date() == now.date() and (now - last).total_seconds() < MIN_GAP_MIN * 60:
        print("Last cycle %s - next one due after %d min." % (last.strftime("%H:%M"), MIN_GAP_MIN))
        return 0
    start = last if (last and last.date() == now.date()) else now.replace(hour=9, minute=30, second=0, microsecond=0)
    cfg = dict(V6.CFG, risk_per_trade=500.0, edge_mode="filter", data_dir=str(STATE / "data"))
    os.makedirs(cfg["data_dir"], exist_ok=True)
    data = V4.YahooData4()
    try:
        V6.cycle(data, cfg, MANUAL, start, now)
    except Exception as e:
        print("error:", e)
        E.tg_send("Scan error at %s CT: %s" % (V6.ct_time(now), html.escape(str(e)[:150])))
        raise
    finally:
        LAST.write_text(now.isoformat())
    return 0


if __name__ == "__main__":
    sys.exit(main())

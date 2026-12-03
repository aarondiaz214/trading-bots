#!/usr/bin/env python3
"""
HUBB Options Scanner - GitHub Actions edition (alert only, never places trades).

Runs the HUBB v3 pipeline (hubb_infra.py, unchanged from the Colab notebook) over a list of
liquid large caps and ETFs twice a day, then sends the results to this strategy's OWN
Telegram bot (secret HUBB_BOT_TOKEN, Telegram lock below).

HUBB can't reach TRADE by itself: gates 1-3 (market internals, CANSLIM leadership,
breakout/3 time frames) always need Aaron's manual check. So the alert lists every contract
that passed ALL automatic gates (verdict WAIT, no ❌) as "ready for your manual check",
with its numbers, plus a one-line summary of everything else.
Educational tool, not financial advice.
"""
import datetime as dt
import html
import os
import pathlib
import sys
import time

import requests

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
STATE = pathlib.Path(os.environ.get("BOT_STATE_DIR", HERE / "state")).resolve()
STATE.mkdir(parents=True, exist_ok=True)
os.chdir(STATE)          # hubb_infra writes its journal to ./hubb_out

import hubb_infra as H   # noqa: E402

UNIVERSE = os.environ.get("HUBB_TICKERS", (
    "SPY,QQQ,IWM,NVDA,AMD,MU,TSLA,GOOGL,MSFT,AAPL,AMZN,META,ORCL,AVGO,NFLX,PLTR,COIN,SMCI,"
    "JPM,XOM,LLY,UNH,BA,CAT,DIS")).split(",")
SLOTS_ET = [(10, 0), (13, 30)]   # two scans a day, Eastern time
SLOT_WINDOW_MIN = 90             # GitHub runs can start late
OWN_BOT_USERNAME = os.environ.get("HUBB_BOT_USERNAME", "").lstrip("@").lower()
TOKEN_SECRET, CHAT_SECRET = "HUBB_BOT_TOKEN", "TELEGRAM_CHAT_ID"
_verified = {}


# ------------------------------------------------------------------ Telegram (this strategy's bot only)
def tg_send(text):
    token, chat = os.environ.get(TOKEN_SECRET, "").strip(), os.environ.get(CHAT_SECRET, "").strip()
    if not token or not chat:
        print(f"  {TOKEN_SECRET} / {CHAT_SECRET} missing - not sent")
        return False
    if token not in _verified:
        try:
            _verified[token] = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=15).json()["result"]["username"]
        except Exception as e:
            print(f"  could not confirm which bot the token belongs to ({type(e).__name__}) - not sent")
            return False
    name = _verified[token].lower()
    if OWN_BOT_USERNAME and name != OWN_BOT_USERNAME:
        print(f"  BLOCKED: {TOKEN_SECRET} belongs to @{name}, not @{OWN_BOT_USERNAME}. Nothing sent.")
        return False
    ok = True
    for i in range(0, len(text), 3900):
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          data=dict(chat_id=chat, text=text[i:i + 3900], parse_mode="HTML",
                                    disable_web_page_preview=True), timeout=30)
        ok &= r.ok
        if not r.ok:
            print("  Telegram error:", r.text[:200])
    return ok


# ------------------------------------------------------------------ scan
def card(rep, kind):
    t, c, b = rep["tests"][kind], rep["tests"][kind]["cand"], rep["tests"][kind]["base"]
    manual = [f"G{i}" for i, g in rep["gates"][kind].items() if g["mark"] == H.WARN]
    return (f"<b>{rep['ticker']} BUY {kind.upper()}</b> {c['expiry']} ${c['strike']:g} | bid/ask {c['bid']:.2f}/{c['ask']:.2f} | OI {c['oi']}\n"
            f"IV {H.pct(c['iv'])} vs our forecast {H.pct(c['our_vol'])} | delta {abs(c['delta']):.2f} | "
            f"Fourier fair {c['fair']:.2f} (edge {H.pct(c['edge_pct'])})\n"
            f"Paper test: win {b['win']:.0%}, avg {H.money(b['avg'])}, worst 1% {H.money(b['p1'])} | "
            f"{t['contracts']} contract(s) on the default $10k / 2% sizing\n"
            f"Plan: stock stop {t['stop_level']:.2f}, sell thirds at +25/+50/+100%, time stop day {t['hold']}\n"
            f"Check by hand before trading: {', '.join(manual) or 'none'} (internals, leadership, breakout)")


def scan(tickers):
    brief, bhash = H.lock_brief()
    today = H.ny_now().date()
    provider = H.YFinanceProvider()
    ready, other = [], {}
    for tk in tickers:
        tk = tk.strip().upper()
        if not tk:
            continue
        try:
            rep = H.run_ticker(tk, provider, brief, bhash, today, set(), save=False)
            rep["consistency"] = H.consistency(tk, rep["shash"], bhash, rep["verdicts"])
            for kind, v in rep["verdicts"].items():
                H.journal(dict(date=today, ticker=tk, side=kind, verdict=v, rules=bhash[:16]))
                if v in ("TRADE", "WAIT") and kind in rep.get("tests", {}) and not rep.get("stopped"):
                    ready.append(card(rep, kind))
                else:
                    other[v] = other.get(v, 0) + 1
        except Exception as e:
            print(f"{tk}: {type(e).__name__}: {e}")
            other["error"] = other.get("error", 0) + 1
        time.sleep(1)
    return ready, other, bhash


def main():
    now = H.ny_now()
    if "--test" in sys.argv:
        ok = tg_send("✅ <b>HUBB Options Scanner is live on GitHub</b>\nScans liquid stocks and ETFs at 10:00 AM and "
                     "1:30 PM ET on trading days and sends contracts that pass every automatic gate, ready for your "
                     "manual check. Alert only - never places trades.")
        return 0 if ok else 1
    force = "--force" in sys.argv
    if not force:
        if not H.market_is_open(now):
            print("market closed - nothing to do")
            return 0
        due = [s for s in SLOTS_ET if 0 <= (now - now.replace(hour=s[0], minute=s[1], second=0, microsecond=0)).total_seconds() < SLOT_WINDOW_MIN * 60]
        if not due:
            print("no scan due now")
            return 0
        key = f"{now.date()} {due[-1][0]:02d}:{due[-1][1]:02d}"
        done = STATE / "last_scan.txt"
        if done.exists() and done.read_text().strip() == key:
            print("scan", key, "already sent")
            return 0
    tests = H.run_selftests()
    if not (tests.result == "PASS").all():
        tg_send("⚠️ HUBB self-tests failed - scan skipped until the code is fixed.")
        return 1
    ready, other, bhash = scan(UNIVERSE)
    head = (f"<b>HUBB scan {now:%a %b %d %I:%M %p} ET</b> - {len(UNIVERSE)} tickers, rules {bhash[:8]}\n"
            f"Ready for your manual check: {len(ready)} | others: "
            + (", ".join(f"{k} {v}" for k, v in sorted(other.items())) or "none"))
    body = "\n\n".join(ready) if ready else "No contract passed every automatic gate this scan."
    tg_send(head + "\n\n" + body + "\n\n<i>Alert only. Yahoo data is delayed: check the live bid/ask. Not financial advice.</i>")
    if not force:
        (STATE / "last_scan.txt").write_text(key)
    return 0


if __name__ == "__main__":
    sys.exit(main())

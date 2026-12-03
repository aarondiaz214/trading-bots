#!/usr/bin/env python3
"""
Trend Join Long v2 - GitHub Actions + Alpaca PAPER edition.

Same rules as the IBKR/iMac version (rules.json): gap-and-go Stocks in Play, Setup A
(opening-range breakout at 10:05 ET) and Setup B (VWAP pullback continuation 10:35-14:05 ET),
0.5% risk per trade, max 3 trades, thirds at +1R / +2R / trail, 60-minute time stop, flat
before the close. No IB Gateway, no Mac: GitHub starts this every 10 minutes on weekdays and
it decides which job is due (Eastern time):

  nightly    after 18:00   trend + liquidity prefilter of the S&P 500 + Nasdaq-100
  premarket  09:15-09:55   gappers with news, leadership rank, Telegram watchlist + thesis
  cycle      10:05 ... 15:35 every 30 min: market gate, manage trades, new entries until 14:05
  manage     every run in market hours: protect fills, breakeven, trail, time stop
  flatten    15 min before the close (retried every run until flat)
  reconcile  5 min before the close: alarm if anything is open, end-of-day summary

Data: Yahoo (daily + 5-minute bars, consolidated volume). Orders and news: Alpaca paper.
It REFUSES to run against anything but Alpaca's paper endpoint.
Alerts go ONLY to @trend_join_v2_aaron_bot (Telegram lock). Educational, not financial advice.
"""
import datetime as dt
import hashlib
import html
import json
import math
import os
import pathlib
import sys
import time
import traceback
import warnings
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
RULES = json.loads((HERE / "rules.json").read_text())
STATE = pathlib.Path(os.environ.get("BOT_STATE_DIR", HERE / "state")).resolve()
STATE.mkdir(parents=True, exist_ok=True)
ET = ZoneInfo("America/New_York")
PAPER_URL = "https://paper-api.alpaca.markets"
DATA_URL = "https://data.alpaca.markets"


def now_et():
    return dt.datetime.now(ET)


def hm(s):
    h, m = s.split(":")
    return int(h), int(m)


def r2(x):
    return round(float(x) + 1e-9, 2)


# ============================================================================ state
def load(name, default):
    p = STATE / name
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def save(name, obj):
    p = STATE / name
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(p)


def journal(event, **kw):
    """Hash-chained journal: every signal, taken or skipped, with its reason."""
    p = STATE / "journal.jsonl"
    prev = "0" * 64
    if p.exists():
        lines = p.read_text().strip().splitlines()
        if lines:
            prev = json.loads(lines[-1])["hash"]
    rec = dict(ts=now_et().isoformat(timespec="seconds"), event=event, **kw)
    rec["hash"] = hashlib.sha256((prev + json.dumps(rec, sort_keys=True, default=str)).encode()).hexdigest()
    with open(p, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


# ============================================================================ Telegram (own bot only)
_verified = {}


def tg(text):
    t = RULES["telegram"]
    token, chat = os.environ.get(t["token_env"], "").strip(), os.environ.get(t["chat_id_env"], "").strip()
    if not token or not chat:
        print("  Telegram secrets missing - not sent:", text[:120].replace("\n", " "))
        return False
    if token not in _verified:
        try:
            _verified[token] = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=15).json()["result"]["username"]
        except Exception as e:
            print(f"  could not confirm the Telegram bot ({type(e).__name__}) - not sent")
            return False
    if _verified[token].lower() != t["bot_username"]:
        print(f"  BLOCKED: token belongs to @{_verified[token]}, not @{t['bot_username']}. Nothing sent.")
        return False
    ok = True
    for i in range(0, len(text), 3900):
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage", timeout=30,
                          data=dict(chat_id=chat, text=text[i:i + 3900], parse_mode="HTML", disable_web_page_preview=True))
        ok &= r.ok
        if not r.ok:
            print("  Telegram error:", r.text[:200])
    return ok


# ============================================================================ Alpaca (paper only)
class Alpaca:
    def __init__(self):
        self.base = os.environ.get("ALPACA_BASE_URL", PAPER_URL).rstrip("/")
        if self.base != PAPER_URL:
            raise SystemExit(f"Refusing to run: ALPACA_BASE_URL is {self.base}, rules say PAPER only ({PAPER_URL}).")
        key, sec = os.environ.get("ALPACA_API_KEY", "").strip(), os.environ.get("ALPACA_SECRET_KEY", "").strip()
        if not key or not sec:
            raise RuntimeError("ALPACA_API_KEY / ALPACA_SECRET_KEY secrets are missing")
        self.h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec}

    def _req(self, method, path, base=None, **kw):
        url = (base or self.base) + path
        for i in range(3):
            r = requests.request(method, url, headers=self.h, timeout=30, **kw)
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (i + 1))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Alpaca {method} {path}: {r.status_code} {r.text[:300]}")
            return r.json() if r.text else {}
        raise RuntimeError(f"Alpaca {method} {path}: retries exhausted ({r.status_code})")

    def account(self):
        return self._req("GET", "/v2/account")

    def calendar(self, day):
        rows = self._req("GET", "/v2/calendar", params=dict(start=day.isoformat(), end=day.isoformat()))
        return rows[0] if rows else None

    def prev_trading_day(self, day):
        rows = self._req("GET", "/v2/calendar", params=dict(start=(day - dt.timedelta(days=10)).isoformat(),
                                                            end=(day - dt.timedelta(days=1)).isoformat()))
        return dt.date.fromisoformat(rows[-1]["date"]) if rows else day - dt.timedelta(days=1)

    def positions(self):
        return {p["symbol"]: p for p in self._req("GET", "/v2/positions")}

    def orders(self, status="open"):
        return self._req("GET", "/v2/orders", params=dict(status=status, nested="true", limit=500))

    def order(self, oid):
        return self._req("GET", f"/v2/orders/{oid}", params=dict(nested="true"))

    def submit(self, **o):
        return self._req("POST", "/v2/orders", json=o)

    def replace(self, oid, **o):
        return self._req("PATCH", f"/v2/orders/{oid}", json=o)

    def cancel(self, oid):
        try:
            self._req("DELETE", f"/v2/orders/{oid}")
        except RuntimeError as e:
            print("  cancel:", e)

    def cancel_all(self):
        self._req("DELETE", "/v2/orders")

    def quote(self, sym):
        q = self._req("GET", f"/v2/stocks/{sym}/quotes/latest", base=DATA_URL, params=dict(feed="iex"))["quote"]
        return float(q.get("bp") or 0), float(q.get("ap") or 0)

    def news(self, symbols, since):
        out = {}
        for i in range(0, len(symbols), 40):
            res = self._req("GET", "/v1beta1/news", base=DATA_URL,
                            params=dict(symbols=",".join(symbols[i:i + 40]), start=since.astimezone(dt.timezone.utc).isoformat(),
                                        limit=50, sort="desc"))
            for n in res.get("news", []):
                for s in n.get("symbols", []):
                    out.setdefault(s, []).append(n.get("headline", ""))
        return out


# ============================================================================ market data (Yahoo)
def _pick(df, t):
    """yfinance returns ticker-level columns for one or many tickers depending on version."""
    if isinstance(df.columns, pd.MultiIndex):
        if t in df.columns.get_level_values(0):
            return df[t]
        if t in df.columns.get_level_values(-1):
            return df.xs(t, axis=1, level=-1)
        raise KeyError(t)
    return df


def ts_et(x):
    return pd.Timestamp(x).tz_convert(ET).to_pydatetime() if pd.Timestamp(x).tzinfo else pd.Timestamp(x).tz_localize(ET).to_pydatetime()


def yf_daily(tickers, period="1y"):
    import yfinance as yf
    out = {}
    for i in range(0, len(tickers), 100):
        chunk = tickers[i:i + 100]
        df = yf.download(chunk, period=period, interval="1d", auto_adjust=False, group_by="ticker",
                         threads=True, progress=False)
        for t in chunk:
            try:
                d = _pick(df, t).dropna(subset=["Close"])
                if len(d):
                    out[t] = d
            except KeyError:
                pass
    return out


def yf_intraday(tickers, period="5d", prepost=True):
    import yfinance as yf
    df = yf.download(tickers, period=period, interval="5m", prepost=prepost, auto_adjust=False,
                     group_by="ticker", threads=True, progress=False)
    out = {}
    for t in tickers:
        try:
            d = _pick(df, t).dropna(subset=["Close"])
            if len(d):
                d.index = d.index.tz_convert(ET)
                out[t] = d
        except KeyError:
            pass
    return out


def atr(d, n=14):
    h, l, c = d["High"], d["Low"], d["Close"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return float(tr.tail(n).mean())


def session_bars(d, day):
    s = d[(d.index.date == day)]
    return s[(s.index.time >= dt.time(9, 30)) & (s.index.time < dt.time(16, 0))]


def vwap(bars):
    tp = (bars["High"] + bars["Low"] + bars["Close"]) / 3
    v = bars["Volume"].replace(0, np.nan)
    return float((tp * v).sum() / v.sum()) if v.sum() > 0 else float(bars["Close"].iloc[-1])


def bars30(bars):
    return bars.resample("30min", origin="start_day", offset="30min").agg(
        dict(Open="first", High="max", Low="min", Close="last", Volume="sum")).dropna()


def next_resistance(daily, above):
    highs = daily["High"].iloc[-61:-1]
    cands = highs[highs > above * 1.001]
    return float(cands.min()) if len(cands) else math.inf


UA = {"User-Agent": "Mozilla/5.0 (trading-bots; github.com/aarondiaz214/trading-bots)"}


def _tables(url):
    import io
    r = requests.get(url, headers=UA, timeout=30)
    r.raise_for_status()
    return pd.read_html(io.StringIO(r.text))


def nasdaq100():
    """Nasdaq-100 {symbol: sector}. Wikipedia table (any column named Ticker/Symbol), then Nasdaq.com's
    own list API, then the last good list saved in state, then a bundled fallback list."""
    diag = []
    sources = [("wikipedia list", "https://en.wikipedia.org/wiki/List_of_Nasdaq-100_companies"),
               ("wikipedia", "https://en.wikipedia.org/wiki/Nasdaq-100"),
               ("stockanalysis.com", "https://stockanalysis.com/list/nasdaq-100-stocks/"),
               ("slickcharts.com", "https://www.slickcharts.com/nasdaq100")]
    for name, url in sources:
        try:
            tables = _tables(url)
        except Exception as e:
            diag.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
            continue
        for tb in tables:
            if isinstance(tb.columns, pd.MultiIndex):
                tb.columns = [" ".join(str(x) for x in c if "Unnamed" not in str(x)).strip() for c in tb.columns]
            cols = {str(c).strip().lower(): c for c in tb.columns}
            tcol = next((cols[k] for k in cols if k in ("ticker", "symbol", "ticker symbol")), None)
            if tcol is None or not 90 <= len(tb) <= 110:
                continue
            scol = next((cols[k] for k in cols if "sector" in k), None)
            out = {str(t).strip().replace(".", "-"): (str(tb[scol].iloc[i]) if scol is not None else "Unknown")
                   for i, t in enumerate(tb[tcol]) if str(t).strip().replace("-", "").replace(".", "").isalpha() and str(t).strip().isupper()}
            if len(out) >= 90:
                save("ndx_cache.json", out)
                journal("NDX_DIAG", source=name, count=len(out), notes=diag)
                return out, name
        diag.append(f"{name}: no 90-110 row ticker table")
    try:
        r = requests.get("https://api.nasdaq.com/api/quote/list-type/nasdaq100", timeout=15,
                         headers=dict(UA, Accept="application/json, text/plain, */*", Origin="https://www.nasdaq.com",
                                      Referer="https://www.nasdaq.com/"))
        r.raise_for_status()
        rows = r.json()["data"]["data"]["rows"]
        out = {str(x["symbol"]).strip().replace(".", "-").replace("/", "-"): "Unknown" for x in rows}
        if len(out) >= 90:
            save("ndx_cache.json", out)
            return out, "nasdaq.com"
    except Exception as e:
        print("Nasdaq-100 from Nasdaq.com failed:", e)
        diag.append(f"nasdaq.com error: {type(e).__name__}: {str(e)[:150]}")
    journal("NDX_DIAG", notes=diag)
    cached = load("ndx_cache.json", {})
    if len(cached) >= 90:
        return cached, "saved list"
    fb = json.loads((HERE / "ndx_fallback.json").read_text())["symbols"]
    return {s_: "Unknown" for s_ in fb}, "bundled fallback"


def universe_symbols():
    """S&P 500 + Nasdaq-100 with GICS sectors. Wikipedia first, a GitHub dataset as backup,
    then the last good list saved in state."""
    sectors = {}
    try:
        sp = _tables("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")[0]
        sectors.update({str(s).replace(".", "-"): sec for s, sec in zip(sp["Symbol"], sp["GICS Sector"])})
    except Exception as e:
        print("S&P 500 from Wikipedia failed:", e)
        try:
            import io
            r = requests.get("https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
                             headers=UA, timeout=30)
            r.raise_for_status()
            sp = pd.read_csv(io.StringIO(r.text))
            sec_col = next(c for c in sp.columns if "Sector" in c)
            sectors.update({str(s).replace(".", "-"): sec for s, sec in zip(sp["Symbol"], sp[sec_col])})
        except Exception as e2:
            print("S&P 500 backup failed:", e2)
    ndx, src = nasdaq100()
    added = 0
    for sym in ndx:
        if sym not in sectors:
            sectors[sym] = ndx[sym]
            added += 1
    journal("UNIVERSE", sp500=len(sectors) - added, ndx=len(ndx), ndx_source=src, ndx_added=added)
    if len(sectors) >= 400:
        save("universe_cache.json", sectors)
    else:
        cached = load("universe_cache.json", {})
        if len(cached) > len(sectors):
            print(f"using the saved list ({len(cached)} names) instead of {len(sectors)}")
            sectors = cached
    return list(sectors), sectors


# ============================================================================ jobs
def job_nightly(ap, day):
    U = RULES["universe"]
    syms, sectors = universe_symbols()
    if len(syms) < 100:
        tg(f"⚠️ Trend Join v2 nightly: could not download the S&amp;P 500 / Nasdaq-100 list ({len(syms)} names). "
           "Tomorrow's watchlist will be skipped; I'll retry on the next run.")
        journal("NIGHTLY_FAIL", names=len(syms))
        raise RuntimeError("universe download failed")
    daily = yf_daily(syms + ["SPY"])
    spy = daily["SPY"]["Close"]
    spy63 = float(spy.iloc[-1] / spy.iloc[-64] - 1) if len(spy) > 64 else 0.0
    keep = {}
    for s in syms:
        d = daily.get(s)
        if d is None or len(d) < 210:
            continue
        c = d["Close"]
        px, a = float(c.iloc[-1]), atr(d)
        sma50, sma200 = float(c.tail(50).mean()), float(c.tail(200).mean())
        avgv = float(d["Volume"].tail(20).mean())
        if not (U["min_price_usd"] <= px <= U["max_price_usd"] and avgv >= U["min_avg_volume"]
                and a / px * 100 >= U["min_atr_pct"] and px > sma50 and px > sma200 and sma50 > sma200):
            continue
        keep[s] = dict(close=px, high=float(d["High"].iloc[-1]), atr=a, sma50=sma50, sma200=sma200, avgv=avgv,
                       rs63=float(c.iloc[-1] / c.iloc[-64] - 1) - spy63, sector=sectors.get(s, "Unknown"),
                       resist=sorted({r2(x) for x in d["High"].iloc[-60:]}))
    save("prefilter.json", dict(date=day.isoformat(), stocks=keep))
    journal("NIGHTLY", passed=len(keep), of=len(syms))
    tg(f"🌙 <b>Trend Join v2 nightly prefilter</b>: {len(keep)} of {len(syms)} stocks pass trend and liquidity "
       f"(above 50 &amp; 200-day, ATR 2%+, 1M+ shares/day).")


def job_premarket(ap, day):
    pf = load("prefilter.json", {}).get("stocks", {})
    if not pf:
        tg("⚠️ Trend Join v2 premarket: no prefilter list yet (the nightly job runs after 6 PM ET).")
        return
    S = RULES["stocks_in_play"]
    intr = yf_intraday(list(pf), period="2d", prepost=True)
    gappers = []
    for s, info in pf.items():
        d = intr.get(s)
        if d is None:
            continue
        pre = d[(d.index.date == day) & (d.index.time < dt.time(9, 30))]
        if pre.empty:
            continue
        last = float(pre["Close"].iloc[-1])
        gap = (last / info["close"] - 1) * 100
        if gap >= S["min_gap_pct"] and last > info["high"] and pre["Volume"].sum() >= S["min_premarket_volume"]:
            gappers.append(dict(sym=s, gap=gap, pre_high=float(pre["High"].max()), pre_vol=int(pre["Volume"].sum()), **info))
    news = ap.news([g["sym"] for g in gappers], dt.datetime.combine(day - dt.timedelta(days=1), dt.time(16, 0), ET)) if gappers else {}
    watch, per_sector = [], {}
    for g in sorted(gappers, key=lambda x: -x["rs63"]):
        g["news"] = (news.get(g["sym"]) or [""])[0]
        if S["require_catalyst"] and not g["news"]:
            journal("SKIP", sym=g["sym"], why="no news catalyst", gap=round(g["gap"], 1))
            continue
        if per_sector.get(g["sector"], 0) >= RULES["leadership"]["max_per_sector"]:
            journal("SKIP", sym=g["sym"], why="sector cap", sector=g["sector"])
            continue
        per_sector[g["sector"]] = per_sector.get(g["sector"], 0) + 1
        watch.append(g)
        if len(watch) >= RULES["leadership"]["keep_top"]:
            break
    save("watchlist.json", dict(date=day.isoformat(), stocks=watch))
    journal("WATCHLIST", stocks=[w["sym"] for w in watch])
    if not watch:
        tg(f"📋 <b>Trend Join v2 watchlist</b> {day:%a %b %d}: no stock in play today "
           f"({len(gappers)} gapped 3%+ above yesterday's high; none passed news, trend and leadership). No trades today.")
        return
    lines = [f"📋 <b>Trend Join v2 watchlist</b> {day:%a %b %d} - {len(watch)} stock(s) in play"]
    for w in watch:
        lines.append(f"\n<b>{w['sym']}</b> +{w['gap']:.1f}% gap | premarket vol {w['pre_vol']:,} | 3-mo vs SPY {w['rs63']*100:+.0f}% | {html.escape(w['sector'])}\n"
                     f"Thesis: leader in an uptrend (above 50/200-day) gapping on news - "
                     f"<i>{html.escape(w['news'][:160])}</i>. Buy only on an opening-range breakout (10:05 ET) "
                     f"or a pullback that holds VWAP, with 2R+ room to target.")
    tg("\n".join(lines))


def market_gate(day):
    M = RULES["market_filter"]
    import yfinance as yf
    spy_d = yf.Ticker("SPY").history(period="1y", auto_adjust=False)
    vix = yf.Ticker("^VIX").history(period="5d")
    intr = yf_intraday(["SPY"], period="1d", prepost=False).get("SPY")
    bars = session_bars(intr, day) if intr is not None else pd.DataFrame()
    px = float(bars["Close"].iloc[-1]) if len(bars) else float(spy_d["Close"].iloc[-1])
    sma = float(spy_d["Close"].iloc[-(M["spy_above_sma_days"] + 1):-1].mean())
    vw = vwap(bars) if len(bars) else px
    v_last, v_prev = float(vix["Close"].iloc[-1]), float(vix["Close"].iloc[-2])
    v_chg = (v_last / v_prev - 1) * 100
    fails = []
    if px <= sma:
        fails.append(f"SPY {px:.2f} below its {M['spy_above_sma_days']}-day avg {sma:.2f}")
    if M["spy_above_vwap"] and px <= vw:
        fails.append(f"SPY below VWAP {vw:.2f}")
    if v_last >= M["vix_max"]:
        fails.append(f"VIX {v_last:.1f} >= {M['vix_max']}")
    if v_chg > M["vix_max_daily_change_pct"]:
        fails.append(f"VIX up {v_chg:.0f}% today")
    return not fails, fails, dict(spy=px, sma=sma, vwap=vw, vix=v_last, vix_chg=v_chg)


def risk_brake(ap, now, day_state):
    acct = ap.account()
    eq, last = float(acct["equity"]), float(acct["last_equity"])
    R = last * RULES["risk"]["risk_per_trade_pct"] / 100
    pnl = eq - last
    if now.time() < dt.time(12, 0):
        day_state["morning_peak"] = max(day_state.get("morning_peak", 0.0), pnl)
    peak = day_state.get("morning_peak", 0.0)
    if pnl <= RULES["risk"]["daily_loss_limit_r"] * R:
        return f"daily loss limit hit ({pnl / R:+.1f}R)", eq, R
    if peak > 0 and pnl < peak * (1 - RULES["risk"]["giveback_brake_pct_of_morning_profit"] / 100):
        return f"gave back 30%+ of the morning's profit (peak ${peak:,.0f}, now ${pnl:,.0f})", eq, R
    return None, eq, R


def rvol_ok(sym, intr_today, intr_hist, day):
    S = RULES["setups"]
    today = session_bars(intr_today, day)
    if today.empty:
        return False, 0.0
    t_end = today.index[-1].time()
    cum = float(today["Volume"].sum())
    past = []
    for dd in sorted({x for x in intr_hist.index.date if x < day})[-S["relative_volume_lookback_days"]:]:
        b = session_bars(intr_hist, dd)
        b = b[b.index.time <= t_end]
        if len(b):
            past.append(float(b["Volume"].sum()))
    avg = float(np.mean(past)) if past else 0.0
    rv = cum / avg if avg > 0 else 0.0
    return rv >= S["min_relative_volume"], rv


def plan_setup(slot, w, intr_today, daily, day):
    """Returns (plan dict) or (None, reason)."""
    A, E = RULES["setups"]["A_opening_range_breakout"], RULES["edge_checks"]
    bars = session_bars(intr_today, day)
    if len(bars) < 6:
        return None, "not enough bars yet"
    a, vw, last = w["atr"], vwap(bars), float(bars["Close"].iloc[-1])
    lo_day, tmult = float(bars["Low"].min()), RULES["setups"]["target_atr_mult_from_day_low"]
    if slot == hm(A["cycle_et"]):
        orb = bars[bars.index.time < dt.time(10, 0)]
        hi, lo = float(orb["High"].max()), float(orb["Low"].min())
        rng = hi - lo
        if rng > A["max_range_atr_mult"] * a:
            return None, f"opening range {rng:.2f} > {A['max_range_atr_mult']}x ATR"
        if not (last > vw and last > w["pre_high"]):
            return None, "not above VWAP and the premarket high"
        trig = hi + A["trigger_offset_atr_mult"] * a
        lim = trig + A["limit_offset_atr_mult"] * a
        stop = max(vw, (hi + lo) / 2)
        target = min(lo_day + tmult * a, next_resistance(daily, trig))
        setup = "A opening-range breakout"
    else:
        hod_i = bars["High"].idxmax()
        b30 = bars30(bars)
        b30 = b30[b30.index + pd.Timedelta(minutes=30) <= bars.index[-1] + pd.Timedelta(minutes=5)]
        if len(b30) < 2:
            return None, "no completed 30-min bar"
        lb = b30.iloc[-1]
        hod = float(bars["High"].max())
        if hod_i >= b30.index[-1]:
            return None, "high of day is in the latest bar (no pullback yet)"
        if float(lb["Close"]) <= vw:
            return None, "last 30-min bar closed below VWAP"
        trig = float(lb["High"]) + 0.01
        lim = trig + A["limit_offset_atr_mult"] * a
        pull_low = float(bars.loc[hod_i:]["Low"].min())
        stop = pull_low - 0.01
        target = min(lo_day + tmult * a, next_resistance(daily, trig))
        if target <= hod:
            return None, f"room target {target:.2f} is not above the high of day {hod:.2f}"
        setup = "B VWAP pullback"
    risk = trig - stop
    if risk <= 0:
        return None, "stop above trigger"
    if risk > E["max_stop_atr_mult"] * a:
        return None, f"stop {risk:.2f} wider than {E['max_stop_atr_mult']}x ATR ({a:.2f})"
    rr = (target - trig) / risk
    if rr < E["min_reward_risk"]:
        return None, f"only {rr:.1f}R of room to target (need {E['min_reward_risk']})"
    return dict(setup=setup, trigger=r2(trig), limit=r2(lim), stop=r2(stop), target=r2(target),
                risk=risk, rr=rr, vwap=vw, atr=a), None


def place(ap, w, p, eq, R):
    """Three bracket orders (thirds): TP at +1R, +2R and the room target. Stops sit at the broker."""
    X = RULES["risk"]
    qty = int(R // p["risk"])
    qty = min(qty, int(eq * X["max_position_pct"] / 100 // p["limit"]))
    if qty < 3:
        return None, f"size too small ({qty} sh) to scale out in thirds"
    thirds = [qty // 3, qty // 3, qty - 2 * (qty // 3)]
    tps = [p["trigger"] + p["risk"] * r for r in RULES["exits"]["scale_out_r"]] + [p["target"]]
    stop_lim = r2(p["stop"] - RULES["exits"]["stop_limit_offset_atr_mult"] * p["atr"])
    ids, mode = [], "bracket"
    tag = f"tj2-{w['sym']}-{now_et():%m%d%H%M}"
    for i, (q, tp) in enumerate(zip(thirds, tps)):
        o = dict(symbol=w["sym"], qty=str(q), side="buy", type="stop_limit", time_in_force="day",
                 stop_price=str(p["trigger"]), limit_price=str(p["limit"]), client_order_id=f"{tag}-{i}",
                 order_class="bracket", take_profit=dict(limit_price=str(r2(tp))),
                 stop_loss=dict(stop_price=str(p["stop"]), limit_price=str(stop_lim)))
        try:
            ids.append(ap.submit(**o)["id"])
        except RuntimeError as e:
            if i == 0 and "bracket" in str(e).lower():
                mode = "simple"      # broker won't take a stop-limit bracket: plain entry, exits attached on fill
                o = {k: v for k, v in o.items() if k not in ("order_class", "take_profit", "stop_loss")}
                ids.append(ap.submit(**o)["id"])
            else:
                for oid in ids:
                    ap.cancel(oid)
                return None, f"order rejected: {e}"
    trade = dict(sym=w["sym"], setup=p["setup"], entry_ids=ids, mode=mode, thirds=thirds, tps=[r2(x) for x in tps],
                 trigger=p["trigger"], stop=p["stop"], target=p["target"], risk=p["risk"], qty=qty,
                 placed=now_et().isoformat(), status="pending", atr=p["atr"])
    return trade, None


def manage(ap, trades, now, day):
    """Every run: expire stale entries, protect simple fills, breakeven at +1R, trail, 60-min time stop."""
    if not trades:
        return []
    E = RULES["exits"]
    pos = ap.positions()
    notes = []
    intr = yf_intraday(sorted({t["sym"] for t in trades}), period="1d", prepost=False)
    for t in trades:
        if t["status"] in ("closed", "expired"):
            continue
        orders = [ap.order(oid) for oid in t["entry_ids"]]
        filled = [o for o in orders if o["status"] == "filled"]
        if t["status"] == "pending":
            age = (now - ts_et(t["placed"])).total_seconds() / 60
            if not filled and age >= RULES["cycle"]["entry_order_expires_minutes"]:
                for o in orders:
                    ap.cancel(o["id"])
                t["status"] = "expired"
                journal("EXPIRED", sym=t["sym"], setup=t["setup"])
                continue
            if filled:
                t["status"], t["filled_at"] = "open", filled[0].get("filled_at") or now.isoformat()
                t["entry"] = float(filled[0]["filled_avg_price"])
                notes.append(f"✅ <b>{t['sym']} filled</b> at {t['entry']:.2f} ({t['setup']}); stop {t['stop']}, targets {', '.join(map(str, t['tps']))}")
                journal("FILLED", sym=t["sym"], entry=t["entry"])
        if t["status"] != "open":
            continue
        p = pos.get(t["sym"])
        if not p:
            t["status"] = "closed"
            notes.append(f"🏁 <b>{t['sym']}</b> trade closed at the broker (targets/stop).")
            journal("CLOSED", sym=t["sym"])
            continue
        if t["mode"] == "simple" and not t.get("protected"):
            q = int(float(p["qty"]))
            ap.submit(symbol=t["sym"], qty=str(q), side="sell", type="limit", time_in_force="day", order_class="oco",
                      take_profit=dict(limit_price=str(t["tps"][-1])), stop_loss=dict(stop_price=str(t["stop"])))
            t["protected"] = True
            notes.append(f"🛡 {t['sym']}: stop and target attached after the fill.")
        d = intr.get(t["sym"])
        bars = session_bars(d, day) if d is not None else pd.DataFrame()
        filled_at = ts_et(t["filled_at"])
        since = bars[bars.index >= pd.Timestamp(filled_at).floor("5min")] if len(bars) else bars
        last = float(p["current_price"])
        r_now = (last - t["entry"]) / t["risk"]
        hi_since = (float(since["High"].max()) - t["entry"]) / t["risk"] if len(since) else r_now
        t["max_r"] = max(t.get("max_r", r_now), r_now, hi_since)
        # time stop: not at +0.5R after 60 minutes -> close
        mins = (now - filled_at).total_seconds() / 60
        if mins >= E["time_stop_minutes"] and t["max_r"] < E["time_stop_min_r"]:
            close_symbol(ap, t["sym"])
            t["status"] = "closed"
            notes.append(f"⏱ <b>{t['sym']}</b> time stop: not at +{E['time_stop_min_r']}R after {E['time_stop_minutes']} min - closed at about {r_now:+.2f}R.")
            journal("TIME_STOP", sym=t["sym"], r=round(r_now, 2))
            continue
        if t["max_r"] < E["move_stop_to_breakeven_after_r"]:
            continue
        # +1R reached: remaining thirds go to breakeven; the LAST third also trails max(VWAP, last 30-min low)
        trail = 0.0
        if len(bars) >= 6:
            b30 = bars30(bars)
            trail = max(vwap(bars), float(b30["Low"].iloc[-2]) if len(b30) >= 2 else 0.0)
            if trail >= last:
                trail = 0.0
        live = ("new", "accepted", "held", "pending_new", "pending_replace", "replaced")
        leg_stops = t.setdefault("leg_stops", [t["stop"]] * len(orders))
        moved = []
        for i, o in enumerate(orders):
            legs = [g for g in (o.get("legs") or []) if g.get("type") in ("stop", "stop_limit") and g.get("status") in live]
            if t["mode"] == "simple":
                legs = [g for g in ap.orders("open") if g["symbol"] == t["sym"] and g["side"] == "sell"
                        and g.get("type") in ("stop", "stop_limit")] if i == 0 else []
            want = max(t["entry"], trail) if i == len(orders) - 1 else t["entry"]
            if want > leg_stops[i] + 0.01:
                for g in legs:
                    try:
                        ap.replace(g["id"], stop_price=str(r2(want)))
                        moved.append(f"{i + 1}/3 → {r2(want)}")
                    except RuntimeError as e:
                        print("  stop move failed:", e)
                leg_stops[i] = r2(want)
        if moved:
            notes.append(f"🔒 {t['sym']} (max {t['max_r']:+.1f}R): stops raised " + ", ".join(moved))
    return notes


def close_symbol(ap, sym):
    """Cancel the symbol's orders, then sell with a marketable limit (never a blank market order)."""
    for o in ap.orders("open"):
        if o["symbol"] == sym:
            ap.cancel(o["id"])
    time.sleep(1)
    p = ap.positions().get(sym)
    if not p:
        return
    qty = int(abs(float(p["qty"])))
    bid, _ = ap.quote(sym)
    px = bid if bid > 0 else float(p["current_price"])
    ap.submit(symbol=sym, qty=str(qty), side="sell", type="limit", time_in_force="day", limit_price=str(r2(px * 0.995)))


def job_cycle(ap, day, slot, now, trades, day_state):
    C = RULES["cycle"]
    wl = load("watchlist.json", {})
    watch = wl.get("stocks", []) if wl.get("date") == day.isoformat() else []
    ok, fails, m = market_gate(day)
    head = (f"⏰ <b>Trend Join v2 cycle {slot[0]:02d}:{slot[1]:02d} ET</b> | SPY {m['spy']:.2f} (50d {m['sma']:.2f}, VWAP {m['vwap']:.2f}) | "
            f"VIX {m['vix']:.1f} ({m['vix_chg']:+.0f}%)")
    open_now = [t for t in trades if t["status"] in ("pending", "open")]
    msgs = []
    if slot > hm(C["last_entry_cycle_et"]):
        return msgs
    if not ok:
        journal("GATE_FAIL", why=fails)
        if not day_state.get("gate_msg"):
            msgs.append(head + "\nMarket gate CLOSED: " + "; ".join(fails) + ". Managing open trades only.")
            day_state["gate_msg"] = True
        return msgs
    brake, eq, R = risk_brake(ap, now, day_state)
    if brake:
        journal("BRAKE", why=brake)
        msgs.append(head + f"\nNo new entries: {brake}.")
        return msgs
    if not watch:
        return msgs
    pf = load("prefilter.json", {}).get("stocks", {})
    syms = [w["sym"] for w in watch if w["sym"] not in {t["sym"] for t in open_now}]
    if not syms:
        return msgs
    intr_t = yf_intraday(syms, period="1d", prepost=False)
    intr_h = yf_intraday(syms, period="1mo", prepost=False)
    daily = yf_daily(syms, period="6mo")
    for w in watch:
        if w["sym"] not in syms or len(open_now) >= RULES["risk"]["max_open_trades"]:
            continue
        if slot != hm(RULES["setups"]["A_opening_range_breakout"]["cycle_et"]) and slot < hm(RULES["setups"]["B_vwap_pullback"]["first_cycle_et"]):
            continue
        s = w["sym"]
        if s not in intr_t or s not in daily:
            continue
        rv_ok, rv = rvol_ok(s, intr_t[s], intr_h.get(s, intr_t[s]), day)
        if not rv_ok:
            journal("SKIP", sym=s, why=f"relative volume {rv:.1f}x < 2x")
            continue
        p, why = plan_setup(slot, dict(w, **pf.get(s, {}), pre_high=w["pre_high"]), intr_t[s], daily[s], day)
        if not p:
            journal("SKIP", sym=s, why=why)
            continue
        trade, why = place(ap, w, p, eq, R)
        if not trade:
            journal("SKIP", sym=s, why=why)
            continue
        trades.append(trade)
        open_now.append(trade)
        journal("ORDER", **{k: v for k, v in trade.items() if k != "entry_ids"})
        msgs.append(f"🟢 <b>BUY-STOP {s}</b> ({p['setup']}) | {trade['qty']} sh in thirds\n"
                    f"Entry above {p['trigger']} (limit {p['limit']}) | stop {p['stop']} | 1R = ${p['risk']:.2f}/sh\n"
                    f"Targets: +1R {trade['tps'][0]}, +2R {trade['tps'][1]}, room target {p['target']} ({p['rr']:.1f}R)\n"
                    f"Thesis: {html.escape(w.get('news', '')[:140])} - leader (3-mo vs SPY {w['rs63']*100:+.0f}%) gapping "
                    f"{w['gap']:.1f}% with {rv:.1f}x volume; market gate open (SPY above 50-day and VWAP, VIX {m['vix']:.1f}).\n"
                    f"Order waits at Alpaca (paper) and expires in 30 min if not triggered.")
    return msgs


def job_flatten(ap, trades):
    pos = ap.positions()
    ap.cancel_all()
    if not pos:
        return None
    time.sleep(2)
    for s in pos:
        try:
            close_symbol(ap, s)
        except Exception as e:
            print("flatten", s, e)
    for t in trades:
        if t["status"] in ("open", "pending"):
            t["status"] = "closed"
    journal("FLATTEN", symbols=list(pos))
    return f"🧹 <b>Trend Join v2 flatten</b>: cancelled all orders and sent marketable-limit sells for {', '.join(pos)}."


def job_reconcile(ap, day, trades):
    pos = ap.positions()
    acct = ap.account()
    pnl = float(acct["equity"]) - float(acct["last_equity"])
    R = float(acct["last_equity"]) * RULES["risk"]["risk_per_trade_pct"] / 100
    taken = [t for t in trades if t.get("entry")]
    lines = [f"📊 <b>Trend Join v2 end of day</b> {day:%a %b %d}",
             f"Orders placed {len(trades)}, filled {len(taken)} | day P&amp;L ${pnl:+,.2f} ({pnl / R:+.2f}R) | equity ${float(acct['equity']):,.0f} (paper)"]
    if pos:
        lines.insert(1, "🚨 <b>STILL OPEN at the close:</b> " + ", ".join(f"{s} {p['qty']} sh" for s, p in pos.items())
                     + " - sending closing orders again.")
        for s in pos:
            try:
                close_symbol(ap, s)
            except Exception as e:
                print("reconcile close", s, e)
    journal("RECONCILE", pnl=round(pnl, 2), open=list(pos), filled=len(taken))
    return "\n".join(lines)


# ============================================================================ dispatcher
def main():
    """One pass. With --loop (used by GitHub during market hours) it keeps passing every
    LOOP_SECONDS until the session ends or the job nears GitHub's 6-hour limit, so a late or
    skipped GitHub schedule can't make it miss a cycle or the close-out."""
    if "--loop" not in sys.argv:
        return run_once()
    t0, last_save = time.time(), time.time()
    budget = float(os.environ.get("LOOP_BUDGET_MIN", "330")) * 60
    while True:
        try:
            run_once()
        except SystemExit:
            raise
        except Exception:
            traceback.print_exc()
        now = now_et()
        if time.time() - last_save > 15 * 60:
            save_state_to_repo()
            last_save = time.time()
        session_end = dt.datetime.combine(now.date(), dt.time(16, 15), ET)
        if not in_session_window(now) or now >= session_end or time.time() - t0 > budget:
            print(f"loop done at {now:%H:%M} ET after {(time.time() - t0) / 60:.0f} min")
            return 0
        time.sleep(LOOP_SECONDS)


LOOP_SECONDS = 90


def in_session_window(now):
    """09:00-16:15 ET on weekdays: the stretch where the loop keeps itself alive."""
    return now.weekday() < 5 and dt.time(9, 0) <= now.time() < dt.time(16, 15)


def save_state_to_repo():
    """Commit state mid-loop so a killed runner never loses trade records (GitHub only)."""
    ws = os.environ.get("GITHUB_WORKSPACE")
    if not ws:
        return
    import subprocess
    rel = os.path.relpath(STATE, ws)
    subprocess.run(["bash", os.path.join(ws, "scripts", "commit_state.sh"), rel], cwd=ws, check=False)


def run_once():
    now = now_et()
    day = now.date()
    if "--test" in sys.argv:
        ap = Alpaca()
        a = ap.account()
        ok = tg(f"✅ <b>Trend Join v2 now runs on GitHub + Alpaca paper</b>\nConnected: paper equity ${float(a['equity']):,.0f}, "
                f"buying power ${float(a['buying_power']):,.0f}. No IB Gateway or Mac needed.\n"
                "Schedule (ET): nightly prefilter 6 PM, watchlist 9:15, cycles 10:05-15:35, flat 15 min before the close.")
        return 0 if ok else 1
    ap = Alpaca()
    days = load("days.json", {})
    ds = days.setdefault(day.isoformat(), {})
    trades = load("trades.json", {}).get(day.isoformat(), [])
    msgs = []
    cal = ap.calendar(day)
    force = next((a.split("=")[1] for a in sys.argv if a.startswith("--job=")), None)
    try:
        # catch-up: if last night's prefilter is missing (first run, or GitHub skipped it), build it before the watchlist
        pf = load("prefilter.json", {})
        pf_date = pf.get("date")
        catch_up = (not force and cal and now.time() < dt.time(9, 10) and not ds.get("catch_up")
                    and (not pf.get("stocks") or not pf_date or dt.date.fromisoformat(pf_date) < ap.prev_trading_day(day)))
        if catch_up:
            ds["catch_up"] = True
            job_nightly(ap, day)
        if force == "nightly" or (not force and cal and now.time() >= dt.time(*hm(RULES["cycle"]["nightly_after_et"])) and not ds.get("nightly")):
            job_nightly(ap, day)
            if force != "nightly":
                ds["nightly"] = True
        if not cal and not force:
            print(f"{day} is not a trading day")
            return 0
        if cal:
            close = dt.datetime.combine(day, dt.time(*hm(cal["close"])), ET)
            pm = dt.time(*hm(RULES["cycle"]["premarket_scan_et"]))
            if force == "premarket" or (not force and pm <= now.time() < dt.time(9, 56) and not ds.get("premarket")):
                job_premarket(ap, day)
                ds["premarket"] = True
            in_mkt = dt.time(9, 30) <= now.time() and now < close
            flat_at = close - dt.timedelta(minutes=RULES["cycle"]["flatten_minutes_before_close"])
            if in_mkt and now < flat_at:
                msgs += manage(ap, trades, now, day)
                C = RULES["cycle"]
                slots, t = [], dt.datetime.combine(day, dt.time(*hm(C["first_cycle_et"])), ET)
                while t.time() <= dt.time(*hm(C["last_cycle_et"])) and t < flat_at:
                    slots.append(t)
                    t += dt.timedelta(minutes=C["interval_minutes"])
                due = [s for s in slots if s <= now < s + dt.timedelta(minutes=C["slot_window_minutes"])]
                if due and due[-1].strftime("%H:%M") not in ds.setdefault("cycles", []):
                    slot = (due[-1].hour, due[-1].minute)
                    msgs += job_cycle(ap, day, slot, now, trades, ds)
                    ds["cycles"].append(due[-1].strftime("%H:%M"))
            if now >= flat_at and now < close + dt.timedelta(hours=1):
                m = job_flatten(ap, trades)
                if m and not ds.get("flatten_msg"):
                    msgs.append(m)
                    ds["flatten_msg"] = True
            rec_at = close - dt.timedelta(minutes=RULES["cycle"]["reconcile_minutes_before_close"])
            if now >= rec_at and not ds.get("reconciled"):
                msgs.append(job_reconcile(ap, day, trades))
                ds["reconciled"] = True
    except Exception as e:
        traceback.print_exc()
        key = f"err-{type(e).__name__}-{now:%H}"
        if not ds.get(key):
            msgs.append(f"⚠️ Trend Join v2 error: {html.escape(str(e)[:300])}")
            ds[key] = True
    finally:
        all_trades = load("trades.json", {})
        all_trades[day.isoformat()] = trades
        save("trades.json", {k: v for k, v in all_trades.items() if k >= (day - dt.timedelta(days=30)).isoformat()})
        save("days.json", {k: v for k, v in days.items() if k >= (day - dt.timedelta(days=30)).isoformat()})
    if msgs:
        tg("\n\n".join(msgs))
    return 0


if __name__ == "__main__":
    sys.exit(main())

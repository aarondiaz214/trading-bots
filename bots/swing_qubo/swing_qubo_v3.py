"""
SWING-REVERSAL x QUBO  v3  (fixes from the Nov 30 2026 review)
==============================================================
Runs on top of swing_qubo_engine.py (v2). What v3 changes:

 1 UNIVERSE   The bot builds its own list every day: a Yahoo screener query for
              ~250 liquid US stocks (price > $7, 3-month avg volume > 1M,
              market cap > $2B), plus Yahoo's most-active/gainers/losers, plus
              the Barchart / Market Chameleon snapshot you give it.
 2 FRESH DATA Signals use COMPLETED trading days only (today's unfinished candle
              is dropped). BUY alerts only go out while the market is open, and
              only on live option quotes (bid and ask > 0, traded this session).
              Outside market hours a scan is a PREVIEW: nothing is sent.
              NYSE holidays and early closes are built in.
 3 EDGE       An outcome backtest of the exact same setup on each stock's last
              ~300 completed days: stop / target / 5-session time stop on the
              stock, measured in R, minus a cost haircut. edge_mode "filter"
              (default) alerts only sides that were profitable after costs with
              at least 30 past setups, and skips stocks whose own setups lost.
 4 EXITS      Every BUY alert becomes a paper position. Each scan checks open
              positions and sends a SELL alert on STOP, TARGET, +50% TAKE
              PROFIT, TIME STOP or near EXPIRY. Closed trades build a live
              track record (positions.csv).
 5 SIZE       A contract must fit inside 1R (risk_per_trade). If the ITM strike
              is too expensive the ATM one is tried; if neither fits: NO TRADE.
 6 CALENDAR   Fails closed: unknown earnings date = NO TRADE (ETFs exempt);
              dividend payers with no known ex-date get one estimated from their
              payment rhythm, and calls are blocked if it can't be estimated.
 7 NO CHASE   Live price must still be above the stop (calls) and less than
              halfway to the target, or the alert is skipped.

Alert/scan tool only. It never places orders. Educational, not advice.
"""
import datetime as dt
import json
import math
import os
import time

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

import swing_qubo_engine as E

NY = ZoneInfo("America/New_York")

CFG = dict(E.CONFIG)
CFG.update(
    risk_per_trade=500.0,        # 1R: the most premium you will put on one trade
    max_total_risk=2500.0,       # cap for the starred top-pick set
    universe_size=250,
    screen_min_price=7.0, screen_min_avgvol=1_000_000, screen_min_mcap=2e9,
    exclude=["GEV", "ETN", "HUBB", "VRT", "ANET", "CEG", "VST", "NEE", "BE", "COHR"],
    edge_mode="filter",          # "filter" = only proven sides/stocks alert; "label" = show stats only
    edge_min_n=30, edge_cost_R=0.10, edge_lookback=300, edge_stock_min_n=8,
    take_profit_pct=0.50,        # Thomsett: take profits when they appear
    chase_limit=0.5,
    data_dir=None,               # None = Google Drive folder if mounted, else /content/swing_qubo
)

# NYSE full-day holidays and 1 pm early closes, 2026-2027
HOLIDAYS = {dt.date(*d) for d in [
    (2026, 1, 1), (2026, 1, 19), (2026, 2, 16), (2026, 4, 3), (2026, 5, 25), (2026, 6, 19),
    (2026, 7, 3), (2026, 9, 7), (2026, 11, 26), (2026, 12, 25),
    (2027, 1, 1), (2027, 1, 18), (2027, 2, 15), (2027, 3, 26), (2027, 5, 31), (2027, 6, 18),
    (2027, 7, 5), (2027, 9, 6), (2027, 11, 25), (2027, 12, 24)]}
EARLY_CLOSE = {dt.date(2026, 11, 27), dt.date(2026, 12, 24), dt.date(2027, 11, 26)}


# ---------------------------------------------------------------- calendar
def is_trading_day(d):
    return d.weekday() < 5 and d not in HOLIDAYS


def close_minutes(d):
    return 13 * 60 if d in EARLY_CLOSE else 16 * 60


def session(now=None):
    """'open', 'pre', 'after' or 'closed' for the US stock market."""
    now = now or dt.datetime.now(NY)
    d = now.date()
    if not is_trading_day(d):
        return "closed"
    t = now.hour * 60 + now.minute
    if t < 9 * 60 + 30:
        return "pre"
    return "open" if t < close_minutes(d) else "after"


def market_open(now=None):
    now = now or dt.datetime.now(NY)
    t = now.hour * 60 + now.minute
    return session(now) == "open" and 9 * 60 + 35 <= t <= close_minutes(now.date()) - 5


def next_trading_day(d):
    d += dt.timedelta(days=1)
    while not is_trading_day(d):
        d += dt.timedelta(days=1)
    return d


def prev_trading_day(d):
    d -= dt.timedelta(days=1)
    while not is_trading_day(d):
        d -= dt.timedelta(days=1)
    return d


def add_sessions(d, n):
    for _ in range(n):
        d = next_trading_day(d)
    return d


def last_completed_session(now=None):
    """Most recent trading day whose candle is finished (15 min after the close)."""
    now = now or dt.datetime.now(NY)
    d = now.date()
    if is_trading_day(d) and now.hour * 60 + now.minute >= close_minutes(d) + 15:
        return d
    return prev_trading_day(d)


def entry_day(now=None):
    now = now or dt.datetime.now(NY)
    d = now.date()
    return d if session(now) in ("pre", "open") else next_trading_day(d)


# ---------------------------------------------------------------- storage
def data_dir(cfg):
    d = cfg.get("data_dir") or ("/content/drive/MyDrive/SwingQUBO" if os.path.isdir("/content/drive/MyDrive")
                                else ("/content/swing_qubo" if os.path.isdir("/content") else "swing_qubo_data"))
    os.makedirs(d, exist_ok=True)
    return d


POS_COLS = ["contract", "ticker", "side", "expiry", "strike", "entry_date", "entry_ask", "contracts",
            "stock_entry", "stop", "target", "time_stop", "status", "exit_date", "exit_reason",
            "exit_bid", "stock_exit", "pnl", "pnl_pct"]


def load_positions(cfg):
    p = os.path.join(data_dir(cfg), "positions.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        for c in POS_COLS:
            if c not in df.columns:
                df[c] = None
        return df[POS_COLS].astype(object)
    return pd.DataFrame(columns=POS_COLS).astype(object)


def save_positions(df, cfg):
    df.to_csv(os.path.join(data_dir(cfg), "positions.csv"), index=False)


# ---------------------------------------------------------------- data
class YahooData3(E.YahooData):
    """Yahoo Finance via yfinance: auto-universe, cached completed bars, live quotes."""

    def __init__(self):
        super().__init__()
        self._hist, self._hist_key = {}, None

    def universe(self, cfg):
        out = []
        try:
            from yfinance import EquityQuery as Q
            q = Q("and", [Q("eq", ["region", "us"]),
                          Q("gt", ["intradayprice", cfg["screen_min_price"]]),
                          Q("gt", ["avgdailyvol3m", cfg["screen_min_avgvol"]]),
                          Q("gt", ["intradaymarketcap", cfg["screen_min_mcap"]])])
            res = self.yf.screen(q, sortField="dayvolume", sortAsc=False, size=min(250, cfg["universe_size"]))
            out += [x["symbol"] for x in res.get("quotes", [])]
            print("  Yahoo liquid-stock screen:", len(out), "names")
        except Exception as e:
            print("  Yahoo custom screen failed (%s); using predefined screens only" % str(e)[:80])
        return out + self.screens()

    def histories(self, tickers, through):
        """Daily bars through the given day only (the unfinished day is dropped). Cached per day."""
        if self._hist_key != str(through):
            self._hist, self._hist_key = {}, str(through)
        need = [t for t in tickers if t not in self._hist]
        for k in range(0, len(need), 80):
            chunk = need[k:k + 80]
            try:
                df = self.yf.download(chunk, period="2y", interval="1d", auto_adjust=False,
                                      group_by="ticker", threads=True, progress=False)
            except Exception as e:
                print("  download failed:", str(e)[:80])
                df = None
            for t in chunk:
                try:
                    h = df[t] if isinstance(df.columns, pd.MultiIndex) else df
                    h = h[["Open", "High", "Low", "Close", "Volume"]].dropna()
                    h = h[[x.date() <= through for x in h.index]]
                    self._hist[t] = h
                except Exception:
                    self._hist[t] = None
        return {t: self._hist.get(t) for t in tickers}

    def live_price(self, tk):
        try:
            p = float(self.yf.Ticker(tk).fast_info["last_price"])
            if p > 0:
                return p
        except Exception:
            pass
        h = self.yf.Ticker(tk).history(period="1d", interval="1m")
        return float(h["Close"].iloc[-1])

    def events(self, tk):
        """Earnings + ex-dividend with fail-closed flags."""
        t = self.yf.Ticker(tk)
        today = dt.date.today()
        ev = dict(earnings=None, earnings_known=False, earnings_note="unknown",
                  exdiv=None, div_payer=False, exdiv_note="", etf=False)
        try:
            ev["etf"] = (t.info or {}).get("quoteType") == "ETF"
        except Exception:
            pass
        cal = {}
        try:
            cal = t.calendar or {}
            if not isinstance(cal, dict):
                cal = {}
        except Exception:
            pass
        dates = []
        e = cal.get("Earnings Date")
        if isinstance(e, (list, tuple)):
            dates += [pd.Timestamp(x).date() for x in e]
        elif e is not None:
            dates.append(pd.Timestamp(e).date())
        if not any(d >= today for d in dates):
            try:
                ed = t.get_earnings_dates(limit=8)
                if ed is not None and len(ed):
                    dates += [pd.Timestamp(x).date() for x in ed.index]
            except Exception:
                pass
        fut = sorted(d for d in dates if d >= today)
        past = sorted(d for d in dates if d < today)
        if fut:
            ev.update(earnings=fut[0], earnings_known=True, earnings_note="next %s" % fut[0])
        elif past and past[-1] >= today - dt.timedelta(days=60):
            ev.update(earnings_known=True, earnings_note="reported %s, next ~3 months out" % past[-1])
        try:
            dv = t.dividends
            idx = sorted(pd.Timestamp(x).date() for x in dv.index) if dv is not None else []
            recent = [d for d in idx if d >= today - dt.timedelta(days=400)]
            ev["div_payer"] = bool(recent)
            x = cal.get("Ex-Dividend Date")
            if x is not None and pd.Timestamp(x).date() >= today:
                ev.update(exdiv=pd.Timestamp(x).date(), exdiv_note="announced")
            elif len(recent) >= 2:
                step = int(np.median([(b - a).days for a, b in zip(recent[:-1], recent[1:])]))
                nxt = recent[-1] + dt.timedelta(days=step)
                while nxt < today:
                    nxt += dt.timedelta(days=step)
                ev.update(exdiv=nxt, exdiv_note="estimated")
        except Exception:
            pass
        return ev

    def chain(self, tk, today, lo, hi):
        t = self.yf.Ticker(tk)
        out = []
        for e in t.options:
            dte = (dt.date.fromisoformat(e) - today).days
            if lo <= dte <= hi:
                oc = t.option_chain(e)
                for kind, tab in (("call", oc.calls), ("put", oc.puts)):
                    for _, r in tab.iterrows():
                        lt = r.get("lastTradeDate")
                        try:
                            lt = pd.Timestamp(lt).tz_convert(NY).date() if pd.Timestamp(lt).tzinfo else pd.Timestamp(lt).date()
                        except Exception:
                            lt = None
                        out.append(dict(kind=kind, expiry=e, dte=dte, strike=float(r["strike"]),
                                        bid=float(r.get("bid") or 0), ask=float(r.get("ask") or 0),
                                        last=float(r.get("lastPrice") or 0), oi=float(r.get("openInterest") or 0),
                                        iv=float(r.get("impliedVolatility") or 0), last_trade=lt))
        return out

    def option_bid(self, tk, expiry, strike, side):
        oc = self.yf.Ticker(tk).option_chain(expiry)
        tab = oc.calls if side == "call" else oc.puts
        row = tab[np.isclose(tab["strike"].astype(float), float(strike))]
        return float(row["bid"].iloc[0]) if len(row) else None


# ---------------------------------------------------------------- plan + backtest
def make_plan(d, i, side, swing_px):
    """Stop / target in stock prices; the SAME rule live and in the backtest."""
    S, atr = float(d["Close"].iloc[i]), float(d["atr"].iloc[i])
    if side == "call":
        stop = min(swing_px * 0.998, S - atr)
        target = float(d["High"].iloc[i - 25:i - 1].max())
        risk, reward = S - stop, target - S
    else:
        stop = max(swing_px * 1.002, S + atr)
        target = float(d["Low"].iloc[i - 25:i - 1].min())
        risk, reward = stop - S, S - target
    room = reward / risk if risk > 0 else 0.0
    return dict(entry=S, stop=stop, target=target, risk=risk, reward=reward, room=room)


def walk_outcome(d, i, side, p, H):
    """R result of one past setup: stop first (gaps fill at the open), then target, else time stop."""
    for k in range(1, H + 1):
        o, h, l = d["Open"].iloc[i + k], d["High"].iloc[i + k], d["Low"].iloc[i + k]
        if side == "call":
            if l <= p["stop"]:
                return (min(o, p["stop"]) - p["entry"]) / p["risk"]
            if h >= p["target"]:
                return p["room"]
        else:
            if h >= p["stop"]:
                return (p["entry"] - max(o, p["stop"])) / p["risk"]
            if l <= p["target"]:
                return p["room"]
    c = d["Close"].iloc[i + H]
    return ((c - p["entry"]) if side == "call" else (p["entry"] - c)) / p["risk"]


def setup_at(d, i, cfg):
    st = E.stage(d, i)
    side = "call" if st == 2 else "put" if st == 4 else None
    if side is None:
        return None
    sig, swing = E.signal(d, i, side, cfg["taz_tol"], cfg["setup_lookback"])
    if not sig:
        return None
    got, contra = E.confirmers(d, i, side)
    if not got or contra:
        return None
    p = make_plan(d, i, side, swing)
    if p["room"] < cfg["min_room_R"] or p["risk"] <= 0:
        return None
    return side, p, got


def backtest_edge(hists, cfg, through):
    """Outcome backtest of the exact live rules; cached once per completed session."""
    path = os.path.join(data_dir(cfg), "edge_%s.json" % through)
    if os.path.exists(path):
        return json.load(open(path))
    H, R, per = cfg["hold_days"], {"call": [], "put": []}, {}
    for tk, d in hists.items():
        n = len(d)
        for i in range(max(60, n - cfg["edge_lookback"]), n - H - 1):
            s = setup_at(d, i, cfg)
            if s is None:
                continue
            side, p, _ = s
            r = float(walk_outcome(d, i, side, p, H))
            R[side].append(r)
            per.setdefault("%s|%s" % (tk, side), []).append(r)
    out = {"through": str(through), "sides": {}, "stocks": {}}
    for side, rs in R.items():
        n = len(rs)
        avg = float(np.mean(rs)) if n else 0.0
        net = avg - cfg["edge_cost_R"]
        out["sides"][side] = dict(n=n, win=float(np.mean([r > 0 for r in rs])) if n else 0.0,
                                  avg_R=round(avg, 3), net_R=round(net, 3),
                                  proven=bool(n >= cfg["edge_min_n"] and net > 0))
    for k, rs in per.items():
        out["stocks"][k] = dict(n=len(rs), net_R=round(float(np.mean(rs)) - cfg["edge_cost_R"], 3))
    json.dump(out, open(path, "w"))
    return out


# ---------------------------------------------------------------- scan
def scan(data, cfg, manual=(), now=None, verbose=True):
    now = now or dt.datetime.now(NY)
    sess, through, today = session(now), last_completed_session(now), now.date()
    live = sess == "open"
    t_entry = entry_day(now)
    time_stop = add_sessions(t_entry, cfg["hold_days"])
    excl = set(cfg.get("exclude", []))
    names = list(dict.fromkeys([t.upper() for t in list(manual) + data.universe(cfg)]))
    names = [t for t in names if t not in excl and "." not in t and "^" not in t and "=" not in t]
    raw = data.histories(names, through)
    hists = {t: E.indicators(h) for t, h in raw.items() if h is not None and len(h) >= 260}
    edge = backtest_edge(hists, cfg, through)
    if verbose:
        print("Session: %s | signals use completed bars through %s | %d names with history" %
              (sess.upper(), through, len(hists)))
        for s in ("call", "put"):
            e = edge["sides"][s]
            print("  backtest %-4s: %4d past setups, win %.0f%%, avg %+.2fR, after costs %+.2fR -> %s" %
                  (s, e["n"], 100 * e["win"], e["avg_R"], e["net_R"], "PROVEN" if e["proven"] else "NOT PROVEN"))
    rows, cands = [], []
    for tk in names:
        if tk not in hists:
            rows.append(dict(ticker=tk, verdict="NO DATA", failed="DATA", note="no 2y daily history"))
    for tk, d in hists.items():
        i = len(d) - 1
        S = float(d["Close"].iloc[i])
        res = dict(ticker=tk, price=round(S, 2))

        def fail(gate, **kw):
            rows.append(dict(res, verdict="NO TRADE", failed=gate, **kw))

        if not (S >= cfg["min_price"] and d["vol50"].iloc[i] >= cfg["min_avg_vol"]):
            fail("STOCK"); continue
        st = E.stage(d, i)
        side = "call" if st == 2 else "put" if st == 4 else None
        res.update(stage=st, side=side or "-")
        if side is None:
            fail("TREND"); continue
        sig, swing = E.signal(d, i, side, cfg["taz_tol"], cfg["setup_lookback"])
        if not sig:
            fail("SETUP"); continue
        got, contra = E.confirmers(d, i, side)
        res.update(confirm=", ".join(got) or "-", contra=", ".join(contra) or "-")
        if not got or contra:
            fail("CONFIRM"); continue
        p = make_plan(d, i, side, swing)
        res.update(stop=round(p["stop"], 2), target=round(p["target"], 2), room_R=round(p["room"], 2))
        if p["room"] < cfg["min_room_R"]:
            fail("ROOM"); continue
        se, sk = edge["sides"][side], edge["stocks"].get("%s|%s" % (tk, side), dict(n=0, net_R=0.0))
        res.update(bt_side_n=se["n"], bt_side_netR=se["net_R"], bt_stock_n=sk["n"], bt_stock_netR=sk["net_R"],
                   side_proven=se["proven"])
        if cfg["edge_mode"] == "filter":
            if not se["proven"]:
                fail("EDGE", note="%s setups not profitable in backtest (%+.2fR, n=%d)" % (side, se["net_R"], se["n"])); continue
            if sk["n"] >= cfg["edge_stock_min_n"] and sk["net_R"] <= 0:
                fail("EDGE", note="this stock's past %s setups lost (%+.2fR, n=%d)" % (side, sk["net_R"], sk["n"])); continue
        ev = data.events(tk)
        win_end = time_stop + dt.timedelta(days=2)
        if not ev["etf"] and not ev["earnings_known"]:
            fail("CALENDAR", note="earnings date unknown (fail closed)"); continue
        if ev["earnings"] is not None and today <= ev["earnings"] <= win_end:
            fail("CALENDAR", note="earnings %s" % ev["earnings"]); continue
        if side == "call" and ev["div_payer"] and ev["exdiv"] is None:
            fail("CALENDAR", note="dividend payer, ex-date unknown (fail closed)"); continue
        if side == "call" and ev["exdiv"] is not None and today <= ev["exdiv"] <= win_end:
            fail("CALENDAR", note="ex-dividend %s (%s)" % (ev["exdiv"], ev["exdiv_note"])); continue
        res.update(earnings=ev["earnings_note"])
        px = S
        if live:
            try:
                px = data.live_price(tk)
            except Exception as e:
                fail("QUOTES", note="no live price: %s" % str(e)[:40]); continue
            res.update(live_price=round(px, 2))
            beyond = (px <= p["stop"]) if side == "call" else (px >= p["stop"])
            halfway = p["entry"] + cfg["chase_limit"] * (p["target"] - p["entry"])
            chased = (px >= halfway) if side == "call" else (px <= halfway)
            if beyond:
                fail("NO_CHASE", note="price already through the stop"); continue
            if chased:
                fail("NO_CHASE", note="already more than halfway to target"); continue
        try:
            chain = data.chain(tk, today, cfg["short_dte"][0], cfg["long_dte"][1])
        except Exception as e:
            rows.append(dict(res, verdict="NO DATA", failed="DATA", note="chain: " + str(e)[:50])); continue
        rets = d["ret"].dropna().iloc[-252:].values
        dist, dof = E.calibrate(rets)
        sig_d = 0.6 * d["ret"].iloc[-20:].std() + 0.4 * d["ret"].iloc[-60:].std()
        hv20 = d["ret"].iloc[-20:].std() * math.sqrt(252)
        paths = E.simulate(px, sig_d, 0.0, cfg["hold_days"], dist, dof, cfg["n_paths"], cfg["seed"])
        plan = dict(side=side, stop=p["stop"], target=p["target"])
        best = None
        for o in E.pick_options(chain, px, side, cfg):
            fresh = o["bid"] > 0 and o["ask"] > 0 and (o.get("last_trade") is None or o["last_trade"] >= through)
            ask = o["ask"] if o["ask"] > 0 else o["last"]
            bid = o["bid"] if o["bid"] > 0 else o["last"]
            if ask <= 0:
                continue
            mid = 0.5 * (ask + bid)
            spread = (ask - bid) / mid if mid > 0 else 9
            iv = o["iv"] if o["iv"] > 0.01 else E.implied_vol(mid, px, o["strike"], o["dte"] / 365, cfg["rate"], side)
            if not iv == iv:
                continue
            liq = o["oi"] >= cfg["min_oi"] and spread <= cfg["max_spread_pct"]
            cost = ask * 100
            fits = cost <= cfg["risk_per_trade"]
            m = E.evaluate_option(paths, plan, dict(strike=o["strike"], dte=o["dte"], iv=iv, ask=ask,
                                                    half_spread=(ask - bid) / 2), cfg)
            score = 4 * liq + 2 * fits + 1 * fresh + m["exp_R"]
            if best is None or score > best["score"]:
                best = dict(o, **m, score=score, liq=liq, fits=fits, fresh=fresh, spread_pct=spread,
                            iv_used=iv, ask_used=ask, bid_used=bid, cost=cost)
        if best is None:
            fail("CONTRACT", note="no ATM / 1-ITM option in the expiry windows"); continue
        res.update(contract="%s %s %g%s" % (tk, best["expiry"], best["strike"], "C" if side == "call" else "P"),
                   expiry=best["expiry"], strike=best["strike"], tenor=best["tenor"],
                   bid=round(best["bid_used"], 2), ask=round(best["ask_used"], 2), cost_1=round(best["cost"]),
                   oi=int(best["oi"]), spread=round(best["spread_pct"], 3), iv=round(best["iv_used"], 3),
                   iv_hv=round(best["iv_used"] / hv20, 2) if hv20 > 0 else None, delta=round(best["ls_delta"], 2),
                   exp_R=round(best["exp_R"], 3), dist="%s%s" % (dist, dof or ""), time_stop=str(time_stop))
        if not best["liq"]:
            fail("CONTRACT", note="OI %d, spread %.0f%%" % (best["oi"], 100 * best["spread_pct"])); continue
        if live and not best["fresh"]:
            fail("QUOTES", note="no live bid/ask this session"); continue
        if not best["fits"]:
            fail("SIZE", note="1 contract = $%d > $%d risk" % (best["cost"], cfg["risk_per_trade"])); continue
        if hv20 > 0 and best["iv_used"] / hv20 > cfg["max_iv_hv"]:
            fail("IV_CHECK"); continue
        contracts = int(cfg["risk_per_trade"] // best["cost"])
        res.update(contracts=contracts, total_cost=round(contracts * best["cost"]))
        cands.append(dict(res, quality=0.25 * len(got) + min(p["room"], 3.0) / 3.0, sd_R=best["sd_R"],
                          risk_dollars=contracts * best["cost"],
                          delta_dollars=(1 if side == "call" else -1) * abs(best["ls_delta"]) * 100 * contracts * px))
    chosen = []
    if cands:
        Rm = pd.DataFrame({c["ticker"]: hists[c["ticker"]]["ret"].iloc[-60:] for c in cands}).corr().fillna(0).values
        chosen = E.qubo_basket([dict(c, exp_R=c["quality"]) for c in cands], Rm, cfg)
    for j, c in enumerate(cands):
        c = {k: v for k, v in c.items() if k not in ("sd_R", "risk_dollars", "delta_dollars")}
        word = "BUY" if live else "PREVIEW"
        c["verdict"] = "%s %s" % (word, "CALL" if c["side"] == "call" else "PUT")
        c["top_pick"] = j in chosen
        rows.append(c)
    out = pd.DataFrame(rows)
    if "top_pick" not in out.columns:
        out["top_pick"] = False
    out["top_pick"] = out["top_pick"].fillna(False).astype(bool)
    rank = out["verdict"].map(lambda v: 0 if v.startswith(("BUY", "PREVIEW")) else 1 if v == "NO TRADE" else 2)
    out = out.assign(_o=rank).sort_values(["_o", "top_pick", "ticker"], ascending=[True, False, True]).drop(columns="_o")
    return out, edge


# ---------------------------------------------------------------- alerts
def money(x):
    x = float(x)
    return ("+" if x >= 0 else "-") + "$" + format(abs(x), ",.0f")


def _box(lines):
    w = max(len(x) for x in lines) + 2
    top = "+" + "-" * w + "+"
    body = ["| " + x.ljust(w - 1) + "|" for x in lines]
    return "\n".join([top, body[0], top] + body[1:] + [top])


def buy_card(r):
    side = "CALL" if r["side"] == "call" else "PUT"
    sw, tw = ("below", "up to") if r["side"] == "call" else ("above", "down to")
    lines = ["BUY %s  %s  %s" % (side, r["ticker"], "* TOP PICK" if r.get("top_pick") else ""),
             "Contract : %s %s $%g %s" % (r["ticker"], r["expiry"], r["strike"], side),
             "Buy      : %d contract(s) at about $%.2f = $%d" % (r["contracts"], r["ask"], r["total_cost"]),
             "Stock now: $%.2f" % r.get("live_price", r["price"]),
             "Stop     : sell if stock trades %s $%.2f" % (sw, r["stop"]),
             "Target   : sell when stock moves %s $%.2f" % (tw, r["target"]),
             "Profit   : sell if the option gains 50%",
             "Time stop: sell by %s (5 sessions)" % r["time_stop"],
             "Backtest : %s setups %+.2fR after costs (n=%d)" % (side.lower(), r["bt_side_netR"], r["bt_side_n"]),
             "This stock: %+.2fR (n=%d)" % (r["bt_stock_netR"], r["bt_stock_n"]),
             "Earnings : %s" % r.get("earnings", "-"),
             "Why      : %s" % r["confirm"]]
    return _box(lines)


def sell_card(p, record):
    side = "CALL" if p["side"] == "call" else "PUT"
    lines = ["SELL %s  %s   %s" % (side, p["ticker"], p["exit_reason"]),
             "Contract : %s %s $%g %s" % (p["ticker"], p["expiry"], float(p["strike"]), side),
             "Bought   : $%.2f x %d on %s" % (float(p["entry_ask"]), int(p["contracts"]), p["entry_date"]),
             "Now      : bid $%.2f   stock $%.2f" % (float(p["exit_bid"]), float(p["stock_exit"])),
             "Paper P&L: %s (%+.0f%%)" % (money(p["pnl"]), 100 * float(p["pnl_pct"])),
             "Record   : %s" % record]
    return _box(lines)


def track_record(pos):
    c = pos[pos["status"] == "CLOSED"]
    if not len(c):
        return "no closed trades yet"
    pnl = c["pnl"].astype(float)
    return "%d closed, %d wins (%.0f%%), total %s" % (len(c), int((pnl > 0).sum()), 100 * (pnl > 0).mean(), money(pnl.sum()))


def send_cards(title, cards):
    import html
    if not cards:
        return True
    msgs, cur = [], "<b>%s</b>  %s" % (html.escape(title), dt.datetime.now(NY).strftime("%b %d %H:%M ET"))
    for c in cards:
        block = "\n<pre>" + html.escape(c) + "</pre>"
        if len(cur) + len(block) > 3800:
            msgs.append(cur)
            cur = ""
        cur += block
    msgs.append(cur)
    return all(E.tg_send(m) for m in msgs)


def alert_buys(out, cfg, now=None):
    """Send new BUY alerts (market open only) and open paper positions for them."""
    now = now or dt.datetime.now(NY)
    buys = out[out["verdict"].isin(["BUY CALL", "BUY PUT"])]
    if not len(buys):
        print("No BUY alerts (market %s)." % session(now))
        return 0
    pos = load_positions(cfg)
    held = set(pos.loc[pos["status"] == "OPEN", "contract"])
    new = [r for _, r in buys.iterrows() if r["contract"] not in held]
    if not new:
        print("All BUY setups are already open positions.")
        return 0
    ok = send_cards("Swing-Reversal x QUBO: %d BUY" % len(new), [buy_card(r) for r in new])
    print("Telegram: %d BUY card(s) %s" % (len(new), "sent" if ok else "FAILED"))
    if ok:
        add = pd.DataFrame([dict(contract=r["contract"], ticker=r["ticker"], side=r["side"], expiry=r["expiry"],
                                 strike=r["strike"], entry_date=str(now.date()), entry_ask=r["ask"],
                                 contracts=r["contracts"], stock_entry=r.get("live_price", r["price"]),
                                 stop=r["stop"], target=r["target"], time_stop=r["time_stop"], status="OPEN")
                            for r in new])
        save_positions(pd.concat([pos, add], ignore_index=True), cfg)
    return len(new) if ok else 0


def check_exits(data, cfg, now=None):
    """SELL alerts for open paper positions: stop, target, +50%, time stop, expiry."""
    now = now or dt.datetime.now(NY)
    pos = load_positions(cfg)
    if not (pos["status"] == "OPEN").any():
        return 0
    today, cards = now.date(), []
    for idx, p in pos[pos["status"] == "OPEN"].iterrows():
        try:
            px = data.live_price(p["ticker"])
            bid = data.option_bid(p["ticker"], p["expiry"], p["strike"], p["side"]) or 0.0
        except Exception as e:
            print("  exit check failed for", p["contract"], str(e)[:60])
            continue
        call = p["side"] == "call"
        reason = None
        if (px <= float(p["stop"])) if call else (px >= float(p["stop"])):
            reason = "STOP HIT"
        elif (px >= float(p["target"])) if call else (px <= float(p["target"])):
            reason = "TARGET HIT"
        elif bid >= float(p["entry_ask"]) * (1 + cfg["take_profit_pct"]):
            reason = "TAKE PROFIT +%d%%" % int(100 * cfg["take_profit_pct"])
        elif today >= dt.date.fromisoformat(str(p["time_stop"])):
            reason = "TIME STOP"
        elif (dt.date.fromisoformat(str(p["expiry"])) - today).days <= 1:
            reason = "EXPIRY"
        if reason:
            pnl = (bid - float(p["entry_ask"])) * 100 * int(p["contracts"])
            pos.loc[idx, ["status", "exit_date", "exit_reason", "exit_bid", "stock_exit", "pnl", "pnl_pct"]] = [
                "CLOSED", str(today), reason, bid, px, round(pnl, 2), round(bid / float(p["entry_ask"]) - 1, 4)]
            cards.append(idx)
    if cards:
        rec = track_record(pos)
        ok = send_cards("Swing-Reversal x QUBO: SELL", [sell_card(pos.loc[i], rec) for i in cards])
        print("Telegram: %d SELL card(s) %s" % (len(cards), "sent" if ok else "FAILED"))
        save_positions(pos, cfg)
    return len(cards)


def run_forever(data, cfg, manual=(), every_min=30):
    """Market hours only (holidays/early closes respected): exits first, then a scan."""
    print("Auto mode: every %d min while the market is open. Paper positions: %s" %
          (every_min, os.path.join(data_dir(cfg), "positions.csv")))
    while True:
        now = dt.datetime.now(NY)
        if market_open(now):
            try:
                n_exit = check_exits(data, cfg, now)
                out, _ = scan(data, cfg, manual, now, verbose=False)
                n_buy = alert_buys(out, cfg, now)
                print(now.strftime("%a %H:%M ET"), "| sells:", n_exit, "| new buys:", n_buy,
                      "| record:", track_record(load_positions(cfg)))
            except Exception as e:
                print(now.strftime("%H:%M"), "error:", str(e)[:120])
            time.sleep(every_min * 60)
        else:
            time.sleep(300)

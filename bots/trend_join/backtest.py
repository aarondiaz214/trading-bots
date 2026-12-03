#!/usr/bin/env python3
"""
Trend Join Long v2 - backtest (2 years by default) on Alpaca SIP data.

It replays every trading day through the SAME rule code the live bot uses (plan_setup,
rvol_ok, market gate thresholds, sizing, thirds, breakeven, trail, time stop, flatten),
then scores the result against the pass marks written in the strategy doc:

  PASS = 200+ trades, average +0.15R or better after costs, profit factor 1.3+,
         max drawdown under 10R, AND the last 30% of days (out-of-sample) still positive.

Costs: entries and market-style exits (stops, time stop, flatten) pay slippage of
max($0.01, 0.05% of price) per share; profit-target limits fill at their price; Alpaca
charges no commission. Fills inside a 5-minute bar are resolved conservatively: if a bar
touches both the stop and a target, the stop is assumed first.

Known biases (stated in the report): today's index members (survivorship), VIX gate from
daily open vs prior close, news from Alpaca's archive (what was published 16:00-09:30 ET).

Usage (GitHub workflow "Trend Join backtest"):  python bots/trend_join/backtest.py [--years 2]
Educational, not financial advice.
"""
import argparse
import datetime as dt
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import requests

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import trend_join as T  # noqa: E402

ET = T.ET
DATA = "https://data.alpaca.markets"
OUT = T.STATE / "backtest"
PASS_MARKS = dict(min_trades=200, min_avg_r=0.15, min_pf=1.3, max_dd_r=10.0, oos_frac=0.30)
EQUITY = 100_000.0


# ============================================================================ data
class AlpacaData:
    def __init__(self):
        key, sec = os.environ.get("ALPACA_API_KEY", "").strip(), os.environ.get("ALPACA_SECRET_KEY", "").strip()
        if not key or not sec:
            raise SystemExit("ALPACA_API_KEY / ALPACA_SECRET_KEY are missing")
        self.h = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": sec}
        self.calls = 0

    def _get(self, path, params):
        for i in range(6):
            time.sleep(0.32)                      # stay under 200 requests/minute
            self.calls += 1
            r = requests.get(DATA + path, headers=self.h, params=params, timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(5 * (i + 1))
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"Alpaca data {path}: {r.status_code} {r.text[:200]}")
            return r.json()
        raise RuntimeError(f"Alpaca data {path}: retries exhausted")

    def bars(self, symbols, timeframe, start, end):
        """Yahoo-style symbols in (BRK-B), Alpaca-style on the wire (BRK.B), Yahoo-style out.
        A symbol Alpaca doesn't recognise is dropped instead of stopping the whole run."""
        to_a = {s: s.replace("-", ".") for s in symbols}
        back = {v: k for k, v in to_a.items()}
        out = {}
        chunks = [list(to_a.values())[i:i + 100] for i in range(0, len(to_a), 100)]
        while chunks:
            chunk = chunks.pop(0)
            params = dict(symbols=",".join(chunk), timeframe=timeframe, start=start.isoformat(),
                          end=end.isoformat(), limit=10000, adjustment="split", feed="sip", sort="asc")
            got = {}
            try:
                while True:
                    j = self._get("/v2/stocks/bars", params)
                    for s, rows in (j.get("bars") or {}).items():
                        got.setdefault(s, []).extend(rows)
                    if not j.get("next_page_token"):
                        break
                    params["page_token"] = j["next_page_token"]
            except RuntimeError as e:
                bad = next((x for x in chunk if f"invalid symbol: {x}" in str(e)), None)
                if bad is None:
                    raise
                print("skipping symbol Alpaca rejects:", bad)
                chunk = [x for x in chunk if x != bad]
                if chunk:
                    chunks.insert(0, chunk)
                continue
            for s, rows in got.items():
                out.setdefault(back.get(s, s), []).extend(rows)
        frames = {}
        for s, rows in out.items():
            df = pd.DataFrame(rows)
            df.index = pd.to_datetime(df["t"], utc=True).dt.tz_convert(ET)
            frames[s] = df.rename(columns=dict(o="Open", h="High", l="Low", c="Close", v="Volume"))[
                ["Open", "High", "Low", "Close", "Volume"]].astype(float)
        return frames

    def news(self, symbols, start, end):
        out, params = {}, dict(symbols=",".join(x.replace("-", ".") for x in symbols), start=start.astimezone(dt.timezone.utc).isoformat(),
                               end=end.astimezone(dt.timezone.utc).isoformat(), limit=50, sort="desc")
        while True:
            j = self._get("/v1beta1/news", params)
            for n in j.get("news", []):
                for s in n.get("symbols", []):
                    out.setdefault(s.replace(".", "-"), []).append(n.get("headline", ""))
            if not j.get("next_page_token"):
                break
            params["page_token"] = j["next_page_token"]
        return out


def news_coverage_start(data, start, end):
    """First month in which Alpaca's archive returns AAPL/MSFT/NVDA headlines (its coverage start)."""
    d = dt.date(start.year, start.month, 1)
    while d <= end:
        nxt = (d + dt.timedelta(days=32)).replace(day=1)
        got = data.news(["AAPL", "MSFT", "NVDA"], dt.datetime.combine(d, dt.time(0), ET), dt.datetime.combine(nxt, dt.time(0), ET))
        if got:
            return d
        d = nxt
    return end


def vix_daily(start, end):
    import yfinance as yf
    v = yf.Ticker("^VIX").history(start=start.isoformat(), end=(end + dt.timedelta(days=1)).isoformat())
    v.index = pd.to_datetime(v.index).date
    return v[["Open", "Close"]]


# ============================================================================ helpers
def daily_indicators(d):
    c, h, l = d["Close"], d["High"], d["Low"]
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return pd.DataFrame(dict(close=c, high=h, open=d["Open"], atr=tr.rolling(14).mean(), sma50=c.rolling(50).mean(),
                             sma200=c.rolling(200).mean(), avgv=d["Volume"].rolling(20).mean(),
                             ret63=c / c.shift(63) - 1))


def slip(price):
    return max(0.01, 0.0005 * price)


def done_bars(intr, until):
    """Bars that are complete by `until` (a 5-minute bar stamped 10:00 completes at 10:05)."""
    return intr[intr.index + pd.Timedelta(minutes=5) <= until]


# ============================================================================ trade simulation
class Trade:
    def __init__(self, sym, setup, plan, qty, placed, day_bars, w):
        self.sym, self.setup, self.plan, self.placed, self.bars, self.w = sym, setup, plan, placed, day_bars, w
        self.thirds = [qty // 3, qty // 3, qty - 2 * (qty // 3)]
        self.tps = [plan["trigger"] + plan["risk"] * r for r in T.RULES["exits"]["scale_out_r"]] + [plan["target"]]
        self.stops = [plan["stop"]] * 3
        self.open = [True, True, True]
        self.entry = None
        self.filled_at = None
        self.max_r = 0.0
        self.pnl = 0.0
        self.exit_reason = []
        self.status = "pending"

    def r_dollars(self):
        return EQUITY * T.RULES["risk"]["risk_per_trade_pct"] / 100

    def step(self, ts, bar, session_so_far):
        """Process one completed 5-minute bar (starting at ts)."""
        p = self.plan
        if self.status == "pending":
            if ts >= self.placed + pd.Timedelta(minutes=T.RULES["cycle"]["entry_order_expires_minutes"]):
                self.status = "expired"
                return
            if bar["High"] >= p["trigger"]:
                px = max(p["trigger"], bar["Open"])
                if px > p["limit"]:
                    if bar["Low"] <= p["limit"]:
                        px = p["limit"]
                    else:
                        return
                self.entry = px + slip(px)
                self.filled_at = ts
                self.status = "open"
            return
        if self.status != "open":
            return
        risk = p["risk"]
        self.max_r = max(self.max_r, (bar["High"] - self.entry) / risk)
        for i in range(3):
            if not self.open[i]:
                continue
            if bar["Low"] <= self.stops[i]:
                px = min(self.stops[i], bar["Open"]) - slip(self.stops[i])
                self._close(i, px, "stop")
            elif bar["High"] >= self.tps[i]:
                self._close(i, self.tps[i], f"target {i + 1}")
        if not any(self.open):
            self.status = "closed"
            return
        close_time = ts + pd.Timedelta(minutes=5)
        E = T.RULES["exits"]
        mins = (close_time - self.filled_at).total_seconds() / 60
        if mins >= E["time_stop_minutes"] and self.max_r < E["time_stop_min_r"]:
            self.exit_all(bar["Close"] - slip(bar["Close"]), "time stop")
            return
        if self.max_r >= E["move_stop_to_breakeven_after_r"]:
            trail = 0.0
            if len(session_so_far) >= 6:
                b30 = T.bars30(session_so_far)
                trail = max(T.vwap(session_so_far), float(b30["Low"].iloc[-2]) if len(b30) >= 2 else 0.0)
                if trail >= bar["Close"]:
                    trail = 0.0
            for i in range(3):
                want = max(self.entry, trail) if i == 2 else self.entry
                self.stops[i] = max(self.stops[i], want)

    def _close(self, i, px, why):
        self.pnl += (px - self.entry) * self.thirds[i]
        self.open[i] = False
        self.exit_reason.append(why)

    def exit_all(self, px, why):
        for i in range(3):
            if self.open[i]:
                self._close(i, px, why)
        self.status = "closed"

    def r(self):
        return self.pnl / self.r_dollars()


# ============================================================================ backtest
def run(years=2.0, end=None, data=None, log=print):
    data = data or AlpacaData()
    end = end or (dt.datetime.now(ET).date() - dt.timedelta(days=1))
    start = end - dt.timedelta(days=int(365 * years))
    warm = start - dt.timedelta(days=420)
    diag = {}
    syms, sectors = T.universe_symbols()
    log(f"universe {len(syms)} symbols, {start} -> {end}")
    daily = data.bars(syms + ["SPY"], "1Day", dt.datetime.combine(warm, dt.time(0), ET),
                      dt.datetime.combine(end, dt.time(23, 59), ET))
    for s in daily:
        if isinstance(daily[s].index, pd.DatetimeIndex):
            daily[s].index = daily[s].index.date
    spy = daily["SPY"]
    spy_ind = daily_indicators(spy)
    ind = {s: daily_indicators(d) for s, d in daily.items() if len(d) > 210}
    vix = vix_daily(warm, end)
    cov = news_coverage_start(data, start, end) if hasattr(data, "news") else start
    log(f"news archive starts {cov}; before that the catalyst rule uses the gap + premarket volume proxy")
    diag["news_coverage_start"] = cov.isoformat()
    days = [d for d in spy.index if start <= d <= end]
    U, S, M = T.RULES["universe"], T.RULES["stocks_in_play"], T.RULES["market_filter"]
    trades, skips = [], {}
    diag.update(days=len(days), gap_days=0, candidates=0, watch=0, orders=0)
    signals = []

    def skip(why, **kw):
        skips[why] = skips.get(why, 0) + 1
        if kw:
            signals.append(dict(why=why, **kw))

    for k, D in enumerate(days):
        prev = spy.index[spy.index.get_loc(D) - 1]
        spy_rs = spy_ind.loc[prev, "ret63"]
        cands = []
        for s, I in ind.items():
            if s == "SPY" or D not in I.index or prev not in I.index:
                continue
            r = I.loc[prev]
            if not (np.isfinite(r["sma200"]) and U["min_price_usd"] <= r["close"] <= U["max_price_usd"]
                    and r["avgv"] >= U["min_avg_volume"] and r["atr"] / r["close"] * 100 >= U["min_atr_pct"]
                    and r["close"] > r["sma50"] > r["sma200"] and r["close"] > r["sma200"]):
                continue
            o = I.loc[D, "open"]
            if (o / r["close"] - 1) * 100 >= S["min_gap_pct"] and o > r["high"]:
                cands.append(dict(sym=s, close=float(r["close"]), high=float(r["high"]), atr=float(r["atr"]),
                                  rs63=float(r["ret63"] - spy_rs) if np.isfinite(spy_rs) else 0.0,
                                  sector=sectors.get(s, "Unknown")))
        if not cands:
            continue
        diag["gap_days"] += 1
        diag["candidates"] += len(cands)
        cands = sorted(cands, key=lambda x: -x["rs63"])[:20]
        names = [c["sym"] for c in cands]
        intr = data.bars(names + ["SPY"], "5Min", dt.datetime.combine(D - dt.timedelta(days=24), dt.time(4), ET),
                         dt.datetime.combine(D, dt.time(16, 0), ET))
        news = data.news(names, dt.datetime.combine(prev, dt.time(16), ET), dt.datetime.combine(D, dt.time(9, 30), ET))
        watch, per_sector = [], {}
        for c in cands:
            d = intr.get(c["sym"])
            if d is None:
                skip("no intraday data", date=str(D), sym=c["sym"])
                continue
            pre = d[(d.index.date == D) & (d.index.time < dt.time(9, 30))]
            if pre.empty:
                skip("no premarket bars", date=str(D), sym=c["sym"], intraday_rows=len(d),
                     first=str(d.index[0]) if len(d) else "")
                continue
            last = float(pre["Close"].iloc[-1])
            if not ((last / c["close"] - 1) * 100 >= S["min_gap_pct"] and last > c["high"]
                    and pre["Volume"].sum() >= S["min_premarket_volume"]):
                skip("premarket gap/volume", date=str(D), sym=c["sym"], pre_last=round(last, 2), prev_close=round(c["close"], 2),
                     prev_high=round(c["high"], 2), pre_vol=int(pre["Volume"].sum()))
                continue
            c["news"] = (news.get(c["sym"]) or [""])[0]
            c["news_proxy"] = D < cov
            if c["news_proxy"]:
                c["news"] = "(no news archive yet: gap + premarket volume used as the catalyst)"
            if S["require_catalyst"] and not c["news"]:
                skip("no news catalyst", date=str(D), sym=c["sym"], news_syms=len(news))
                continue
            if per_sector.get(c["sector"], 0) >= T.RULES["leadership"]["max_per_sector"]:
                skip("sector cap")
                continue
            per_sector[c["sector"]] = per_sector.get(c["sector"], 0) + 1
            c.update(pre_high=float(pre["High"].max()), gap=(last / c["close"] - 1) * 100)
            watch.append(c)
            if len(watch) >= T.RULES["leadership"]["keep_top"]:
                break
        if not watch:
            continue
        diag["watch"] += len(watch)
        # market gate pieces known before the open
        sma50 = float(spy["Close"].loc[:prev].iloc[-M["spy_above_sma_days"]:].mean())
        vprev = vix["Close"].loc[:prev]
        vopen = vix["Open"].get(D, np.nan)
        vix_ok = len(vprev) and np.isfinite(vopen) and vopen < M["vix_max"] and \
            (vopen / float(vprev.iloc[-1]) - 1) * 100 <= M["vix_max_daily_change_pct"]
        spy_i = intr.get("SPY")
        C = T.RULES["cycle"]
        slots, t = [], dt.datetime.combine(D, dt.time(*T.hm(C["first_cycle_et"])), ET)
        while t.time() <= dt.time(*T.hm(C["last_entry_cycle_et"])):
            slots.append(t)
            t += dt.timedelta(minutes=C["interval_minutes"])
        flat_at = dt.datetime.combine(D, dt.time(15, 45), ET)
        day_trades, realized, morning_peak = [], 0.0, 0.0
        sessions = {s: T.session_bars(intr[s], D) for s in names if s in intr}
        timeline = sorted({ts for b in sessions.values() for ts in b.index})
        slot_i = 0
        for ts in timeline:
            close_t = ts + pd.Timedelta(minutes=5)
            # cycles due at this bar close
            while slot_i < len(slots) and slots[slot_i] <= close_t:
                cyc = slots[slot_i]
                slot_i += 1
                spy_b = done_bars(T.session_bars(spy_i, D), cyc) if spy_i is not None else pd.DataFrame()
                if spy_b.empty:
                    skip("no SPY bars")
                    continue
                px = float(spy_b["Close"].iloc[-1])
                if not (px > sma50 and px > T.vwap(spy_b) and vix_ok):
                    skip("market gate closed", date=str(D), cycle=cyc.strftime("%H:%M"), spy=round(px, 2),
                         sma50=round(sma50, 2), vwap=round(T.vwap(spy_b), 2), vix_ok=bool(vix_ok))
                    continue
                if realized <= T.RULES["risk"]["daily_loss_limit_r"] or \
                        (morning_peak > 0 and realized < morning_peak * (1 - T.RULES["risk"]["giveback_brake_pct_of_morning_profit"] / 100)):
                    skip("risk brake")
                    continue
                slot = (cyc.hour, cyc.minute)
                A, B = T.RULES["setups"]["A_opening_range_breakout"], T.RULES["setups"]["B_vwap_pullback"]
                if slot != T.hm(A["cycle_et"]) and slot < T.hm(B["first_cycle_et"]):
                    continue
                active = [x for x in day_trades if x.status in ("pending", "open")]
                for w in watch:
                    if len(active) >= T.RULES["risk"]["max_open_trades"]:
                        break
                    s = w["sym"]
                    if s not in intr or any(x.sym == s and x.status in ("pending", "open") for x in day_trades):
                        continue
                    hist = done_bars(intr[s], cyc)
                    ok, rv = T.rvol_ok(s, hist, hist, D)
                    if not ok:
                        skip("relative volume < 2x", date=str(D), sym=s, cycle=cyc.strftime("%H:%M"), rv=round(rv, 2))
                        continue
                    dd = daily[s].loc[:D]
                    plan, why = T.plan_setup(slot, w, hist, dd, D)
                    if not plan:
                        skip(why.split(" (")[0] if why else "no setup", date=str(D), sym=s, cycle=cyc.strftime("%H:%M"),
                             rv=round(rv, 2), detail=why)
                        continue
                    qty = int(EQUITY * T.RULES["risk"]["risk_per_trade_pct"] / 100 // plan["risk"])
                    qty = min(qty, int(EQUITY * T.RULES["risk"]["max_position_pct"] / 100 // plan["limit"]))
                    if qty < 3:
                        skip("size too small")
                        continue
                    tr = Trade(s, plan["setup"], plan, qty, pd.Timestamp(cyc), sessions[s], w)
                    day_trades.append(tr)
                    active.append(tr)
                    diag["orders"] += 1
            # advance every live trade with this bar
            for tr in day_trades:
                b = tr.bars
                if ts in b.index and ts >= tr.placed and tr.status in ("pending", "open"):
                    tr.step(ts, b.loc[ts], b.loc[:ts])
                    if tr.status == "closed" and not getattr(tr, "_booked", False):
                        tr._booked = True
                        realized += tr.r()
                        if close_t.time() < dt.time(12, 0):
                            morning_peak = max(morning_peak, realized)
            if close_t >= flat_at:
                for tr in day_trades:
                    if tr.status == "open":
                        last = float(tr.bars.loc[:ts]["Close"].iloc[-1])
                        tr.exit_all(last - slip(last), "flatten")
                        tr._booked = True
                        realized += tr.r()
                    elif tr.status == "pending":
                        tr.status = "expired"
                break
        for tr in day_trades:
            if tr.status == "open":            # data ended early: close at last price
                last = float(tr.bars["Close"].iloc[-1])
                tr.exit_all(last - slip(last), "end of data")
            if tr.entry is not None:
                trades.append(dict(date=D.isoformat(), sym=tr.sym, setup=tr.setup, news_proxy=bool(tr.w.get("news_proxy")), entry=round(tr.entry, 2),
                                   stop=tr.plan["stop"], target=tr.plan["target"], r=round(tr.r(), 3),
                                   max_r=round(tr.max_r, 2), exits="/".join(tr.exit_reason), day_index=k))
        for w in watch:
            signals.append(dict(why="WATCH", date=str(D), sym=w["sym"], gap=round(w["gap"], 1), news=w["news"][:60]))
        if k % 20 == 0:
            log(f"{D}: {len(trades)} trades so far, {data.calls if hasattr(data, 'calls') else 0} API calls")
    run.signals = signals
    run.diag = diag
    return trades, skips, diag, days


def score(trades, days):
    df = pd.DataFrame(trades)
    n = len(df)
    res = dict(trades=n)
    if n == 0:
        res.update(avg_r=0.0, win_rate=0.0, pf=0.0, total_r=0.0, max_dd_r=0.0, oos_trades=0, oos_avg_r=0.0)
    else:
        r = df["r"]
        gains, losses = r[r > 0].sum(), -r[r < 0].sum()
        eq = r.cumsum()
        cut = int(len(days) * (1 - PASS_MARKS["oos_frac"]))
        oos = df[df["day_index"] >= cut]
        res.update(avg_r=float(r.mean()), win_rate=float((r > 0).mean()), pf=float(gains / losses) if losses > 0 else math.inf,
                   total_r=float(r.sum()), max_dd_r=float((eq.cummax() - eq).max()), oos_trades=len(oos),
                   oos_avg_r=float(oos["r"].mean()) if len(oos) else 0.0,
                   by_setup={k: dict(trades=int(len(g)), avg_r=round(float(g["r"].mean()), 3)) for k, g in df.groupby("setup")})
    checks = {
        f"{PASS_MARKS['min_trades']}+ trades": res["trades"] >= PASS_MARKS["min_trades"],
        f"average >= +{PASS_MARKS['min_avg_r']}R": res["avg_r"] >= PASS_MARKS["min_avg_r"],
        f"profit factor >= {PASS_MARKS['min_pf']}": res["pf"] >= PASS_MARKS["min_pf"],
        f"max drawdown < {PASS_MARKS['max_dd_r']:.0f}R": res["max_dd_r"] < PASS_MARKS["max_dd_r"] and res["trades"] > 0,
        "out-of-sample average > 0R": res["oos_avg_r"] > 0,
    }
    res["checks"] = checks
    res["verdict"] = "PASS" if all(checks.values()) else "FAIL"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=float, default=2.0)
    a, _ = ap.parse_known_args()
    t0 = time.time()
    trades, skips, diag, days = run(years=a.years)
    res = score(trades, days)
    verified = [t for t in trades if not t.get("news_proxy")]
    res_v = score(verified, days) if verified else dict(trades=0, avg_r=0.0)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(trades).to_csv(OUT / "trades.csv", index=False)
    pd.DataFrame(getattr(run, "signals", [])).to_csv(OUT / "signals.csv", index=False)
    top_skips = dict(sorted(skips.items(), key=lambda kv: -kv[1])[:8])
    report = dict(run_at=dt.datetime.now(ET).isoformat(timespec="seconds"), period=[days[0].isoformat(), days[-1].isoformat()],
                  rules=T.RULES["strategy_name"], pass_marks=PASS_MARKS, result={k: v for k, v in res.items() if k != "checks"},
                  checks=res["checks"], verdict=res["verdict"], diagnostics=diag, top_skip_reasons=top_skips,
                  minutes=round((time.time() - t0) / 60, 1), news_verified=dict(trades=res_v["trades"], avg_r=res_v["avg_r"]),
                  biases=["today's index members (survivorship bias)", "VIX gate uses the daily open vs prior close",
                          "fills resolved on 5-minute bars, stop assumed first when a bar hits both"])
    (OUT / "report.json").write_text(json.dumps(report, indent=1, default=str))
    lines = [f"🧪 <b>Trend Join v2 backtest: {res['verdict']}</b> ({report['period'][0]} to {report['period'][1]})",
             f"Trades {res['trades']} | avg {res['avg_r']:+.2f}R after costs | win {res['win_rate']:.0%} | "
             f"PF {res['pf']:.2f} | total {res['total_r']:+.1f}R | max DD {res['max_dd_r']:.1f}R",
             f"Out-of-sample (last 30%): {res['oos_trades']} trades, avg {res['oos_avg_r']:+.2f}R"]
    for k, ok in res["checks"].items():
        lines.append(f"{'✅' if ok else '❌'} {k}")
    lines.append(f"News archive from {diag.get('news_coverage_start')}: {res_v['trades']} trades with a verified news catalyst "
                 f"(avg {res_v['avg_r']:+.2f}R); earlier trades use the gap + volume stand-in.")
    lines.append("Most common reasons a setup was skipped: " + ", ".join(f"{k} {v}" for k, v in list(top_skips.items())[:5]))
    lines.append("Paper trading continues either way; real money only after a PASS plus 8 weeks of paper results. "
                 "Not financial advice.")
    print("\n".join(lines))
    T.tg("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

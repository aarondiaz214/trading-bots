#!/usr/bin/env python3
"""
Trend Join v2 - variant backtest. Downloads two years of data ONCE, then replays every day
through five rule sets so they are compared on identical data:

  V0 current rules
  V1 = V0 but half size (instead of no trade) when SPY is below/above its VWAP against the trade
  V2 = V1 + relative volume 1.5x (instead of 2x)
  V3 = V2 + no 50/200-day trend filter on the stock itself
  V4 = V3 + SHORT side: gap-downs of 3%+ below yesterday's low, mirrored setups

Shorts reuse the long rule code on a mirrored price series (p' = 2 x yesterday's close - p),
so the opening-range breakdown, VWAP pullback rejection, stops, thirds, trail and time stop are
exact mirrors of the long rules. Short regime: SPY below its 50-day (full size if also below
VWAP, half size otherwise).

Every variant is scored with the same pass marks as backtest.py, including the out-of-sample
check on the last 30% of days. Educational, not financial advice.
"""
import datetime as dt
import json
import math
import sys
import time

import numpy as np
import pandas as pd

import backtest as BT
from backtest import T, ET, Trade, slip, done_bars, daily_indicators, score, EQUITY

VARIANTS = {
    "V0 current rules": dict(vwap="block", rvol=2.0, trend=True, shorts=False),
    "V1 half size vs VWAP": dict(vwap="half", rvol=2.0, trend=True, shorts=False),
    "V2 +RVOL 1.5x": dict(vwap="half", rvol=1.5, trend=True, shorts=False),
    "V3 +no stock trend filter": dict(vwap="half", rvol=1.5, trend=False, shorts=False),
    "V4 +short side": dict(vwap="half", rvol=1.5, trend=False, shorts=True),
}
MAX_PER_SIDE = 25


def mirror(df, k):
    """Reflect prices around k/2 so a falling stock looks like a rising one (volume unchanged)."""
    m = df.copy()
    m["Open"], m["Close"] = k - df["Open"], k - df["Close"]
    m["High"], m["Low"] = k - df["Low"], k - df["High"]
    return m


def cum_curve(intr, day, days=14):
    """Average cumulative session volume by time of day over the prior `days` sessions."""
    past = sorted({x for x in intr.index.date if x < day})[-days:]
    curves = []
    for dd in past:
        b = T.session_bars(intr, dd)
        if len(b):
            curves.append(pd.Series(b["Volume"].cumsum().values, index=[t.time() for t in b.index]))
    if not curves:
        return {}
    return pd.concat(curves, axis=1).mean(axis=1, skipna=True).to_dict()


def rvol(today_sess, curve):
    if today_sess.empty or not curve:
        return 0.0
    t_end = today_sess.index[-1].time()
    avg = curve.get(t_end)
    if not avg:
        keys = [k for k in curve if k <= t_end]
        avg = curve[max(keys)] if keys else 0
    return float(today_sess["Volume"].sum() / avg) if avg else 0.0


# ============================================================================ phase 1: data
def collect(years=2.0, log=print):
    data = BT.AlpacaData()
    end = dt.datetime.now(ET).date() - dt.timedelta(days=1)
    start = end - dt.timedelta(days=int(365 * years))
    warm = start - dt.timedelta(days=420)
    syms, sectors = T.universe_symbols()
    log(f"universe {len(syms)}, {start} -> {end}")
    daily = data.bars(syms + ["SPY"], "1Day", dt.datetime.combine(warm, dt.time(0), ET), dt.datetime.combine(end, dt.time(23, 59), ET))
    for s in daily:
        if isinstance(daily[s].index, pd.DatetimeIndex):
            daily[s].index = daily[s].index.date
    spy = daily["SPY"]
    spy_ind = daily_indicators(spy)
    ind = {s: daily_indicators(d) for s, d in daily.items() if len(d) > 210 and s != "SPY"}
    vix = BT.vix_daily(warm, end)
    cov = BT.news_coverage_start(data, start, end)
    log(f"news archive starts {cov}")
    U, S = T.RULES["universe"], T.RULES["stocks_in_play"]
    days = [d for d in spy.index if start <= d <= end]
    store = []
    for k, D in enumerate(days):
        prev = spy.index[spy.index.get_loc(D) - 1]
        spy_rs = spy_ind.loc[prev, "ret63"]
        ups, downs = [], []
        for s, I in ind.items():
            if D not in I.index or prev not in I.index:
                continue
            r = I.loc[prev]
            if not (np.isfinite(r["sma200"]) and U["min_price_usd"] <= r["close"] <= U["max_price_usd"]
                    and r["avgv"] >= U["min_avg_volume"] and r["atr"] / r["close"] * 100 >= U["min_atr_pct"]):
                continue
            o = I.loc[D, "open"]
            low_prev = float(daily[s].loc[prev, "Low"])
            gap = (o / r["close"] - 1) * 100
            c = dict(sym=s, close=float(r["close"]), high=float(r["high"]), low=low_prev, atr=float(r["atr"]),
                     rs63=float(r["ret63"] - spy_rs) if np.isfinite(spy_rs) else 0.0, sector=sectors.get(s, "Unknown"),
                     up_trend=bool(r["close"] > r["sma50"] > r["sma200"]), down_trend=bool(r["close"] < r["sma50"] < r["sma200"]))
            if gap >= S["min_gap_pct"] and o > r["high"]:
                ups.append(dict(c, side="long"))
            elif gap <= -S["min_gap_pct"] and o < low_prev:
                downs.append(dict(c, side="short"))
        ups = sorted(ups, key=lambda x: -x["rs63"])[:MAX_PER_SIDE]
        downs = sorted(downs, key=lambda x: x["rs63"])[:MAX_PER_SIDE]
        cands = ups + downs
        if not cands:
            continue
        names = sorted({c["sym"] for c in cands})
        intr = data.bars(names + ["SPY"], "5Min", dt.datetime.combine(D - dt.timedelta(days=24), dt.time(4), ET),
                         dt.datetime.combine(D, dt.time(16, 0), ET))
        news = data.news(names, dt.datetime.combine(prev, dt.time(16), ET), dt.datetime.combine(D, dt.time(9, 30), ET))
        keep = []
        for c in cands:
            d = intr.get(c["sym"])
            if d is None:
                continue
            pre = d[(d.index.date == D) & (d.index.time < dt.time(9, 30))]
            sess = T.session_bars(d, D)
            if pre.empty or sess.empty:
                continue
            last = float(pre["Close"].iloc[-1])
            if c["side"] == "long":
                ok = (last / c["close"] - 1) * 100 >= S["min_gap_pct"] and last > c["high"]
                c["pre_extreme"] = float(pre["High"].max())
            else:
                ok = (last / c["close"] - 1) * 100 <= -S["min_gap_pct"] and last < c["low"]
                c["pre_extreme"] = float(pre["Low"].min())
            if not ok or pre["Volume"].sum() < S["min_premarket_volume"]:
                continue
            c["news"] = "(gap + premarket volume stand-in: before news archive)" if D < cov else (news.get(c["sym"]) or [""])[0]
            if not c["news"]:
                continue
            c["gap"] = (last / c["close"] - 1) * 100
            c["sess"] = sess
            c["curve"] = cum_curve(d, D)
            c["daily"] = daily[c["sym"]].loc[:D]
            keep.append(c)
        if keep:
            sma50 = float(spy["Close"].loc[:prev].iloc[-T.RULES["market_filter"]["spy_above_sma_days"]:].mean())
            vprev, vopen = vix["Close"].loc[:prev], vix["Open"].get(D, np.nan)
            M = T.RULES["market_filter"]
            vix_ok = bool(len(vprev) and np.isfinite(vopen) and vopen < M["vix_max"]
                          and (vopen / float(vprev.iloc[-1]) - 1) * 100 <= M["vix_max_daily_change_pct"])
            spy_s = T.session_bars(intr["SPY"], D) if "SPY" in intr else pd.DataFrame()
            store.append(dict(day=D, k=k, cands=keep, sma50=sma50, vix_ok=vix_ok, spy=spy_s))
        if k % 25 == 0:
            log(f"{D}: {len(store)} days with stocks in play, {data.calls} API calls")
    return store, days, cov


# ============================================================================ phase 2: simulate one variant
def simulate(store, days, V):
    A, B = T.RULES["setups"]["A_opening_range_breakout"], T.RULES["setups"]["B_vwap_pullback"]
    C, X, L = T.RULES["cycle"], T.RULES["risk"], T.RULES["leadership"]
    trades, skips = [], {}

    def skip(w):
        skips[w] = skips.get(w, 0) + 1

    for rec in store:
        D, spy_s = rec["day"], rec["spy"]
        if spy_s.empty:
            continue
        watch = {"long": [], "short": []}
        per = {"long": {}, "short": {}}
        for c in rec["cands"]:
            side = c["side"]
            if side == "short" and not V["shorts"]:
                continue
            if V["trend"] and not (c["up_trend"] if side == "long" else c["down_trend"]):
                continue
            if per[side].get(c["sector"], 0) >= L["max_per_sector"] or len(watch[side]) >= L["keep_top"]:
                continue
            per[side][c["sector"]] = per[side].get(c["sector"], 0) + 1
            k = 2 * c["close"]
            if side == "long":
                w = dict(c, pre_high=c["pre_extreme"], bars=c["sess"], dly=c["daily"])
            else:
                dly = c["daily"].copy()
                dly["High"], dly["Low"] = k - c["daily"]["Low"], k - c["daily"]["High"]
                w = dict(c, pre_high=k - c["pre_extreme"], bars=mirror(c["sess"], k), dly=dly, k=k)
            watch[side].append(w)
        allw = watch["long"] + watch["short"]
        if not allw:
            continue
        slots, t = [], dt.datetime.combine(D, dt.time(*T.hm(C["first_cycle_et"])), ET)
        while t.time() <= dt.time(*T.hm(C["last_entry_cycle_et"])):
            slots.append(t)
            t += dt.timedelta(minutes=C["interval_minutes"])
        flat_at = dt.datetime.combine(D, dt.time(15, 45), ET)
        day_trades, realized, peak = [], 0.0, 0.0
        timeline = sorted({ts for w in allw for ts in w["bars"].index})
        si = 0
        for ts in timeline:
            close_t = ts + pd.Timedelta(minutes=5)
            while si < len(slots) and slots[si] <= close_t:
                cyc = slots[si]
                si += 1
                slot = (cyc.hour, cyc.minute)
                if slot != T.hm(A["cycle_et"]) and slot < T.hm(B["first_cycle_et"]):
                    continue
                sb = done_bars(spy_s, cyc)
                if sb.empty:
                    continue
                px, vw = float(sb["Close"].iloc[-1]), T.vwap(sb)
                size = {"long": 0.0, "short": 0.0}
                if px > rec["sma50"] and rec["vix_ok"]:
                    size["long"] = 1.0 if px > vw else (0.5 if V["vwap"] == "half" else 0.0)
                if V["shorts"] and px < rec["sma50"]:
                    size["short"] = 1.0 if px < vw else 0.5
                if realized <= X["daily_loss_limit_r"] or (peak > 0 and realized < peak * (1 - X["giveback_brake_pct_of_morning_profit"] / 100)):
                    skip("risk brake")
                    continue
                active = [x for x in day_trades if x.status in ("pending", "open")]
                for w in allw:
                    if len(active) >= X["max_open_trades"]:
                        break
                    if size[w["side"]] == 0:
                        skip(f"market regime against {w['side']}s")
                        continue
                    if any(x.sym == w["sym"] and x.status in ("pending", "open") for x in day_trades):
                        continue
                    hist = done_bars(w["bars"], cyc)
                    rv = rvol(hist, w["curve"])
                    if rv < V["rvol"]:
                        skip("relative volume")
                        continue
                    plan, why = T.plan_setup(slot, w, hist, w["dly"], D)
                    if not plan:
                        skip((why or "no setup").split(" (")[0].split(" 1")[0][:40])
                        continue
                    R = EQUITY * X["risk_per_trade_pct"] / 100 * size[w["side"]]
                    lim = plan["limit"] if w["side"] == "long" else (w["k"] - plan["limit"])
                    qty = min(int(R // plan["risk"]), int(EQUITY * X["max_position_pct"] / 100 // max(lim, 0.01)))
                    if qty < 3:
                        skip("size too small")
                        continue
                    tr = Trade(w["sym"], plan["setup"], plan, qty, pd.Timestamp(cyc), w["bars"], w)
                    tr.side = w["side"]
                    day_trades.append(tr)
                    active.append(tr)
            for tr in day_trades:
                if ts in tr.bars.index and ts >= tr.placed and tr.status in ("pending", "open"):
                    tr.step(ts, tr.bars.loc[ts], tr.bars.loc[:ts])
                    if tr.status == "closed" and not getattr(tr, "_booked", False):
                        tr._booked = True
                        realized += tr.r()
                        if close_t.time() < dt.time(12, 0):
                            peak = max(peak, realized)
            if close_t >= flat_at:
                for tr in day_trades:
                    if tr.status == "open":
                        last = float(tr.bars.loc[:ts]["Close"].iloc[-1])
                        tr.exit_all(last - slip(last), "flatten")
                    elif tr.status == "pending":
                        tr.status = "expired"
                break
        for tr in day_trades:
            if tr.status == "open":
                last = float(tr.bars["Close"].iloc[-1])
                tr.exit_all(last - slip(last), "end of data")
            if tr.entry is not None:
                trades.append(dict(date=D.isoformat(), sym=tr.sym, side=tr.side, setup=tr.setup, r=round(tr.r(), 3),
                                   max_r=round(tr.max_r, 2), exits="/".join(tr.exit_reason), day_index=rec["k"],
                                   news_proxy=tr.w["news"].startswith("(gap")))
    return trades, skips


def main():
    t0 = time.time()
    years = float(next((a.split("=")[1] for a in sys.argv if a.startswith("--years=")), "2"))
    store, days, cov = collect(years)
    rows, all_trades, lines = [], [], []
    for name, V in VARIANTS.items():
        trades, skips = simulate(store, days, V)
        res = score(trades, days)
        sides = {s: dict(trades=int(len(g)), avg_r=round(float(g["r"].mean()), 3))
                 for s, g in pd.DataFrame(trades).groupby("side")} if trades else {}
        rows.append(dict(variant=name, verdict=res["verdict"], trades=res["trades"], avg_r=round(res["avg_r"], 3),
                         win=round(res.get("win_rate", 0), 3), pf=round(res["pf"], 2) if math.isfinite(res["pf"]) else 99,
                         total_r=round(res.get("total_r", 0), 1), max_dd_r=round(res.get("max_dd_r", 0), 1),
                         oos_trades=res["oos_trades"], oos_avg_r=round(res["oos_avg_r"], 3), sides=sides,
                         checks=res["checks"], top_skips=dict(sorted(skips.items(), key=lambda kv: -kv[1])[:6])))
        for t in trades:
            all_trades.append(dict(t, variant=name))
        print(name, rows[-1]["verdict"], rows[-1]["trades"], rows[-1]["avg_r"], flush=True)
    out = BT.OUT
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_trades).to_csv(out / "variant_trades.csv", index=False)
    (out / "variants.json").write_text(json.dumps(dict(run_at=dt.datetime.now(ET).isoformat(timespec="seconds"),
                                                       period=[days[0].isoformat(), days[-1].isoformat()],
                                                       news_archive_start=cov.isoformat(), pass_marks=BT.PASS_MARKS,
                                                       minutes=round((time.time() - t0) / 60, 1), variants=rows),
                                                  indent=1, default=str))
    lines = [f"🧪 <b>Trend Join v2 - loosened versions, backtested</b> ({days[0]} to {days[-1]}, same data for all)"]
    for r in rows:
        lines.append(f"{'✅' if r['verdict'] == 'PASS' else '❌'} <b>{r['variant']}</b>: {r['trades']} trades, avg {r['avg_r']:+.2f}R, "
                     f"PF {r['pf']:.2f}, DD {r['max_dd_r']:.1f}R, out-of-sample {r['oos_trades']} trades {r['oos_avg_r']:+.2f}R")
    lines.append("PASS needs 200+ trades, +0.15R avg after costs, PF 1.3+, DD under 10R and a positive out-of-sample. "
                 "Live rules are unchanged until you choose. Not financial advice.")
    print("\n".join(lines))
    T.tg("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())

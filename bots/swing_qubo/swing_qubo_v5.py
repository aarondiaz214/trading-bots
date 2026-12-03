"""
SWING-REVERSAL x QUBO  v5  (relative strength + cheap volatility)
================================================================
Runs on top of swing_qubo_engine.py (v2), swing_qubo_v3.py and swing_qubo_v4.py.
Keeps every v4 rule (market check, debit spreads, 15-session exits) and adds:

 RELATIVE STRENGTH  IBD-style score = 40% 3-month + 20% 6-month + 20% 9-month
                    + 20% 12-month return, ranked against every stock scanned.
                    Calls need a rank of 80+ (top 20%, CANSLIM "L" = leader);
                    puts need 20 or lower (bottom 20%, laggards).
 CHEAP VOLATILITY   Natenberg: buy only when the long leg's implied volatility
                    is at or below the bot's forecast of realized volatility
                    (blend of 10/20/60/120-day realized vol). Checked on live
                    quotes only; Yahoo has no IV history, so this check is NOT
                    in the backtest.
 BACKTEST           v4 backtest + the relative-strength filter, reported for
                    the whole period and for each half separately.

Alert/scan tool only. It never places orders. Educational, not advice.
"""
import datetime as dt
import json
import math
import os
import time

import numpy as np
import pandas as pd

import swing_qubo_engine as E
import swing_qubo_v3 as V3
import swing_qubo_v4 as V4
from swing_qubo_v3 import NY

CFG = dict(V4.CFG)
CFG.update(
    rs_min_call=80, rs_max_put=20,      # percentile ranks (0-100)
    vol_margin=0.0,                     # IV may exceed the forecast by this fraction (0 = must be at or below)
)


# ---------------------------------------------------------------- relative strength
def rs_panel(hists):
    """Percentile rank (0-100) of the IBD-style weighted return, per day, across all stocks."""
    close = pd.DataFrame({t: d["Close"] for t, d in hists.items()}).sort_index()
    score = (0.4 * close.pct_change(63, fill_method=None) + 0.2 * close.pct_change(126, fill_method=None)
             + 0.2 * close.pct_change(189, fill_method=None) + 0.2 * close.pct_change(252, fill_method=None))
    return score.rank(axis=1, pct=True) * 100


def rs_ok(side, rank, cfg):
    if rank != rank:
        return False
    return rank >= cfg["rs_min_call"] if side == "call" else rank <= cfg["rs_max_put"]


# ---------------------------------------------------------------- volatility forecast
def forecast_vol(d):
    """Natenberg-style blend of realized vol windows (annualized)."""
    r = d["ret"].dropna()
    hv = {n: r.iloc[-n:].std() * math.sqrt(252) for n in (10, 20, 60, 120)}
    return float(0.2 * hv[10] + 0.3 * hv[20] + 0.3 * hv[60] + 0.2 * hv[120])


# ---------------------------------------------------------------- backtest
def _summary(rs, cfg):
    n = len(rs)
    avg = float(np.mean(rs)) if n else 0.0
    net = avg - cfg["edge_cost_R"]
    return dict(n=n, win=float(np.mean([r > 0 for r in rs])) if n else 0.0, avg_R=round(avg, 3),
                net_R=round(net, 3), proven=bool(n >= cfg["edge_min_n"] and net > 0))


def backtest_edge(hists, reg, rsp, cfg, through):
    """v4 rules + relative strength. Whole period plus first/second half."""
    path = os.path.join(V3.data_dir(cfg), "edge5_%s_h%d_rs%d_%d.json" %
                        (through, cfg["hold_days"], cfg["rs_min_call"], cfg["rs_max_put"]))
    if os.path.exists(path):
        return json.load(open(path))
    H = cfg["hold_days"]
    R = {"call": [], "put": []}
    halves = {"call": ([], []), "put": ([], [])}
    per = {}
    for tk, d in hists.items():
        ra = reg.reindex(d.index, method="ffill")
        rk = rsp[tk].reindex(d.index)
        n = len(d)
        start = max(260, n - cfg["edge_lookback"])
        mid = start + (n - H - 1 - start) // 2
        for i in range(start, n - H - 1):
            s = V3.setup_at(d, i, cfg)
            if s is None:
                continue
            side, p, _ = s
            if not bool(ra["calls_ok" if side == "call" else "puts_ok"].iloc[i]):
                continue
            if not rs_ok(side, float(rk.iloc[i]), cfg):
                continue
            r = float(V3.walk_outcome(d, i, side, p, H))
            R[side].append(r)
            halves[side][0 if i < mid else 1].append(r)
            per.setdefault("%s|%s" % (tk, side), []).append(r)
    out = {"through": str(through), "sides": {}, "halves": {}, "stocks": {}}
    for side in ("call", "put"):
        out["sides"][side] = _summary(R[side], cfg)
        out["halves"][side] = [_summary(h, cfg) for h in halves[side]]
    for k, rs in per.items():
        out["stocks"][k] = dict(n=len(rs), net_R=round(float(np.mean(rs)) - cfg["edge_cost_R"], 3))
    json.dump(out, open(path, "w"))
    return out


# ---------------------------------------------------------------- scan
def scan(data, cfg, manual=(), now=None, verbose=True):
    now = now or dt.datetime.now(NY)
    sess, through, today = V3.session(now), V3.last_completed_session(now), now.date()
    live = sess == "open"
    time_stop = V3.add_sessions(V3.entry_day(now), cfg["hold_days"])
    excl = set(cfg.get("exclude", []))
    names = list(dict.fromkeys([t.upper() for t in list(manual) + data.universe(cfg)]))
    names = [t for t in names if t not in excl and "." not in t and "^" not in t and "=" not in t]
    mk = data.histories(["SPY", "^VIX"], through)
    reg = V4.regime_table(mk["SPY"], mk["^VIX"], cfg)
    mkt = V4.market_today(reg)
    raw = data.histories(names, through)
    hists = {t: E.indicators(h) for t, h in raw.items() if h is not None and len(h) >= 260}
    rsp = rs_panel(hists)
    edge = backtest_edge(hists, reg, rsp, cfg, through)
    if verbose:
        print("Session: %s | completed bars through %s | %d names with history" % (sess.upper(), through, len(hists)))
        print("Market check:", V4.market_text(mkt))
        for s in ("call", "put"):
            e, h = edge["sides"][s], edge["halves"][s]
            print("  backtest %-4s: %4d setups, win %.0f%%, after costs %+.2fR -> %s | 1st half %+.2fR (n=%d), 2nd half %+.2fR (n=%d)" %
                  (s, e["n"], 100 * e["win"], e["net_R"], "PROVEN" if e["proven"] else "NOT PROVEN",
                   h[0]["net_R"], h[0]["n"], h[1]["net_R"], h[1]["n"]))
    rows, cands = [], []
    for tk in names:
        if tk not in hists:
            rows.append(dict(ticker=tk, verdict="NO DATA", failed="DATA", note="no 2y daily history"))
    for tk, d in hists.items():
        i = len(d) - 1
        S = float(d["Close"].iloc[i])
        rank = float(rsp[tk].iloc[-1]) if tk in rsp else float("nan")
        res = dict(ticker=tk, price=round(S, 2), rs=round(rank, 0) if rank == rank else None)

        def fail(gate, **kw):
            rows.append(dict(res, verdict="NO TRADE", failed=gate, **kw))

        if not (S >= cfg["min_price"] and d["vol50"].iloc[i] >= cfg["min_avg_vol"]):
            fail("STOCK"); continue
        st = E.stage(d, i)
        side = "call" if st == 2 else "put" if st == 4 else None
        res.update(stage=st, side=side or "-")
        if side is None:
            fail("TREND"); continue
        if not mkt["calls_ok" if side == "call" else "puts_ok"]:
            fail("MARKET", note="market check blocks %ss" % side); continue
        if not rs_ok(side, rank, cfg):
            fail("REL_STRENGTH", note="RS %s (calls need %d+, puts %d or less)" %
                 ("n/a" if rank != rank else "%.0f" % rank, cfg["rs_min_call"], cfg["rs_max_put"])); continue
        sig, swing = E.signal(d, i, side, cfg["taz_tol"], cfg["setup_lookback"])
        if not sig:
            fail("SETUP"); continue
        got, contra = E.confirmers(d, i, side)
        res.update(confirm=", ".join(got) or "-", contra=", ".join(contra) or "-")
        if not got or contra:
            fail("CONFIRM"); continue
        p = V3.make_plan(d, i, side, swing)
        res.update(stop=round(p["stop"], 2), target=round(p["target"], 2), room_R=round(p["room"], 2))
        if p["room"] < cfg["min_room_R"]:
            fail("ROOM"); continue
        se, sk = edge["sides"][side], edge["stocks"].get("%s|%s" % (tk, side), dict(n=0, net_R=0.0))
        res.update(bt_side_n=se["n"], bt_side_netR=se["net_R"], bt_stock_n=sk["n"], bt_stock_netR=sk["net_R"])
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
            if beyond:
                fail("NO_CHASE", note="price already through the stop"); continue
            if (px >= halfway) if side == "call" else (px <= halfway):
                fail("NO_CHASE", note="already more than halfway to target"); continue
        try:
            chain = data.chain(tk, today, cfg["spread_dte"][0], cfg["spread_dte"][1])
        except Exception as e:
            rows.append(dict(res, verdict="NO DATA", failed="DATA", note="chain: " + str(e)[:50])); continue
        sp = V4.pick_spread(chain, px, side, p["target"], cfg, through)
        if sp is None:
            fail("CONTRACT", note="no 30-60 day spread with a strike toward the target"); continue
        fv = forecast_vol(d)
        sig_d = 0.6 * d["ret"].iloc[-20:].std() + 0.4 * d["ret"].iloc[-60:].std()
        dist, dof = E.calibrate(d["ret"].dropna().iloc[-252:].values)
        paths = E.simulate(px, sig_d, 0.0, cfg["hold_days"], dist, dof, cfg["n_paths"], cfg["seed"])
        m = V4.evaluate_spread(paths, dict(side=side, stop=p["stop"], target=p["target"]), sp, cfg)
        cr = "C" if side == "call" else "P"
        iv_fv = sp["long_iv"] / fv if fv > 0 and sp["long_iv"] > 0 else None
        res.update(contract="%s %s %g/%g%s" % (tk, sp["expiry"], sp["long_strike"], sp["short_strike"], cr),
                   expiry=sp["expiry"], long_strike=sp["long_strike"], short_strike=sp["short_strike"],
                   debit=sp["debit"], width=sp["width"], max_profit=sp["max_profit"], rr=sp["rr"],
                   cost_1=round(sp["debit"] * 100), oi=sp["oi"], spread=round(sp["spread_pct"], 3),
                   iv=round(sp["long_iv"], 3), fcst_vol=round(fv, 3), iv_fv=round(iv_fv, 2) if iv_fv else None,
                   exp_R=round(m["exp_R"], 3), time_stop=str(time_stop))
        if not sp["liq"]:
            fail("CONTRACT", note="OI %d, leg spread %.0f%%" % (sp["oi"], 100 * sp["spread_pct"])); continue
        if live and not sp["fresh"]:
            fail("QUOTES", note="no live bid/ask on both legs"); continue
        if not sp["fits"]:
            fail("SIZE", note="1 spread = $%d > $%d risk" % (sp["debit"] * 100, cfg["risk_per_trade"])); continue
        if sp["rr"] < cfg["min_spread_rr"]:
            fail("PAYOFF", note="max profit only %.2fx the debit" % sp["rr"]); continue
        if live:
            if iv_fv is None or iv_fv > 1 + cfg["vol_margin"]:
                fail("CHEAP_VOL", note="IV %s vs forecast %.0f%%" %
                     ("n/a" if not sp["long_iv"] else "%.0f%%" % (100 * sp["long_iv"]), 100 * fv)); continue
        else:
            res.update(note="cheap-vol check runs on live quotes at the open")
        contracts = int(cfg["risk_per_trade"] // (sp["debit"] * 100))
        res.update(contracts=contracts, total_cost=round(contracts * sp["debit"] * 100))
        cands.append(dict(res, quality=0.25 * len(got) + min(p["room"], 3.0) / 3.0 + rank / 200.0, sd_R=m["sd_R"],
                          risk_dollars=contracts * sp["debit"] * 100,
                          delta_dollars=(1 if side == "call" else -1) * 50.0 * contracts * px))
    chosen = []
    if cands:
        Rm = pd.DataFrame({c["ticker"]: hists[c["ticker"]]["ret"].iloc[-60:] for c in cands}).corr().fillna(0).values
        chosen = E.qubo_basket([dict(c, exp_R=c["quality"]) for c in cands], Rm, cfg)
    for j, c in enumerate(cands):
        c = {k: v for k, v in c.items() if k not in ("sd_R", "risk_dollars", "delta_dollars")}
        c["verdict"] = "%s %s SPREAD" % ("BUY" if live else "PREVIEW", "CALL" if c["side"] == "call" else "PUT")
        c["top_pick"] = j in chosen
        rows.append(c)
    out = pd.DataFrame(rows)
    if "top_pick" not in out.columns:
        out["top_pick"] = False
    out["top_pick"] = out["top_pick"].fillna(False).astype(bool)
    rank_col = out["verdict"].map(lambda v: 0 if v.startswith(("BUY", "PREVIEW")) else 1 if v == "NO TRADE" else 2)
    out = out.assign(_o=rank_col).sort_values(["_o", "top_pick", "ticker"], ascending=[True, False, True]).drop(columns="_o")
    return out, edge, mkt


# ---------------------------------------------------------------- alerts
def buy_card(r, mkt, cfg=CFG):
    side = "CALL" if r["side"] == "call" else "PUT"
    sw, tw = ("below", "up to") if r["side"] == "call" else ("above", "down to")
    tp1 = r["debit"] + cfg["tp1_frac"] * r["max_profit"]
    tp2 = r["debit"] + cfg["tp2_frac"] * r["max_profit"]
    vol = ("IV %.0f%% vs forecast %.0f%% (%s)" % (100 * r["iv"], 100 * r["fcst_vol"],
                                                    "cheap" if r["iv_fv"] <= 1 else "above forecast")
           if r.get("iv_fv") and r.get("live_price") else "checked on live quotes at the open")
    lines = ["BUY %s SPREAD  %s  %s" % (side, r["ticker"], "* TOP PICK" if r.get("top_pick") else ""),
             "Buy  leg : %s %s $%g %s" % (r["ticker"], r["expiry"], r["long_strike"], side),
             "Sell leg : %s %s $%g %s" % (r["ticker"], r["expiry"], r["short_strike"], side),
             "Pay      : %d spread(s) at about $%.2f debit = $%d" % (r["contracts"], r["debit"], r["total_cost"]),
             "Max value: $%.2f  (max profit $%.2f = %.1fx)" % (r["width"], r["max_profit"], r["rr"]),
             "Stock now: $%.2f   RS rank %.0f" % (r.get("live_price", r["price"]), r["rs"]),
             "Stop     : close if stock trades %s $%.2f" % (sw, r["stop"]),
             "Target   : close when stock moves %s $%.2f" % (tw, r["target"]),
             "Profit 1 : sell half when spread is worth $%.2f" % tp1,
             "Profit 2 : sell the rest at $%.2f" % tp2,
             "Time stop: close by %s (15 sessions)" % r["time_stop"],
             "Volatility: %s" % vol,
             "Market   : SPY %.2f, 50d %.2f, 200d %.2f, VIX %.2f" % (mkt["spy"], mkt["sma50"], mkt["sma200"], mkt["vix"]),
             "Backtest : %s setups %+.2fR after costs (n=%d)" % (side.lower(), r["bt_side_netR"], r["bt_side_n"]),
             "Earnings : %s" % r.get("earnings", "-"),
             "Why      : %s" % r["confirm"]]
    return V3._box(lines)


def alert_buys(out, mkt, cfg, now=None):
    now = now or dt.datetime.now(NY)
    buys = out[out["verdict"].isin(["BUY CALL SPREAD", "BUY PUT SPREAD"])]
    if not len(buys):
        print("No BUY alerts (market %s)." % V3.session(now))
        return 0
    pos = V4.load_positions(cfg)
    held = set(pos.loc[pos["status"] == "OPEN", "contract"])
    new = [r for _, r in buys.iterrows() if r["contract"] not in held]
    if not new:
        print("All BUY setups are already open positions.")
        return 0
    ok = V3.send_cards("Swing-Reversal x QUBO: %d BUY" % len(new), [buy_card(r, mkt, cfg) for r in new])
    print("Telegram: %d BUY card(s) %s" % (len(new), "sent" if ok else "FAILED"))
    if ok:
        add = pd.DataFrame([dict(contract=r["contract"], ticker=r["ticker"], side=r["side"], expiry=r["expiry"],
                                 long_strike=r["long_strike"], short_strike=r["short_strike"], debit=r["debit"],
                                 width=r["width"], max_profit=r["max_profit"], entry_date=str(now.date()),
                                 contracts=r["contracts"], contracts_open=r["contracts"],
                                 stock_entry=r.get("live_price", r["price"]), stop=r["stop"], target=r["target"],
                                 time_stop=r["time_stop"], tp1_done=False, realized=0.0, status="OPEN") for r in new])
        V4.save_positions(pd.concat([pos, add], ignore_index=True), cfg)
    return len(new) if ok else 0


def run_forever(data, cfg, manual=(), every_min=30):
    print("Auto mode v5: every %d min while the market is open. Positions: %s" %
          (every_min, os.path.join(V3.data_dir(cfg), "positions_v4.csv")))
    while True:
        now = dt.datetime.now(NY)
        if V3.market_open(now):
            try:
                n_exit = V4.check_exits(data, cfg, now)
                out, _, mkt = scan(data, cfg, manual, now, verbose=False)
                n_buy = alert_buys(out, mkt, cfg, now)
                print(now.strftime("%a %H:%M ET"), "| calls", "ON" if mkt["calls_ok"] else "OFF",
                      "| puts", "ON" if mkt["puts_ok"] else "OFF", "| sells:", n_exit, "| new buys:", n_buy,
                      "| record:", V4.track_record(V4.load_positions(cfg)))
            except Exception as e:
                print(now.strftime("%H:%M"), "error:", str(e)[:120])
            time.sleep(every_min * 60)
        else:
            time.sleep(300)

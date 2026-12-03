"""
SWING-REVERSAL x QUBO  v4  (Aaron's Nov 30 2026 changes)
=======================================================
Runs on top of swing_qubo_engine.py (v2) and swing_qubo_v3.py.

 MARKET CHECK  Calls only when SPY is above its 50-day AND 200-day averages
               and the VIX is under 25 or falling (vs 5 sessions ago).
               Puts: NO S&P 200-day rule. Puts only when SPY is below its
               50-day average and the VIX is 25+ or rising.
 STRUCTURE     Debit vertical spreads, 30-60 days to expiry: buy the ATM or
               1-strike-ITM option, sell the strike nearest the stock target.
               One spread must fit inside 1R (risk_per_trade).
 EXITS         Stock stop, stock target, 15-session time stop, and take profit
               at 50% of the spread's max profit (sell half) and 75% (sell the
               rest). With 1 spread, the whole position closes at 50%.
               Also closes 2 days before expiry.
 BACKTEST      Same rules: market check on each past day, 15-session outcome,
               cost haircut. edge_mode "filter" still blocks unproven sides.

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
from swing_qubo_v3 import NY

CFG = dict(V3.CFG)
CFG.update(
    hold_days=15,                # ~15-session time stop
    spread_dte=(30, 60),
    min_spread_rr=0.8,           # max profit / debit
    tp1_frac=0.50, tp2_frac=0.75,  # take profit at 50% and 75% of the spread's max profit
    vix_max=25.0, vix_lookback=5,
)


# ---------------------------------------------------------------- market check
def regime_table(spy, vix, cfg):
    s = spy["Close"].astype(float)
    v = vix["Close"].astype(float).reindex(s.index).ffill()
    df = pd.DataFrame({"spy": s, "sma50": s.rolling(50).mean(), "sma200": s.rolling(200).mean(),
                       "vix": v, "vix_prev": v.shift(cfg["vix_lookback"])})
    df["vix_falling"] = df["vix"] < df["vix_prev"]
    df["vix_rising"] = df["vix"] > df["vix_prev"]
    df["calls_ok"] = (df["spy"] > df["sma50"]) & (df["spy"] > df["sma200"]) & \
                     ((df["vix"] < cfg["vix_max"]) | df["vix_falling"])
    df["puts_ok"] = (df["spy"] < df["sma50"]) & ((df["vix"] >= cfg["vix_max"]) | df["vix_rising"])
    return df


def market_today(reg):
    r = reg.dropna(subset=["sma200"]).iloc[-1]
    return dict(date=str(reg.dropna(subset=["sma200"]).index[-1].date()), spy=round(r["spy"], 2),
                sma50=round(r["sma50"], 2), sma200=round(r["sma200"], 2), vix=round(r["vix"], 2),
                vix_prev=round(r["vix_prev"], 2), calls_ok=bool(r["calls_ok"]), puts_ok=bool(r["puts_ok"]))


def market_text(m):
    return "SPY %.2f (50d %.2f, 200d %.2f) | VIX %.2f (5 sessions ago %.2f) | calls %s | puts %s" % (
        m["spy"], m["sma50"], m["sma200"], m["vix"], m["vix_prev"],
        "ALLOWED" if m["calls_ok"] else "BLOCKED", "ALLOWED" if m["puts_ok"] else "BLOCKED")


# ---------------------------------------------------------------- data
class YahooData4(V3.YahooData3):
    def option_quote(self, tk, expiry, strike, side):
        oc = self.yf.Ticker(tk).option_chain(expiry)
        tab = oc.calls if side == "call" else oc.puts
        row = tab[np.isclose(tab["strike"].astype(float), float(strike))]
        if not len(row):
            return None, None
        return float(row["bid"].iloc[0] or 0), float(row["ask"].iloc[0] or 0)


# ---------------------------------------------------------------- backtest
def backtest_edge(hists, reg, cfg, through):
    """Outcome backtest of the live rules incl. the market check, 15-session walk."""
    path = os.path.join(V3.data_dir(cfg), "edge4_%s_h%d.json" % (through, cfg["hold_days"]))
    if os.path.exists(path):
        return json.load(open(path))
    H, R, per = cfg["hold_days"], {"call": [], "put": []}, {}
    for tk, d in hists.items():
        ra = reg.reindex(d.index, method="ffill")
        n = len(d)
        for i in range(max(210, n - cfg["edge_lookback"]), n - H - 1):
            s = V3.setup_at(d, i, cfg)
            if s is None:
                continue
            side, p, _ = s
            if not bool(ra["calls_ok" if side == "call" else "puts_ok"].iloc[i]):
                continue
            r = float(V3.walk_outcome(d, i, side, p, H))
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


# ---------------------------------------------------------------- spreads
def _px(q, key):
    v = q[key] if q[key] > 0 else q["last"]
    return float(v)


def pick_spread(chain, px, side, target, cfg, through):
    """Debit vertical: long ATM or 1-ITM, short = strike nearest the stock target."""
    lo, hi = cfg["spread_dte"]
    call = side == "call"
    rows = [r for r in chain if r["kind"] == side and lo <= r["dte"] <= hi]
    if not rows:
        return None
    exp = min(set(r["expiry"] for r in rows))
    rows = [r for r in rows if r["expiry"] == exp]
    byk = {r["strike"]: r for r in rows}
    strikes = sorted(byk)
    atm = min(strikes, key=lambda k: abs(k - px))
    itm = [k for k in strikes if (k <= px if call else k >= px)]
    longs = {atm}
    if itm:
        longs.add(max(itm) if call else min(itm))
    best = None
    for kl in longs:
        shorts = [k for k in strikes if (k > kl if call else k < kl)]
        if not shorts:
            continue
        ks = min(shorts, key=lambda k: abs(k - target))
        L, S = byk[kl], byk[ks]
        l_ask, l_bid, s_ask, s_bid = _px(L, "ask"), _px(L, "bid"), _px(S, "ask"), _px(S, "bid")
        debit = l_ask - s_bid
        width = abs(ks - kl)
        maxp = width - debit
        if l_ask <= 0 or debit <= 0 or maxp <= 0:
            continue

        def leg_spread(a, b):
            m = 0.5 * (a + b)
            return (a - b) / m if m > 0 else 9

        sp = max(leg_spread(l_ask, l_bid), leg_spread(s_ask, s_bid))
        liq = min(L["oi"], S["oi"]) >= cfg["min_oi"] and sp <= cfg["max_spread_pct"]
        fresh = all(q["bid"] > 0 and q["ask"] > 0 and (q.get("last_trade") is None or q["last_trade"] >= through)
                    for q in (L, S))
        fits = debit * 100 <= cfg["risk_per_trade"]
        rr = maxp / debit
        score = 4 * liq + 2 * fits + 1 * fresh + min(rr, 3.0) / 3.0
        if best is None or score > best["score"]:
            best = dict(expiry=exp, dte=L["dte"], long_strike=kl, short_strike=ks, long_ask=l_ask, short_bid=s_bid,
                        long_iv=L["iv"], debit=round(debit, 2), width=width, max_profit=round(maxp, 2),
                        rr=round(rr, 2), oi=int(min(L["oi"], S["oi"])), spread_pct=sp, liq=liq, fresh=fresh,
                        fits=fits, score=score)
    return best


def evaluate_spread(paths, plan, sp, cfg):
    """Monte Carlo of the 15-session plan on the spread (info only)."""
    side, stop, target = plan["side"], plan["stop"], plan["target"]
    n, days = paths.shape
    exit_day, exit_px = np.full(n, days), paths[:, -1].copy()
    alive, hit_t, hit_s = np.ones(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    for t in range(days):
        p = paths[:, t]
        ht = alive & ((p >= target) if side == "call" else (p <= target))
        hs = alive & ((p <= stop) if side == "call" else (p >= stop))
        for mask, flag in ((ht, hit_t), (hs, hit_s)):
            exit_day[mask], exit_px[mask], flag[mask] = t + 1, p[mask], True
            alive &= ~mask
    iv = sp["long_iv"] if sp["long_iv"] > 0.01 else 0.4
    T = np.maximum(sp["dte"] - exit_day * 7 / 5, 0) / 365.0
    val = np.array([E.bs(s, sp["long_strike"], t, cfg["rate"], iv, side) -
                    E.bs(s, sp["short_strike"], t, cfg["rate"], iv, side) for s, t in zip(exit_px, T)])
    val = np.clip(val, 0, sp["width"])
    R = (val - sp["debit"]) / sp["debit"]
    return dict(exp_R=float(R.mean()), sd_R=float(R.std()), p_target=float(hit_t.mean()), p_stop=float(hit_s.mean()))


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
    reg = regime_table(mk["SPY"], mk["^VIX"], cfg)
    mkt = market_today(reg)
    raw = data.histories(names, through)
    hists = {t: E.indicators(h) for t, h in raw.items() if h is not None and len(h) >= 260}
    edge = backtest_edge(hists, reg, cfg, through)
    if verbose:
        print("Session: %s | completed bars through %s | %d names with history" % (sess.upper(), through, len(hists)))
        print("Market check:", market_text(mkt))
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
        if not mkt["calls_ok" if side == "call" else "puts_ok"]:
            fail("MARKET", note="market check blocks %ss" % side); continue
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
        sp = pick_spread(chain, px, side, p["target"], cfg, through)
        if sp is None:
            fail("CONTRACT", note="no 30-60 day spread with a strike toward the target"); continue
        hv20 = d["ret"].iloc[-20:].std() * math.sqrt(252)
        sig_d = 0.6 * d["ret"].iloc[-20:].std() + 0.4 * d["ret"].iloc[-60:].std()
        dist, dof = E.calibrate(d["ret"].dropna().iloc[-252:].values)
        paths = E.simulate(px, sig_d, 0.0, cfg["hold_days"], dist, dof, cfg["n_paths"], cfg["seed"])
        m = evaluate_spread(paths, dict(side=side, stop=p["stop"], target=p["target"]), sp, cfg)
        cr = "C" if side == "call" else "P"
        res.update(contract="%s %s %g/%g%s" % (tk, sp["expiry"], sp["long_strike"], sp["short_strike"], cr),
                   expiry=sp["expiry"], long_strike=sp["long_strike"], short_strike=sp["short_strike"],
                   debit=sp["debit"], width=sp["width"], max_profit=sp["max_profit"], rr=sp["rr"],
                   cost_1=round(sp["debit"] * 100), oi=sp["oi"], spread=round(sp["spread_pct"], 3),
                   iv_hv=round(sp["long_iv"] / hv20, 2) if hv20 > 0 and sp["long_iv"] > 0 else None,
                   exp_R=round(m["exp_R"], 3), time_stop=str(time_stop))
        if not sp["liq"]:
            fail("CONTRACT", note="OI %d, leg spread %.0f%%" % (sp["oi"], 100 * sp["spread_pct"])); continue
        if live and not sp["fresh"]:
            fail("QUOTES", note="no live bid/ask on both legs"); continue
        if not sp["fits"]:
            fail("SIZE", note="1 spread = $%d > $%d risk" % (sp["debit"] * 100, cfg["risk_per_trade"])); continue
        if sp["rr"] < cfg["min_spread_rr"]:
            fail("PAYOFF", note="max profit only %.2fx the debit" % sp["rr"]); continue
        if hv20 > 0 and sp["long_iv"] > 0 and sp["long_iv"] / hv20 > cfg["max_iv_hv"]:
            fail("IV_CHECK"); continue
        contracts = int(cfg["risk_per_trade"] // (sp["debit"] * 100))
        res.update(contracts=contracts, total_cost=round(contracts * sp["debit"] * 100))
        cands.append(dict(res, quality=0.25 * len(got) + min(p["room"], 3.0) / 3.0, sd_R=m["sd_R"],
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
    rank = out["verdict"].map(lambda v: 0 if v.startswith(("BUY", "PREVIEW")) else 1 if v == "NO TRADE" else 2)
    out = out.assign(_o=rank).sort_values(["_o", "top_pick", "ticker"], ascending=[True, False, True]).drop(columns="_o")
    return out, edge, mkt


# ---------------------------------------------------------------- alerts + positions
POS_COLS = ["contract", "ticker", "side", "expiry", "long_strike", "short_strike", "debit", "width", "max_profit",
            "entry_date", "contracts", "contracts_open", "stock_entry", "stop", "target", "time_stop",
            "tp1_done", "realized", "status", "exit_date", "exit_reason", "exit_value", "stock_exit", "pnl", "pnl_pct"]


def load_positions(cfg):
    p = os.path.join(V3.data_dir(cfg), "positions_v4.csv")
    if os.path.exists(p):
        df = pd.read_csv(p)
        for c in POS_COLS:
            if c not in df.columns:
                df[c] = None
        return df[POS_COLS].astype(object)
    return pd.DataFrame(columns=POS_COLS).astype(object)


def save_positions(df, cfg):
    df.to_csv(os.path.join(V3.data_dir(cfg), "positions_v4.csv"), index=False)


def buy_card(r, mkt, cfg=CFG):
    side = "CALL" if r["side"] == "call" else "PUT"
    sw, tw = ("below", "up to") if r["side"] == "call" else ("above", "down to")
    tp1 = r["debit"] + cfg["tp1_frac"] * r["max_profit"]
    tp2 = r["debit"] + cfg["tp2_frac"] * r["max_profit"]
    lines = ["BUY %s SPREAD  %s  %s" % (side, r["ticker"], "* TOP PICK" if r.get("top_pick") else ""),
             "Buy  leg : %s %s $%g %s" % (r["ticker"], r["expiry"], r["long_strike"], side),
             "Sell leg : %s %s $%g %s" % (r["ticker"], r["expiry"], r["short_strike"], side),
             "Pay      : %d spread(s) at about $%.2f debit = $%d" % (r["contracts"], r["debit"], r["total_cost"]),
             "Max value: $%.2f  (max profit $%.2f = %.1fx)" % (r["width"], r["max_profit"], r["rr"]),
             "Stock now: $%.2f" % r.get("live_price", r["price"]),
             "Stop     : close if stock trades %s $%.2f" % (sw, r["stop"]),
             "Target   : close when stock moves %s $%.2f" % (tw, r["target"]),
             "Profit 1 : sell half when spread is worth $%.2f" % tp1,
             "Profit 2 : sell the rest at $%.2f" % tp2,
             "Time stop: close by %s (15 sessions)" % r["time_stop"],
             "Market   : SPY %.2f > 50d %.2f & 200d %.2f, VIX %.2f" % (mkt["spy"], mkt["sma50"], mkt["sma200"], mkt["vix"])
             if r["side"] == "call" else
             "Market   : SPY %.2f < 50d %.2f, VIX %.2f" % (mkt["spy"], mkt["sma50"], mkt["vix"]),
             "Backtest : %s setups %+.2fR after costs (n=%d)" % (side.lower(), r["bt_side_netR"], r["bt_side_n"]),
             "Earnings : %s" % r.get("earnings", "-"),
             "Why      : %s" % r["confirm"]]
    return V3._box(lines)


def sell_card(p, reason, value, px, qty, record):
    side = "CALL" if p["side"] == "call" else "PUT"
    lines = ["SELL %s SPREAD  %s   %s" % (side, p["ticker"], reason),
             "Spread   : %s $%g/$%g %s" % (p["expiry"], float(p["long_strike"]), float(p["short_strike"]), side),
             "Close    : %d of %d spread(s)" % (qty, int(p["contracts"])),
             "Paid     : $%.2f   now worth ~$%.2f" % (float(p["debit"]), value),
             "Stock    : $%.2f" % px,
             "This leg : %s" % V3.money((value - float(p["debit"])) * 100 * qty),
             "Record   : %s" % record]
    return V3._box(lines)


def track_record(pos):
    c = pos[pos["status"] == "CLOSED"]
    if not len(c):
        return "no closed trades yet"
    pnl = c["pnl"].astype(float)
    return "%d closed, %d wins (%.0f%%), total %s" % (len(c), int((pnl > 0).sum()), 100 * (pnl > 0).mean(), V3.money(pnl.sum()))


def alert_buys(out, mkt, cfg, now=None):
    now = now or dt.datetime.now(NY)
    buys = out[out["verdict"].isin(["BUY CALL SPREAD", "BUY PUT SPREAD"])]
    if not len(buys):
        print("No BUY alerts (market %s)." % V3.session(now))
        return 0
    pos = load_positions(cfg)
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
        save_positions(pd.concat([pos, add], ignore_index=True), cfg)
    return len(new) if ok else 0


def _flag(x):
    return str(x).strip().lower() in ("true", "1", "1.0")


def spread_value(data, p):
    """Conservative exit value: long bid - short ask."""
    lb, _ = data.option_quote(p["ticker"], p["expiry"], p["long_strike"], p["side"])
    _, sa = data.option_quote(p["ticker"], p["expiry"], p["short_strike"], p["side"])
    if lb is None or sa is None:
        raise ValueError("leg quote missing")
    return float(min(max(lb - sa, 0.0), float(p["width"])))


def check_exits(data, cfg, now=None):
    """Stock stop, stock target, TP1 (50% of max profit, sell half), TP2 (75%, sell rest),
    15-session time stop, 2 days before expiry."""
    now = now or dt.datetime.now(NY)
    pos = load_positions(cfg)
    if not (pos["status"] == "OPEN").any():
        return 0
    today, cards = now.date(), []
    for idx, p in pos[pos["status"] == "OPEN"].iterrows():
        try:
            px = data.live_price(p["ticker"])
            val = spread_value(data, p)
        except Exception as e:
            print("  exit check failed for", p["contract"], str(e)[:60])
            continue
        call = p["side"] == "call"
        debit, maxp = float(p["debit"]), float(p["max_profit"])
        n_open, n_all = int(p["contracts_open"]), int(p["contracts"])
        profit = val - debit
        reason, qty = None, 0
        if (px <= float(p["stop"])) if call else (px >= float(p["stop"])):
            reason, qty = "STOP HIT", n_open
        elif (px >= float(p["target"])) if call else (px <= float(p["target"])):
            reason, qty = "TARGET HIT", n_open
        elif profit >= cfg["tp2_frac"] * maxp:
            reason, qty = "TAKE PROFIT 75%", n_open
        elif profit >= cfg["tp1_frac"] * maxp and not _flag(p["tp1_done"]):
            half = n_all // 2
            reason, qty = ("TAKE PROFIT 50% - SELL HALF", half) if half >= 1 else ("TAKE PROFIT 50%", n_open)
        elif today >= dt.date.fromisoformat(str(p["time_stop"])):
            reason, qty = "TIME STOP", n_open
        elif (dt.date.fromisoformat(str(p["expiry"])) - today).days <= 2:
            reason, qty = "EXPIRY CLOSE", n_open
        if not reason or qty <= 0:
            continue
        realized = float(p["realized"] or 0) + (val - debit) * 100 * qty
        left = n_open - qty
        pos.loc[idx, ["contracts_open", "realized"]] = [left, round(realized, 2)]
        if reason.startswith("TAKE PROFIT 50%"):
            pos.loc[idx, "tp1_done"] = True
        if left <= 0:
            pos.loc[idx, ["status", "exit_date", "exit_reason", "exit_value", "stock_exit", "pnl", "pnl_pct"]] = [
                "CLOSED", str(today), reason, round(val, 2), px, round(realized, 2),
                round(realized / (debit * 100 * n_all), 4)]
        cards.append((idx, reason, val, px, qty))
    if cards:
        rec = track_record(pos)
        ok = V3.send_cards("Swing-Reversal x QUBO: SELL",
                           [sell_card(pos.loc[i], r, v, x, q, rec) for i, r, v, x, q in cards])
        print("Telegram: %d SELL card(s) %s" % (len(cards), "sent" if ok else "FAILED"))
        save_positions(pos, cfg)
    return len(cards)


def run_forever(data, cfg, manual=(), every_min=30):
    print("Auto mode v4: every %d min while the market is open. Positions: %s" %
          (every_min, os.path.join(V3.data_dir(cfg), "positions_v4.csv")))
    while True:
        now = dt.datetime.now(NY)
        if V3.market_open(now):
            try:
                n_exit = check_exits(data, cfg, now)
                out, _, mkt = scan(data, cfg, manual, now, verbose=False)
                n_buy = alert_buys(out, mkt, cfg, now)
                print(now.strftime("%a %H:%M ET"), "| calls", "ON" if mkt["calls_ok"] else "OFF",
                      "| puts", "ON" if mkt["puts_ok"] else "OFF", "| sells:", n_exit, "| new buys:", n_buy,
                      "| record:", track_record(load_positions(cfg)))
            except Exception as e:
                print(now.strftime("%H:%M"), "error:", str(e)[:120])
            time.sleep(every_min * 60)
        else:
            time.sleep(300)

"""
SWING-REVERSAL x QUBO ENGINE v2  (Strategy Lab build #1, loosened gates)
=====================================================
Blend of three studied sources:

  THOMSETT  - Options for Swing Trading
      * exaggerated moves self-correct in 3-5 sessions
      * never act on one signal: signal + independent confirmation;
        if signals contradict, take the conservative action (no trade)
      * long options ATM or <= 1 strike ITM; IV only confirms, never leads
      * ex-dividend rule: no long calls held through an ex-date
      * fixed dollar size per trade; take profits when they appear

  ANDERSON  - Swing Trading
      * liquidity: price >= $7, average volume >= 500k
      * stage analysis: longs only in stage 2, shorts (puts) only in stage 4
      * entry = swing point low (low, lower low, higher low) in the
        Traders Action Zone (10-day SMA / 30-day EMA); mirror for puts
      * stop below the swing low AND at least one average daily range away;
        target = prior swing high; time stop after a few days
      * options traps: no cheap OTM, no wide spreads, no earnings IV crush
      * think in R; a 2:1 target alone is no edge (gambler's ruin)

  ZAPATA    - Quantum Computing for Finance (classical half)
      * Monte Carlo calibrated by picking the return distribution that best
        reproduces real paths (normal vs Student-t family, KS distance)
      * delta as the least-squares slope of simulated option value vs price
      * basket choice as a binary QUBO:  min  a*b'Sb - mu'b
        solved exactly by brute force when there are <= 20 candidates
      * portfolio delta = sum of position deltas, with a cap

v2 gates (all must pass for BUY CALL / BUY PUT):
  G1 STOCK       price >= $7 and 50-day average volume >= 500k
  G2 TREND       calls: 10-day SMA above a rising 30-day EMA; puts: the mirror
  G3 SETUP       pullback into the Traders Action Zone in the last 3 sessions
                 that is turning back with the trend, OR a swing point,
                 OR a reversal candle at the zone
  G4 CONFIRM     >= 1 independent confirmer (candle, RSI 50 cross,
                 volume/OBV, Fib 38-62% pullback) and no contradiction
  G5 CALENDAR    no earnings in the next ~9 days; no ex-dividend for calls
  G6 IV CHECK    option IV no more than 2x the stock's 20-day realized vol
  G7 ROOM        prior swing high/low gives >= 1.2x the stop distance
  G8 CONTRACT    ATM or 1 strike ITM, open interest >= 100, spread <= 15%
Info only (no longer gates): Monte Carlo odds and expected R (zero-drift,
no historical backtest), cost per contract. The QUBO stars the best
uncorrelated set as top picks; every passing option is still listed.

Data: Yahoo Finance via yfinance (history, option chains, calendar).
Candidate tickers come from Barchart, Market Chameleon and Yahoo screens.
Alert/scan tool only. It never places orders. Educational, not advice.
"""
import argparse
import datetime as dt
import itertools
import math
import sys
import zlib

import numpy as np
import pandas as pd

try:
    from scipy import stats as sps
except Exception:  # scipy is optional; normal-only calibration without it
    sps = None

CONFIG = dict(
    tickers=[],                 # filled from Barchart / Market Chameleon / Yahoo
    use_yahoo_screens=True,     # also pull Yahoo "most_actives" + "day_gainers/losers"
    min_price=7.0, min_avg_vol=500_000,
    min_oi=100, max_spread_pct=0.15,
    risk_per_trade=500.0,       # used for the suggested contract count only
    max_total_risk=2500.0,      # cap for the starred top-pick set
    max_basket=5,
    max_net_delta_dollars=150_000.0,
    hold_days=5,                # Thomsett 3-5 sessions; Anderson time stop
    short_dte=(6, 18),          # Thomsett leg: about 2 weeks
    long_dte=(50, 100),         # Anderson leg: 2-3 months
    taz_tol=0.03,               # pullback must come within 3% of the TAZ
    setup_lookback=3,           # sessions to look back for the pullback
    min_room_R=1.2,
    max_iv_hv=2.0,
    use_backtest_edge=False,    # v2: historical backtest edge removed
    shrink_n=40,
    n_paths=20000, seed=11,
    qubo_alpha=0.15,
    rate=0.04,
)

GATES = ["STOCK", "TREND", "SETUP", "CONFIRM", "CALENDAR", "IV_CHECK", "ROOM", "CONTRACT"]


# ---------------------------------------------------------------- pricing
def ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs(S, K, T, r, sig, kind):
    if T <= 1e-6 or sig <= 1e-6:
        return max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
    sT = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sig * sig) * T) / sT
    d2 = d1 - sT
    if kind == "call":
        return S * ncdf(d1) - K * math.exp(-r * T) * ncdf(d2)
    return K * math.exp(-r * T) * ncdf(-d2) - S * ncdf(-d1)


def implied_vol(price, S, K, T, r, kind):
    lo, hi = 1e-3, 5.0
    intrinsic = max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
    if price <= intrinsic:
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bs(S, K, T, r, mid, kind) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- indicators
def indicators(df):
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    d["sma10"] = c.rolling(10).mean()
    d["ema30"] = c.ewm(span=30, adjust=False).mean()
    d["sma200"] = c.rolling(200).mean()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["obv"] = (np.sign(delta.fillna(0)) * v).cumsum()
    d["vol50"] = v.rolling(50).mean()
    d["ret"] = np.log(c).diff()
    return d


def candle(d, i, side):
    """Thomsett's higher-reliability reversal candles (about 70-80%)."""
    o, c, h, l = (d["Open"].iloc[i], d["Close"].iloc[i], d["High"].iloc[i], d["Low"].iloc[i])
    po, pc = d["Open"].iloc[i - 1], d["Close"].iloc[i - 1]
    body, rng = abs(c - o), max(h - l, 1e-9)
    if side == "call":
        engulf = c > o and pc < po and c >= po and o <= pc
        hammer = (min(o, c) - l) >= 2 * body and (h - max(o, c)) <= body and body / rng < 0.4
        star = (d["Close"].iloc[i - 2] < d["Open"].iloc[i - 2] and
                abs(pc - po) < 0.3 * abs(d["Close"].iloc[i - 2] - d["Open"].iloc[i - 2]) and
                c > o and c > (d["Open"].iloc[i - 2] + d["Close"].iloc[i - 2]) / 2)
        return engulf or hammer or star
    engulf = c < o and pc > po and c <= po and o >= pc
    star_h = (h - max(o, c)) >= 2 * body and (min(o, c) - l) <= body and body / rng < 0.4
    star = (d["Close"].iloc[i - 2] > d["Open"].iloc[i - 2] and
            abs(pc - po) < 0.3 * abs(d["Close"].iloc[i - 2] - d["Open"].iloc[i - 2]) and
            c < o and c < (d["Open"].iloc[i - 2] + d["Close"].iloc[i - 2]) / 2)
    return engulf or star_h or star


def stage(d, i):
    """Anderson's 4 stages from the 10/30 averages and swing structure."""
    s10, e30 = d["sma10"].iloc[i], d["ema30"].iloc[i]
    slope = e30 - d["ema30"].iloc[i - 5]
    hi_now, hi_prev = d["High"].iloc[i - 19:i + 1].max(), d["High"].iloc[i - 39:i - 19].max()
    lo_now, lo_prev = d["Low"].iloc[i - 19:i + 1].min(), d["Low"].iloc[i - 39:i - 19].min()
    if s10 > e30 and slope > 0:
        return 2
    if s10 < e30 and slope < 0:
        return 4
    return 1 if slope <= 0 else 3


def signal(d, i, side, tol, lookback=3):
    """Pullback into the TAZ that is turning, a swing point, or a reversal candle."""
    L, H = d["Low"], d["High"]
    zone_hi = max(d["sma10"].iloc[i - 1], d["ema30"].iloc[i - 1]) * (1 + tol)
    zone_lo = min(d["sma10"].iloc[i - 1], d["ema30"].iloc[i - 1]) * (1 - tol)
    downs = (d["Close"].diff().iloc[i - 5:i - 1] < 0).sum()
    ups = (d["Close"].diff().iloc[i - 5:i - 1] > 0).sum()
    if side == "call":
        swing = L.iloc[i - 1] < L.iloc[i - 2] and L.iloc[i] > L.iloc[i - 1]
        in_taz = L.iloc[i - 1] <= zone_hi and d["Close"].iloc[i] >= zone_lo
        aggressive = candle(d, i, "call") and L.iloc[i] <= zone_hi
        touched = (L.iloc[i - lookback + 1:i + 1] <= zone_hi).any()
        turning = d["Close"].iloc[i] > d["Close"].iloc[i - 1] and d["Close"].iloc[i] >= zone_lo
        ok = (swing and in_taz) or aggressive or (touched and turning)
        return ok, L.iloc[i - lookback + 1:i + 1].min()
    swing = H.iloc[i - 1] > H.iloc[i - 2] and H.iloc[i] < H.iloc[i - 1]
    in_taz = H.iloc[i - 1] >= zone_lo and d["Close"].iloc[i] <= zone_hi
    aggressive = candle(d, i, "put") and H.iloc[i] >= zone_lo
    touched = (H.iloc[i - lookback + 1:i + 1] >= zone_lo).any()
    turning = d["Close"].iloc[i] < d["Close"].iloc[i - 1] and d["Close"].iloc[i] <= zone_hi
    ok = (swing and in_taz) or aggressive or (touched and turning)
    return ok, H.iloc[i - lookback + 1:i + 1].max()


def confirmers(d, i, side):
    """Thomsett: independent confirmation + contradiction check."""
    got, contra = [], []
    rsi, rsi3 = d["rsi"].iloc[i], d["rsi"].iloc[i - 3:i]
    obv_slope = d["obv"].iloc[i] - d["obv"].iloc[i - 10]
    vspike = d["Volume"].iloc[i - 1:i + 1].max() >= 1.5 * d["vol50"].iloc[i]
    swing_hi = d["High"].iloc[i - 30:i - 1].max()
    swing_lo = d["Low"].iloc[i - 30:i - 1].min()
    rng = max(swing_hi - swing_lo, 1e-9)
    if side == "call":
        if candle(d, i, "call"):
            got.append("reversal candle")
        if rsi > 50 and (rsi3 < 50).any():
            got.append("RSI back above 50")
        if vspike or obv_slope > 0:
            got.append("volume/OBV")
        depth = (swing_hi - d["Low"].iloc[i - 1]) / rng
        if 0.33 <= depth <= 0.67:
            got.append("Fib 38-62% retrace")
        if candle(d, i, "put"):
            contra.append("bearish candle")
        if rsi > 75:
            contra.append("RSI overbought")
    else:
        if candle(d, i, "put"):
            got.append("reversal candle")
        if rsi < 50 and (rsi3 > 50).any():
            got.append("RSI back below 50")
        if vspike or obv_slope < 0:
            got.append("volume/OBV")
        depth = (d["High"].iloc[i - 1] - swing_lo) / rng
        if 0.33 <= depth <= 0.67:
            got.append("Fib 38-62% retrace")
        if candle(d, i, "call"):
            contra.append("bullish candle")
        if rsi < 25:
            contra.append("RSI oversold")
    return got, contra


# ---------------------------------------------------------------- Zapata MC
def calibrate(rets):
    """Pick the return distribution that best reproduces the real path (KS)."""
    z = (rets - rets.mean()) / rets.std(ddof=1)
    best = ("normal", None, 1e9)
    if sps is None:
        return "normal", None
    for name, df_ in [("normal", None)] + [("t", k) for k in (3, 4, 5, 6, 8, 12)]:
        if name == "normal":
            ks = sps.kstest(z, "norm").statistic
        else:
            scale = math.sqrt((df_ - 2) / df_)
            ks = sps.kstest(z / scale, "t", args=(df_,)).statistic
        if ks < best[2]:
            best = (name, df_, ks)
    return best[0], best[1]


def shocks(rng, n, days, dist, dof):
    if dist == "t":
        x = rng.standard_t(dof, size=(n, days))
        return x * math.sqrt((dof - 2) / dof)
    return rng.standard_normal((n, days))


def simulate(S0, sigma_d, mu_d, days, dist, dof, n, seed):
    rng = np.random.default_rng(seed)
    e = shocks(rng, n, days, dist, dof)
    logp = np.cumsum(mu_d - 0.5 * sigma_d ** 2 + sigma_d * e, axis=1)
    return S0 * np.exp(logp)


def evaluate_option(paths, plan, opt, cfg):
    """Walk each path to stop / target / time stop and reprice the option."""
    side, stop, target = plan["side"], plan["stop"], plan["target"]
    n, days = paths.shape
    exit_day = np.full(n, days)
    exit_px = paths[:, -1].copy()
    hit_t = np.zeros(n, bool)
    hit_s = np.zeros(n, bool)
    alive = np.ones(n, bool)
    for t in range(days):
        p = paths[:, t]
        ht = alive & ((p >= target) if side == "call" else (p <= target))
        hs = alive & ((p <= stop) if side == "call" else (p >= stop))
        for mask, flag in ((ht, hit_t), (hs, hit_s)):
            exit_day[mask] = t + 1
            exit_px[mask] = p[mask]
            flag[mask] = True
            alive &= ~mask
    T_exit = np.maximum(opt["dte"] - exit_day * 7 / 5, 0) / 365.0
    vals = np.array([bs(s, opt["strike"], T, cfg["rate"], opt["iv"], side)
                     for s, T in zip(exit_px, T_exit)])
    exit_val = np.maximum(vals - opt["half_spread"], 0.0)
    pnl = exit_val - opt["ask"]
    R = pnl / opt["ask"]
    A = np.vstack([exit_px, np.ones(n)]).T
    ls_delta = float(np.linalg.lstsq(A, vals, rcond=None)[0][0])
    return dict(exp_R=float(R.mean()), sd_R=float(R.std()),
                p_target=float(hit_t.mean()), p_stop=float(hit_s.mean()),
                p_profit=float((pnl > 0).mean()), ls_delta=ls_delta)


# ---------------------------------------------------------------- QUBO
def qubo_basket(cands, corr, cfg):
    """min a*b'Sb - mu'b  with risk cap, basket size and net-delta cap."""
    n = len(cands)
    if n == 0:
        return []
    mu = np.array([c["exp_R"] for c in cands])
    sd = np.array([c["sd_R"] for c in cands])
    sgn = np.array([1 if c["side"] == "call" else -1 for c in cands])
    S = corr * np.outer(sd * sgn, sd * sgn)
    risk = np.array([c["risk_dollars"] for c in cands])
    ddol = np.array([c["delta_dollars"] for c in cands])
    best, best_b = 0.0, None

    def ok(b):
        return (b.sum() <= cfg["max_basket"] and (risk * b).sum() <= cfg["max_total_risk"]
                and abs((ddol * b).sum()) <= cfg["max_net_delta_dollars"])

    def cost(b):
        return cfg["qubo_alpha"] * b @ S @ b - mu @ b

    if n <= 20:
        for bits in itertools.product((0, 1), repeat=n):
            b = np.array(bits, float)
            if b.sum() and ok(b) and cost(b) < best:
                best, best_b = cost(b), b
    else:  # greedy add + 1-flip local search
        b = np.zeros(n)
        for i in np.argsort(-mu):
            t = b.copy(); t[i] = 1
            if ok(t) and cost(t) < cost(b):
                b = t
        improved = True
        while improved:
            improved = False
            for i in range(n):
                t = b.copy(); t[i] = 1 - t[i]
                if t.sum() and ok(t) and cost(t) < cost(b) - 1e-12:
                    b, improved = t, True
        best_b = b if b.sum() else None
    return [] if best_b is None else [i for i in range(n) if best_b[i] > 0.5]


# ---------------------------------------------------------------- data
class YahooData:
    def __init__(self):
        import yfinance as yf
        self.yf = yf

    def screens(self):
        out = []
        for key in ("most_actives", "day_gainers", "day_losers"):
            try:
                res = self.yf.screen(key, count=50)
                out += [q["symbol"] for q in res.get("quotes", [])]
            except Exception as e:
                print("  yahoo screen", key, "failed:", e)
        return out

    def history(self, tk):
        h = self.yf.Ticker(tk).history(period="2y", auto_adjust=False)
        return h[["Open", "High", "Low", "Close", "Volume"]].dropna()

    def events(self, tk):
        ev = {"earnings": None, "exdiv": None}
        try:
            cal = self.yf.Ticker(tk).calendar or {}
            e = cal.get("Earnings Date")
            if isinstance(e, (list, tuple)) and e:
                ev["earnings"] = pd.Timestamp(e[0]).date()
            elif e is not None:
                ev["earnings"] = pd.Timestamp(e).date()
            x = cal.get("Ex-Dividend Date")
            if x is not None:
                ev["exdiv"] = pd.Timestamp(x).date()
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
                        out.append(dict(kind=kind, expiry=e, dte=dte, strike=float(r["strike"]),
                                        bid=float(r.get("bid") or 0), ask=float(r.get("ask") or 0),
                                        last=float(r.get("lastPrice") or 0),
                                        oi=float(r.get("openInterest") or 0),
                                        iv=float(r.get("impliedVolatility") or 0)))
        return out


class SyntheticData:
    """Fat-tailed fake market for offline tests (forces some setups)."""
    def __init__(self, seed=3):
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def screens(self):
        return []

    def history(self, tk):
        if tk in self.cache:
            return self.cache[tk]
        rng = np.random.default_rng(zlib.crc32(tk.encode()))
        n = 504
        drift = rng.choice([0.0012, -0.0012, 0.0])
        r = drift + 0.018 * rng.standard_t(4, n) * math.sqrt(0.5)
        c = 50 * np.exp(np.cumsum(r))
        # carve a pullback + swing point low/high at the end
        sgn = 1 if drift >= 0 else -1
        c[-6:-2] *= np.exp(-sgn * np.array([0.01, 0.02, 0.03, 0.035]))
        c[-1] = c[-2] * (1 + sgn * 0.02)
        o = np.r_[c[0], c[:-1]] * (1 + 0.002 * rng.standard_normal(n))
        h = np.maximum(o, c) * (1 + np.abs(0.006 * rng.standard_normal(n)))
        l = np.minimum(o, c) * (1 - np.abs(0.006 * rng.standard_normal(n)))
        v = rng.integers(8e5, 3e6, n).astype(float)
        idx = pd.bdate_range(end=dt.date(2026, 11, 27), periods=n)
        df = pd.DataFrame(dict(Open=o, High=h, Low=l, Close=c, Volume=v), index=idx)
        self.cache[tk] = df
        return df

    def events(self, tk):
        return {"earnings": None, "exdiv": None}

    def chain(self, tk, today, lo, hi):
        S = float(self.history(tk)["Close"].iloc[-1])
        out = []
        for dte in (9, 16, 51, 79):
            if not (lo <= dte <= hi):
                continue
            for k in np.arange(round(S * 0.85), round(S * 1.15) + 1, 1.0):
                for kind in ("call", "put"):
                    iv = 0.38 + 0.15 * abs(math.log(k / S))
                    m = bs(S, k, dte / 365, 0.04, iv, kind)
                    sp = max(0.03, 0.04 * m)
                    out.append(dict(kind=kind, expiry=str(today + dt.timedelta(days=dte)), dte=dte,
                                    strike=float(k), bid=max(m - sp / 2, 0.01), ask=m + sp / 2,
                                    last=m, oi=900.0, iv=iv))
        return out


# ---------------------------------------------------------------- engine
def pooled_signal_drift(hists, cfg):
    """Event study: forward 5-day returns (vol units) after past signals, pooled."""
    zs = {"call": [], "put": []}
    H = cfg["hold_days"]
    for tk, d in hists.items():
        for i in range(60, len(d) - H - 1):
            for side in ("call", "put"):
                st = stage(d, i)
                if (side == "call" and st != 2) or (side == "put" and st != 4):
                    continue
                sig, _ = signal(d, i, side, cfg["taz_tol"])
                if not sig:
                    continue
                got, contra = confirmers(d, i, side)
                if not got or contra:
                    continue
                fwd = math.log(d["Close"].iloc[i + H] / d["Close"].iloc[i])
                sd = d["ret"].iloc[i - 20:i].std() * math.sqrt(H)
                if sd > 0:
                    zs[side].append((1 if side == "call" else -1) * fwd / sd)
    out = {}
    for side, z in zs.items():
        n = len(z)
        m = float(np.mean(z)) if n else 0.0
        out[side] = dict(n=n, raw_z=m, z=m * n / (n + cfg["shrink_n"]))
    return out


def pick_options(chain, S, side, cfg):
    """Thomsett/Anderson strike: ATM or the first strike ITM; best of each tenor."""
    picks = []
    for lo, hi, label in ((*cfg["short_dte"], "Thomsett ~2wk"), (*cfg["long_dte"], "Anderson 2-3mo")):
        rows = [r for r in chain if r["kind"] == side and lo <= r["dte"] <= hi]
        if not rows:
            continue
        exp = min(set(r["expiry"] for r in rows))
        rows = [r for r in rows if r["expiry"] == exp]
        strikes = sorted(set(r["strike"] for r in rows))
        atm = min(strikes, key=lambda k: abs(k - S))
        if side == "call":
            itm = [k for k in strikes if k <= S]
        else:
            itm = [k for k in strikes if k >= S]
        cand = {atm}
        if itm:
            cand.add(max(itm) if side == "call" else min(itm))
        for r in rows:
            if r["strike"] in cand:
                picks.append(dict(r, tenor=label))
    return picks


def scan(data, cfg, today=None, verbose=True):
    today = today or dt.date.today()
    universe = list(dict.fromkeys([t.upper() for t in cfg["tickers"]]))
    if cfg.get("use_yahoo_screens"):
        universe += [t for t in data.screens() if t not in universe]
    hists, rows, cands = {}, [], []
    for tk in universe:
        try:
            h = data.history(tk)
            if len(h) >= 260:
                hists[tk] = indicators(h)
        except Exception as e:
            rows.append(dict(ticker=tk, verdict="NO DATA", note=str(e)[:60]))
    if cfg.get("use_backtest_edge"):
        drift = pooled_signal_drift(hists, cfg)
    else:  # v2: no historical backtest; Monte Carlo assumes zero drift
        drift = {s: dict(n=0, raw_z=0.0, z=0.0) for s in ("call", "put")}
    time_stop = pd.Timestamp(np.busday_offset(today, cfg["hold_days"], roll="forward")).date()
    for tk, d in hists.items():
        i = len(d) - 1
        S = float(d["Close"].iloc[i])
        res = dict(ticker=tk, price=round(S, 2))
        if not (S >= cfg["min_price"] and d["vol50"].iloc[i] >= cfg["min_avg_vol"]):
            rows.append(dict(res, verdict="NO TRADE", failed="STOCK"))
            continue
        st = stage(d, i)
        side = "call" if st == 2 else "put" if st == 4 else None
        res.update(stage=st, side=side or "-")
        if side is None:
            rows.append(dict(res, verdict="NO TRADE", failed="TREND"))
            continue
        sig, swing_px = signal(d, i, side, cfg["taz_tol"], cfg["setup_lookback"])
        if not sig:
            rows.append(dict(res, verdict="NO TRADE", failed="SETUP"))
            continue
        got, contra = confirmers(d, i, side)
        res.update(confirm=", ".join(got) or "-", contra=", ".join(contra) or "-")
        if not got or contra:
            rows.append(dict(res, verdict="NO TRADE", failed="CONFIRM"))
            continue
        ev = data.events(tk)
        win_end = today + dt.timedelta(days=cfg["hold_days"] * 7 // 5 + 2)
        earn_bad = ev["earnings"] is not None and today <= ev["earnings"] <= win_end
        div_bad = side == "call" and ev["exdiv"] is not None and today <= ev["exdiv"] <= win_end
        if earn_bad or div_bad:
            rows.append(dict(res, verdict="NO TRADE", failed="CALENDAR",
                             note="earnings %s / ex-div %s" % (ev["earnings"], ev["exdiv"])))
            continue
        atr = float(d["atr"].iloc[i])
        if side == "call":
            stop = min(swing_px * 0.998, S - atr)
            target = float(d["High"].iloc[i - 25:i - 1].max())
            risk, reward = S - stop, target - S
        else:
            stop = max(swing_px * 1.002, S + atr)
            target = float(d["Low"].iloc[i - 25:i - 1].min())
            risk, reward = stop - S, S - target
        room = reward / risk if risk > 0 else 0
        res.update(stop=round(stop, 2), target=round(target, 2), room_R=round(room, 2))
        if room < cfg["min_room_R"]:
            rows.append(dict(res, verdict="NO TRADE", failed="ROOM"))
            continue
        try:
            chain = data.chain(tk, today, cfg["short_dte"][0], cfg["long_dte"][1])
        except Exception as e:
            rows.append(dict(res, verdict="NO DATA", note="chain: " + str(e)[:50]))
            continue
        rets = d["ret"].dropna().iloc[-252:].values
        dist, dof = calibrate(rets)
        sig_d = 0.6 * d["ret"].iloc[-20:].std() + 0.4 * d["ret"].iloc[-60:].std()
        hv20 = d["ret"].iloc[-20:].std() * math.sqrt(252)
        mu_d = (1 if side == "call" else -1) * drift[side]["z"] * sig_d / math.sqrt(cfg["hold_days"])
        paths = simulate(S, sig_d, mu_d, cfg["hold_days"], dist, dof, cfg["n_paths"], cfg["seed"])
        plan = dict(side=side, stop=stop, target=target)
        best = None
        for o in pick_options(chain, S, side, cfg):
            stale = o["bid"] <= 0 or o["ask"] <= 0
            ask = o["ask"] if not stale else o["last"]
            bid = o["bid"] if not stale else o["last"]
            if ask <= 0:
                continue
            mid = 0.5 * (ask + bid)
            spread_pct = (ask - bid) / mid if mid > 0 else 9
            iv = o["iv"] if o["iv"] > 0.01 else implied_vol(mid, S, o["strike"], o["dte"] / 365, cfg["rate"], side)
            if not iv == iv:
                continue
            liq = o["oi"] >= cfg["min_oi"] and spread_pct <= cfg["max_spread_pct"]
            opt = dict(strike=o["strike"], dte=o["dte"], iv=iv, ask=ask, half_spread=(ask - bid) / 2)
            m = evaluate_option(paths, plan, opt, cfg)
            score = (1 if liq else -9) + m["exp_R"]
            if best is None or score > best["score"]:
                best = dict(o, **m, score=score, liq=liq, stale=stale, spread_pct=spread_pct,
                            iv_used=iv, ask_used=ask, bid_used=bid)
        if best is None or not best["liq"]:
            rows.append(dict(res, verdict="NO TRADE", failed="CONTRACT",
                             note="no liquid ATM/1-ITM option" if best is None else
                             "OI %d, spread %.0f%%" % (best["oi"], 100 * best["spread_pct"])))
            continue
        iv_hv = best["iv_used"] / hv20 if hv20 > 0 else 0
        resolved = best["p_target"] + best["p_stop"]
        p_first = best["p_target"] / resolved if resolved > 0 else 0.0
        cost = best["ask_used"] * 100
        res.update(contract="%s %s %g%s" % (tk, best["expiry"], best["strike"], "C" if side == "call" else "P"),
                   expiry=best["expiry"], strike=best["strike"], tenor=best["tenor"],
                   bid=round(best["bid_used"], 2), ask=round(best["ask_used"], 2),
                   cost_1=round(cost, 0), contracts=max(1, int(cfg["risk_per_trade"] // cost)),
                   iv=round(best["iv_used"], 3), iv_hv=round(iv_hv, 2), oi=int(best["oi"]),
                   spread=round(best["spread_pct"], 3), dist="%s%s" % (dist, dof or ""),
                   p_first=round(p_first, 3), breakeven=round(risk / (risk + reward), 3),
                   exp_R=round(best["exp_R"], 3), delta=round(best["ls_delta"], 2),
                   time_stop=str(time_stop), stale_quote=best["stale"])
        if iv_hv > cfg["max_iv_hv"]:
            rows.append(dict(res, verdict="NO TRADE", failed="IV_CHECK"))
            continue
        cands.append(dict(res, quality=0.25 * len(got) + min(room, 3.0) / 3.0, sd_R=best["sd_R"],
                          risk_dollars=cost,
                          delta_dollars=(1 if side == "call" else -1) * abs(best["ls_delta"]) * 100 * S))
    chosen = []
    if cands:
        Rm = pd.DataFrame({c["ticker"]: hists[c["ticker"]]["ret"].iloc[-60:] for c in cands}).corr().fillna(0).values
        qc = [dict(c, exp_R=c["quality"]) for c in cands]   # QUBO ranks setup quality, penalizes correlation
        chosen = qubo_basket(qc, Rm, cfg)
    for j, c in enumerate(cands):
        c = dict(c)
        for k in ("sd_R", "risk_dollars", "delta_dollars"):
            c.pop(k, None)
        c["verdict"] = "BUY CALL" if c["side"] == "call" else "BUY PUT"
        c["top_pick"] = j in chosen
        rows.append(c)
    out = pd.DataFrame(rows)
    order = {"BUY CALL": 0, "BUY PUT": 0, "NO TRADE": 2, "NO DATA": 3}
    out["_o"] = out["verdict"].map(order).fillna(4)
    if "top_pick" not in out.columns:
        out["top_pick"] = False
    out["top_pick"] = out["top_pick"].fillna(False).astype(bool)
    out = out.sort_values(["_o", "top_pick", "ticker"], ascending=[True, False, True]).drop(columns="_o")
    return out, drift


# ---------------------------------------------------------------- Telegram
def _secret(name):
    try:
        from google.colab import userdata
        v = userdata.get(name)
        return v.strip() if v else v
    except Exception:
        import os
        return os.environ.get(name)


BOT_TOKEN_SECRET = "SWING_QUBO_BOT_TOKEN"   # this strategy's OWN bot: @swing_reversal_qubo_bot
CHAT_ID_SECRET = "SWING_QUBO_CHAT_ID"       # optional; found automatically after you press START
# Rule: each strategy has its own Telegram bot. This engine never reads another bot's secrets.

OWN_BOT_USERNAME = "swing_reversal_qubo_bot"   # the ONLY Telegram bot this strategy may post as
_verified_bots = {}


def _is_own_bot(token):
    """Hard lock (Nov 30 2026): ask Telegram which bot this token belongs to and refuse to send
    unless it is @swing_reversal_qubo_bot. Swing-Reversal x QUBO never posts as
    @potter_and_fourier_bot or any other strategy's bot."""
    import requests
    if token not in _verified_bots:
        try:
            name = requests.get("https://api.telegram.org/bot%s/getMe" % token, timeout=15).json()["result"]["username"]
        except Exception as ex:
            print("  Could not confirm which bot the token belongs to (%s): not sent" % type(ex).__name__)
            return False
        _verified_bots[token] = name
    if _verified_bots[token].lower() != OWN_BOT_USERNAME:
        print("  BLOCKED: %s belongs to @%s, not @%s. Nothing sent." % (BOT_TOKEN_SECRET, _verified_bots[token], OWN_BOT_USERNAME))
        return False
    return True


def _chat_id(token):
    import os, requests
    cid = _secret(CHAT_ID_SECRET)
    if cid:
        return cid
    if os.path.exists("swing_qubo_chat_id.txt"):
        return open("swing_qubo_chat_id.txt").read().strip()
    upd = requests.get("https://api.telegram.org/bot%s/getUpdates" % token, timeout=20).json()
    chats = [u["message"]["chat"]["id"] for u in upd.get("result", []) if "message" in u]
    if not chats:
        print("  Open @swing_reversal_qubo_bot in Telegram and press START, then run again.")
        return None
    open("swing_qubo_chat_id.txt", "w").write(str(chats[-1]))
    return str(chats[-1])


def tg_send(text):
    """Send one HTML message with THIS strategy's bot only (Colab secret
    SWING_QUBO_BOT_TOKEN). The token never appears in code."""
    import requests
    token = _secret(BOT_TOKEN_SECRET)
    if not token:
        print("  Colab secret %s missing: not sent" % BOT_TOKEN_SECRET)
        return False
    if not _is_own_bot(token):
        return False
    cid = _chat_id(token)
    if not cid:
        return False
    for attempt in range(3):
        try:
            r = requests.post("https://api.telegram.org/bot%s/sendMessage" % token,
                              data={"chat_id": cid, "text": text[:4000], "parse_mode": "HTML"}, timeout=30)
            if r.ok:
                return True
            print("  Telegram error:", r.text[:150])
            if r.status_code == 400:
                return False
        except Exception as e:
            print("  Telegram send failed:", e)
        import time
        time.sleep(5 * (attempt + 1))
    return False


def box_card(r):
    """One option as an easy-to-read box (monospace)."""
    side = "CALL" if r["side"] == "call" else "PUT"
    star = "* TOP PICK" if r.get("top_pick") else ""
    stop_word = "below" if r["side"] == "call" else "above"
    tgt_word = "up to" if r["side"] == "call" else "down to"
    lines = [
        "BUY %s  %s  %s" % (side, r["ticker"], star),
        "Contract : %s %s $%g %s" % (r["ticker"], r["expiry"], r["strike"], side),
        "Pay      : about $%.2f (ask)  = $%d per contract" % (r["ask"], r["cost_1"]),
        "Stock now: $%.2f" % r["price"],
        "Stop     : sell if stock closes %s $%.2f" % (stop_word, r["stop"]),
        "Target   : sell when stock moves %s $%.2f" % (tgt_word, r["target"]),
        "Time stop: sell by %s (5 sessions)" % r["time_stop"],
        "Room     : %.1fx the stop distance" % r["room_R"],
        "IV vs HV : %.2f   delta %.2f   OI %d" % (r["iv_hv"], r["delta"], r["oi"]),
        "Why      : %s" % r["confirm"],
    ]
    if r.get("stale_quote"):
        lines.append("Note     : weekend/stale quote - check the live ask first")
    w = max(len(x) for x in lines) + 2
    top = "+" + "-" * w + "+"
    body = ["| " + x.ljust(w - 1) + "|" for x in lines]
    return "\n".join([top, body[0], top] + body[1:] + [top])


def alert(out, seen=None, title="Swing-Reversal x QUBO scan"):
    """Send every BUY option as a boxed card. Skips contracts already in seen."""
    import html
    seen = set() if seen is None else seen
    buys = out[out["verdict"].isin(["BUY CALL", "BUY PUT"])]
    new = [r for _, r in buys.iterrows() if r["contract"] not in seen]
    stamp = dt.datetime.now().strftime("%b %d %H:%M")
    if not new:
        print("No new BUY options to alert.")
        return seen
    header = "<b>%s</b>  %s\n%d option(s) passed all 8 gates. Scan tool only: you place any trade yourself." % (
        html.escape(title), stamp, len(new))
    msgs, cur = [], header
    for r in new:
        block = "\n<pre>" + html.escape(box_card(r)) + "</pre>"
        if len(cur) + len(block) > 3800:
            msgs.append(cur)
            cur = ""
        cur += block
    msgs.append(cur)
    sent = all(tg_send(m) for m in msgs)
    print("Telegram: sent %d card(s) in %d message(s)" % (len(new), len(msgs)) if sent else "Telegram: send failed")
    if sent:
        seen.update(r["contract"] for r in new)
    return seen


def market_open(now=None):
    from zoneinfo import ZoneInfo
    now = now or dt.datetime.now(ZoneInfo("America/New_York"))
    t = now.hour * 60 + now.minute
    return now.weekday() < 5 and 9 * 60 + 35 <= t <= 15 * 60 + 55


def run_forever(cfg, every_min=30, data=None):
    """Scan every every_min minutes in US market hours and alert new BUYs.
    Keep the Colab tab open; stop with the stop button."""
    import time
    from zoneinfo import ZoneInfo
    data = data or YahooData()
    seen, day = set(), None
    print("Auto-scan running: every %d min, 9:35-15:55 ET, Mon-Fri." % every_min)
    while True:
        now = dt.datetime.now(ZoneInfo("America/New_York"))
        if now.date() != day:
            seen, day = set(), now.date()
        if market_open(now):
            try:
                out, _ = scan(data, cfg, now.date(), verbose=False)
                n = int(out["verdict"].isin(["BUY CALL", "BUY PUT"]).sum())
                print(now.strftime("%H:%M"), "ET scan:", len(out), "names,", n, "BUY")
                seen = alert(out, seen)
            except Exception as e:
                print("scan error:", e)
            time.sleep(every_min * 60)
        else:
            time.sleep(300)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tickers", default="")
    ap.add_argument("--risk", type=float, default=None)
    a = ap.parse_args(argv)
    cfg = dict(CONFIG)
    if a.tickers:
        cfg["tickers"] = [t.strip() for t in a.tickers.split(",") if t.strip()]
    if a.risk:
        cfg["risk_per_trade"] = a.risk
    if a.synthetic:
        cfg["use_yahoo_screens"] = False
        data, today = SyntheticData(), dt.date(2026, 11, 29)
    else:
        data, today = YahooData(), dt.date.today()
    out, _ = scan(data, cfg, today)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    cols = [c for c in ("verdict", "ticker", "side", "stage", "price", "contract", "tenor", "ask",
                        "contracts", "stop", "target", "room_R", "p_first", "breakeven",
                        "exp_R", "iv_hv", "confirm", "failed", "note") if c in out.columns]
    print(out[cols].to_string(index=False))
    out.to_csv("swing_qubo_scan.csv", index=False)
    print("\nGate fail counts:", out.get("failed", pd.Series(dtype=str)).value_counts().to_dict())
    print("Saved swing_qubo_scan.csv. Scan tool only: it never places orders.")
    return out


if __name__ == "__main__":
    main()

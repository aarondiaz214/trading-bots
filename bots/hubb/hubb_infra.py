#!/usr/bin/env python3
"""
HUBB Trade Infrastructure v3 - Fourier x Black-Scholes, staged and verified
===========================================================================
Objective: find short-term call or put BUYS, sell into a profitable move,
risk capped on every trade. Never places trades. Educational tool only.

Pipeline (each stage must PASS before the next one runs):
  0 BRIEF    locked rules for the run, hashed so every result says which rules it used
  1 COLLECT  pull data ONCE into a snapshot file; nothing downstream touches the internet
  2 VERIFY   check the raw data before any analysis (freshness, consistency, row sanity,
             completeness). Bad rows get re-fetched once; still bad = excluded, never guessed
  3 SCAN     market's view (Black-Scholes IV) vs ours (Fourier-priced forecast distribution)
  4 PAPER    best call and best put paper-traded on simulated paths with the exit plan
  5 AUDIT    independent recompute of every reported number and gate; disagreement = WAIT
  6 VERDICT  10-gate Trade Consensus Checklist -> TRADE / WAIT / NO TRADE, every number sourced,
             assumptions listed for Aaron to confirm
  7 LOG      hash-chained journal + run log; same data + same rules must give the same verdict

Sources: Alonso, Leitao & Vazquez (arXiv:2510.19494) Fourier pricing; Black-Scholes;
Natenberg vol blend (75/25 history vs implied); Bittman three-part forecast and IV stress;
Potter/Hale exits (stock stop, thirds, time stop); Haiqu-style staged verification.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from types import MappingProxyType

import numpy as np
import pandas as pd

try:
    from scipy.special import ndtr
except ImportError:  # pragma: no cover
    ndtr = np.vectorize(lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0))))
try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None

# ============================================================================
# 0. BRIEF - the locked rules (CLI can override; the result is frozen + hashed)
# ============================================================================
DEFAULT_BRIEF = dict(
    version="3.0",
    objective="Buy calls/puts for short-term moves, sell into strength, capped risk. Never trade.",
    dte_min=14, dte_max=60, max_expiries=3, moneyness=0.15, delta_min=0.25, delta_max=0.80,
    min_oi=500, max_spread_pct=0.10, vol_edge_pts=2.0, price_edge_pct=0.05,
    n_paths_fourier=20000, n_terms=256, hist_weight=0.75,
    stop_atr=1.5, targets=[1.25, 1.5, 2.0], n_paths_paper=5000, min_pop=0.40,
    account=10000.0, risk_pct=0.02, earnings_crush_pts=10.0,
    min_history=130, max_stale_days=4, parity_warn=0.015, parity_fail=0.05, iv_band=[0.5, 2.0],
    banned_inputs=["analyst price targets", "sentiment", "hype", "sportsbook odds"],
)
OK, WARN, NO = "✅", "⚠️", "❌"
GATES = ["Plan written", "Market", "Stock & liquidity", "Setup", "Vol/price edge",
         "Structure", "Price/fill", "Size", "Exit plan (paper)", "Journal"]
SCAN_GATES = ["LIQUIDITY", "MODEL", "TREND", "VOL_EDGE", "PRICE_EDGE"]
OUT = "hubb_out"
D = "$"  # dollar sign kept in a variable so the file can be pasted safely into the browser


def sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def seed_for(*parts):
    return int(sha(list(parts))[:12], 16) % (2 ** 32)


def lock_brief(**overrides):
    b = dict(DEFAULT_BRIEF)
    b.update({k: v for k, v in overrides.items() if v is not None})
    return MappingProxyType(b), sha(b)


def ny_now():
    if ZoneInfo is not None:
        return dt.datetime.now(ZoneInfo("America/New_York"))
    return dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=5)


def market_is_open(now):
    return now.weekday() < 5 and dt.time(9, 30) <= now.time() <= dt.time(16, 0)


def pct(v, d=1):
    return "n/a" if v is None or not np.isfinite(v) else f"{v * 100:.{d}f}%"


def money(v):
    return "n/a" if not np.isfinite(v) else f"{'+' if v >= 0 else '-'}{D}{abs(v):,.0f}"


# ============================================================================
# Math: Black-Scholes (market's distribution), scalar reference + vectorized
# ============================================================================
_SQ2 = math.sqrt(2.0)


def norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / _SQ2))


def bs_price(S, K, T, r, q, sig, kind):
    """Scalar reference version. The auditor uses this, never the vectorized one."""
    if T <= 0 or sig <= 0:
        return max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
    sT = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / sT
    d2 = d1 - sT
    if kind == "call":
        return S * math.exp(-q * T) * norm_cdf(d1) - K * math.exp(-r * T) * norm_cdf(d2)
    return K * math.exp(-r * T) * norm_cdf(-d2) - S * math.exp(-q * T) * norm_cdf(-d1)


def bs_delta(S, K, T, r, q, sig, kind):
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    return math.exp(-q * T) * (norm_cdf(d1) if kind == "call" else norm_cdf(d1) - 1.0)


def _d12(S, K, T, r, q, sig):
    S, K = np.asarray(S, float), np.asarray(K, float)
    sig = np.maximum(np.asarray(sig, float), 1e-8)
    T = max(float(T), 1e-8)
    sT = sig * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sig * sig) * T) / sT
    return d1, d1 - sT, T


def bs_vec(S, K, T, r, q, sig, is_call):
    d1, d2, T = _d12(S, K, T, r, q, sig)
    S, K = np.asarray(S, float), np.asarray(K, float)
    eq, er = math.exp(-q * T), math.exp(-r * T)
    call = S * eq * ndtr(d1) - K * er * ndtr(d2)
    put = K * er * ndtr(-d2) - S * eq * ndtr(-d1)
    return np.where(is_call, call, put)


def delta_vec(S, K, T, r, q, sig, is_call):
    d1, _, T = _d12(S, K, T, r, q, sig)
    return math.exp(-q * T) * np.where(is_call, ndtr(d1), ndtr(d1) - 1.0)


def iv_vec(price, S, K, T, r, q, is_call, iters=64):
    """Vectorized bisection IV for a whole chain at once (was 120 Python loops per row).
    NaN when the price breaks no-arbitrage bounds."""
    price, K = np.asarray(price, float), np.asarray(K, float)
    is_call = np.asarray(is_call, bool)
    if T <= 0 or price.size == 0:
        return np.full(price.shape, np.nan)
    eq, er = math.exp(-q * T), math.exp(-r * T)
    lower = np.where(is_call, np.maximum(S * eq - K * er, 0.0), np.maximum(K * er - S * eq, 0.0))
    upper = np.where(is_call, S * eq, K * er)
    ok = np.isfinite(price) & (price > lower + 1e-10) & (price < upper)
    p = np.where(ok, price, 0.5 * (lower + upper))
    lo, hi = np.full(price.shape, 1e-4), np.full(price.shape, 5.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = bs_vec(S, K, T, r, q, mid, is_call) > p
        hi, lo = np.where(above, mid, hi), np.where(above, lo, mid)
    out = 0.5 * (lo + hi)
    out[~ok] = np.nan
    return out


# ============================================================================
# Math: Fourier (cosine-series) pricer from the paper, vectorized over strikes
#   density of y = ln(S_T/S0) on [a,b]: f(y) ~ sum' A_k cos(k*pi*(y-a)/(b-a))
# ============================================================================
def _u(n, a, b):
    return np.arange(n) * np.pi / (b - a)


def _chi(u, a, c, d):
    ud, uc = u * (d - a), u * (c - a)
    ed, ec = np.exp(d), np.exp(c)
    return (np.cos(ud) * ed - np.cos(uc) * ec + u * np.sin(ud) * ed - u * np.sin(uc) * ec) / (1.0 + u * u)


def _psi(u, a, c, d):
    safe = np.where(u == 0, 1.0, u)
    return np.where(u == 0, d - c, (np.sin(u * (d - a)) - np.sin(u * (c - a))) / safe)


def cos_price_vec(A, a, b, S0, K, T, r, is_call):
    K = np.atleast_1d(np.asarray(K, float))
    is_call = np.broadcast_to(np.asarray(is_call, bool), K.shape)
    u = _u(len(A), a, b)[None, :]
    c = np.clip(np.log(K / S0), a, b)[:, None]
    Kc = K[:, None]
    call_v = S0 * _chi(u, a, c, b) - Kc * _psi(u, a, c, b)
    put_v = Kc * _psi(u, a, a, c) - S0 * _chi(u, a, a, c)
    V = np.where(is_call[:, None], call_v, put_v)
    w = np.ones(len(A))
    w[0] = 0.5
    return math.exp(-r * T) * (V * (w * A)[None, :]).sum(axis=1)


def coeffs_from_cf(cf, a, b, n):
    u = _u(n, a, b)
    return 2.0 / (b - a) * np.real(cf(u) * np.exp(-1j * u * a))


def coeffs_from_samples(y, a, b, n, chunk=4000):
    u = _u(n, a, b)
    acc = np.zeros(n)
    for i in range(0, len(y), chunk):
        acc += np.cos(np.outer(u, y[i:i + chunk] - a)).sum(axis=1)
    return 2.0 / (b - a) * acc / len(y)


def lognormal_cf(u, r, q, sig, T):
    return np.exp(1j * u * (r - q - 0.5 * sig ** 2) * T - 0.5 * sig ** 2 * u ** 2 * T)


def lognormal_bounds(r, q, sig, T, L=12.0):
    c1, s = (r - q - 0.5 * sig ** 2) * T, sig * math.sqrt(T)
    return c1 - L * s, c1 + L * s


def sample_bounds(y, L=8.0):
    m, s = float(np.mean(y)), float(np.std(y))
    return min(float(y.min()), m - L * s), max(float(y.max()), m + L * s)


# ============================================================================
# Our forecast distribution and price paths
# ============================================================================
def hist_vol(lr, w):
    return float(np.std(lr[-w:], ddof=1) * math.sqrt(252))


def ewma_vol(lr, lam=0.94):
    var = float(np.var(lr[:20], ddof=1)) if len(lr) > 20 else float(np.var(lr))
    for x in lr[20:]:
        var = lam * var + (1 - lam) * x * x
    return math.sqrt(var * 252)


def forecast_vol(lr, trading_days, atm_iv, brief):
    """Natenberg blend: history windows weighted toward the option's life + EWMA,
    then 75/25 with the market's ATM IV."""
    windows = [w for w in (20, 60, 120, 250) if len(lr) >= w + 1]
    if not windows:
        raise ValueError("not enough price history for a vol forecast")
    hv = {w: hist_vol(lr, w) for w in windows}
    wts = {w: 1.0 / (1.0 + abs(math.log(w / max(trading_days, 1.0)))) for w in windows}
    blend = sum(hv[w] * wts[w] for w in windows) / sum(wts.values())
    hist = 0.7 * blend + 0.3 * ewma_vol(lr)
    hw = brief["hist_weight"]
    fc = hw * hist + (1 - hw) * atm_iv if np.isfinite(atm_iv) else hist
    return fc, dict(hv=hv, hist_blend=hist)


def _bootstrap(lr, n_days, n_paths, rng, block=5):
    if not np.isfinite(lr).all() or lr.std() == 0:
        raise ValueError("price history is flat or has bad values")
    z = (lr - lr.mean()) / lr.std(ddof=1)
    blk = max(1, min(block, n_days, len(z) - 1))
    nb = int(math.ceil(n_days / blk))
    starts = rng.integers(0, len(z) - blk + 1, size=(n_paths, nb))
    return z[(starts[..., None] + np.arange(blk)).reshape(n_paths, nb * blk)[:, :n_days]]


def forecast_samples(lr, sig, T, r, q, n_paths, rng):
    """Shape from history (5-day block bootstrap keeps fat tails), scaled to our vol,
    centred so E[S_T] = forward."""
    x = _bootstrap(lr, max(1, int(round(T * 252))), n_paths, rng).sum(axis=1)
    x = (x - x.mean()) / x.std() * sig * math.sqrt(T)
    return x + (r - q) * T - math.log(float(np.mean(np.exp(x))))


def simulate_paths(lr, sig, n_days, r, q, n_paths, rng):
    d = _bootstrap(lr, n_days, n_paths, rng)
    d = (d - d.mean()) / d.std() * sig / math.sqrt(252)
    tot = float(d.sum(axis=1).std())
    if tot > 0:
        d *= sig * math.sqrt(n_days / 252) / tot
    d += (r - q) / 252 - math.log(float(np.mean(np.exp(d))))
    return np.exp(np.cumsum(d, axis=1))


def dist_stats(x):
    m, s = float(np.mean(x)), float(np.std(x))
    z = (x - m) / s
    return dict(sd=s, skew=float(np.mean(z ** 3)), ex_kurt=float(np.mean(z ** 4) - 3.0))


def rsi(closes, n=14):
    d = np.diff(closes[-(n * 5):])
    up, dn = np.clip(d, 0, None), np.clip(-d, 0, None)
    au, ad = up[:n].mean(), dn[:n].mean()
    for u_, w_ in zip(up[n:], dn[n:]):
        au, ad = (au * (n - 1) + u_) / n, (ad * (n - 1) + w_) / n
    return 100.0 if ad == 0 else 100.0 - 100.0 / (1.0 + au / ad)


def atr(high, low, close, n=14):
    tr = np.maximum(high[1:] - low[1:], np.maximum(abs(high[1:] - close[:-1]), abs(low[1:] - close[:-1])))
    return float(tr[-n:].mean())


# ============================================================================
# 1. COLLECT - providers build one self-contained snapshot per ticker
# ============================================================================
def _row(kind, strike, bid, ask, oi, vol, last):
    f = lambda v: None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v)
    return dict(kind=kind, strike=float(strike), bid=f(bid), ask=f(ask),
                oi=None if oi is None or not np.isfinite(oi) else int(oi),
                volume=0 if vol is None or not np.isfinite(vol) else int(vol), last=f(last))


class YFinanceProvider:
    name = "yfinance"

    def __init__(self, workers=3, retries=3):
        import yfinance as yf
        self.yf, self.workers, self.retries = yf, workers, retries
        self._mkt, self._tk = None, {}

    def _retry(self, fn, *a, **k):
        err = None
        for i in range(self.retries):
            try:
                return fn(*a, **k)
            except Exception as e:  # rate limits / timeouts: back off and retry
                err = e
                time.sleep(1.5 * 2 ** i)
        raise err

    def _t(self, tk):
        if tk not in self._tk:
            self._tk[tk] = self.yf.Ticker(tk)
        return self._tk[tk]

    def _hist(self, tk, period="2y"):
        h = self._retry(self._t(tk).history, period=period, auto_adjust=True).dropna(subset=["Close"])
        if h.empty:
            raise ValueError(f"no price history for {tk}")
        return h

    def market(self):
        if self._mkt is None:  # fetched once per run, shared by every ticker
            spy = self._hist("SPY")
            vix, r, r_src = float("nan"), 0.04, "default 4% (^IRX unavailable)"
            try:
                vix = float(self._hist("^VIX", "5d")["Close"].iloc[-1])
            except Exception:
                pass
            try:
                v = float(self._hist("^IRX", "10d")["Close"].iloc[-1]) / 100.0
                if 0.0 <= v < 0.2:
                    r, r_src = v, "^IRX 13-week T-bill"
            except Exception:
                pass
            self._mkt = dict(spy_close=spy["Close"].round(4).tolist(), vix=vix, r=r, r_src=r_src)
        return self._mkt

    def chain(self, tk, exp):
        oc = self._retry(self._t(tk).option_chain, exp)
        rows = []
        for kind, df in (("call", oc.calls), ("put", oc.puts)):
            for rec in df.itertuples(index=False):
                rows.append(_row(kind, rec.strike, getattr(rec, "bid", None), getattr(rec, "ask", None),
                                 getattr(rec, "openInterest", None), getattr(rec, "volume", None),
                                 getattr(rec, "lastPrice", None)))
        return rows

    def snapshot(self, tk, brief, today):
        h = self._hist(tk)
        t = self._t(tk)
        exps = [e for e in self._retry(lambda: list(t.options))
                if brief["dte_min"] <= (dt.date.fromisoformat(e) - today).days <= brief["dte_max"]]
        exps = exps[:brief["max_expiries"]]
        with ThreadPoolExecutor(max(1, min(self.workers, len(exps)))) as ex:  # chains in parallel
            chains = dict(zip(exps, ex.map(lambda e: self.chain(tk, e), exps)))
        spot = float(h["Close"].iloc[-1])
        q = 0.0
        try:
            d = t.dividends
            if d is not None and len(d):
                cut = pd.Timestamp.now(tz=d.index.tz) - pd.Timedelta(days=365)
                q = float(d[d.index >= cut].sum()) / spot
        except Exception:
            pass
        earnings = exdiv = None
        try:
            cal = t.calendar
            if isinstance(cal, dict):
                ed = cal.get("Earnings Date")
                if ed:
                    earnings = pd.Timestamp(ed[0]).date().isoformat()
                if cal.get("Ex-Dividend Date"):
                    exdiv = pd.Timestamp(cal["Ex-Dividend Date"]).date().isoformat()
        except Exception:
            pass
        m = self.market()
        return dict(ticker=tk, provider=self.name, asof=today.isoformat(),
                    dates=[x.date().isoformat() for x in h.index],
                    high=h["High"].round(4).tolist(), low=h["Low"].round(4).tolist(),
                    close=h["Close"].round(4).tolist(), volume=h["Volume"].astype(float).tolist(),
                    r=m["r"], r_src=m["r_src"], q=q, earnings=earnings, exdiv=exdiv,
                    expiries=chains, spy_close=m["spy_close"], vix=m["vix"])


class SyntheticProvider:
    """Offline fake market (fat tails, skew, wide spreads) with two deliberately bad
    rows per ticker so the verification stage can prove it catches them."""
    name = "synthetic"

    def __init__(self, today, seed=11, inject_bad=True):
        self.today, self.seed, self.inject_bad = today, seed, inject_bad

    def _rng(self, tk, salt=0):
        return np.random.default_rng(seed_for(self.seed, tk, salt))

    def _series(self, tk, n=504):
        rng = self._rng(tk)
        drift, vol = rng.uniform(-0.8, 0.8) / 252, rng.uniform(0.25, 0.6) / math.sqrt(252)
        close = 100.0 * np.exp(np.cumsum(drift + vol * rng.standard_t(4, size=n) / math.sqrt(2.0)))
        high = close * (1 + np.abs(rng.normal(0, vol * 0.6, n)))
        low = close * (1 - np.abs(rng.normal(0, vol * 0.6, n)))
        last = self.today if self.today.weekday() < 5 else self.today - dt.timedelta(days=self.today.weekday() - 4)
        dates = [d.date().isoformat() for d in pd.bdate_range(end=last, periods=n)]
        return dict(dates=dates, close=close, high=high, low=low,
                    volume=rng.integers(500_000, 2_000_000, n).astype(float))

    def chain(self, tk, exp):
        s = self._series(tk)
        spot = float(s["close"][-1])
        T = (dt.date.fromisoformat(exp) - self.today).days / 365.0
        rng = self._rng(tk, salt=exp)
        base = float(np.std(np.diff(np.log(s["close"]))[-60:]) * math.sqrt(252))
        step = 1.0 if spot < 50 else (2.5 if spot < 150 else 5.0)
        rows, level = [], base * rng.uniform(0.85, 1.2)
        for K in np.arange(math.floor(spot * 0.7 / step) * step, spot * 1.3, step):
            m = math.log(K / spot)
            iv = max(0.05, level * rng.uniform(0.98, 1.02) - 0.15 * m + 0.4 * m * m)
            for kind in ("call", "put"):
                mid = bs_price(spot, K, T, 0.04, 0.01, iv, kind)
                spr = max(0.05, mid * rng.uniform(0.02, 0.25))
                rows.append(_row(kind, K, max(0.0, round(mid - spr / 2, 2)), round(mid + spr / 2, 2),
                                 int(rng.integers(0, 3000)), int(rng.integers(0, 500)), round(mid, 2)))
        if self.inject_bad and exp == getattr(self, "_first", None):
            near = sorted(range(len(rows)), key=lambda i: abs(rows[i]["strike"] - spot))
            calls = [i for i in near if rows[i]["kind"] == "call"]
            b = rows[calls[0]]
            b["bid"], b["ask"] = b["ask"] + 0.5, b["ask"]          # crossed quote
            rows[calls[1]]["bid"] = rows[calls[1]]["ask"] = 999.0  # typo-style bad print
        return rows

    def _exps(self):
        exps = [(self.today + dt.timedelta(days=d)) for d in (6, 20, 34, 48, 62)]
        return [e.isoformat() for e in exps]

    def snapshot(self, tk, brief, today):
        s = self._series(tk)
        exps = [e for e in self._exps()
                if brief["dte_min"] <= (dt.date.fromisoformat(e) - today).days <= brief["dte_max"]]
        exps = exps[:brief["max_expiries"]]
        self._first = exps[0] if exps else None
        return dict(ticker=tk, provider=self.name, asof=today.isoformat(), dates=s["dates"],
                    high=s["high"].round(4).tolist(), low=s["low"].round(4).tolist(),
                    close=s["close"].round(4).tolist(), volume=s["volume"].tolist(),
                    r=0.04, r_src="synthetic", q=0.01,
                    earnings=(today + dt.timedelta(days=40)).isoformat(), exdiv=None,
                    expiries={e: self.chain(tk, e) for e in exps},
                    spy_close=self._series("SPY")["close"].round(4).tolist(), vix=18.0)


def snapshot_hash(snap):
    return sha({k: v for k, v in snap.items() if k != "fetched_utc"})


def save_snapshot(snap):
    os.makedirs(f"{OUT}/snapshots", exist_ok=True)
    path = f"{OUT}/snapshots/{snap['ticker']}_{snap['asof']}_{snapshot_hash(snap)[:8]}.json"
    with open(path, "w") as f:
        json.dump(snap, f)
    return path


# ============================================================================
# 2. VERIFY - check raw data before any analysis
# ============================================================================
def verify(snap, brief, today, now=None):
    now = now or ny_now()
    checks, missing, crit = [], [], False

    def add(name, mark, detail, critical=False):
        nonlocal crit
        checks.append(dict(check=name, mark=mark, detail=detail))
        crit |= critical and mark == NO

    close = np.asarray(snap["close"], float)
    good_px = len(close) >= brief["min_history"] and np.isfinite(close).all() and (close > 0).all()
    add("Price history", OK if good_px else NO,
        f"{len(close)} daily bars (need {brief['min_history']}), all positive" if good_px
        else f"{len(close)} bars or bad values", critical=True)
    spy = np.asarray(snap.get("spy_close") or [], float)
    add("SPY history", OK if len(spy) >= 200 else NO, f"{len(spy)} bars (need 200)", critical=True)
    last = dt.date.fromisoformat(snap["dates"][-1])
    gap = (today - last).days
    state = "market OPEN" if market_is_open(now) else "market CLOSED - quotes are the last session's"
    add("Freshness", OK if gap <= brief["max_stale_days"] else NO,
        f"last bar {last} ({gap} days old), {state}", critical=True)
    for fld, label in (("earnings", "next earnings date"), ("vix", "VIX")):
        v = snap.get(fld)
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            missing.append(label)
            add(f"Field: {label}", WARN, "missing - gates that need it score ⚠️, never guessed")
    if not good_px:
        return dict(status="FAIL", checks=checks, missing=missing, expiries={})

    spot, r, q = float(close[-1]), float(snap["r"]), float(snap["q"])
    lo_b, hi_b = brief["iv_band"]
    usable = {}
    for exp, rows in snap["expiries"].items():
        dte = (dt.date.fromisoformat(exp) - today).days
        if dte <= 0:
            add(f"Expiry {exp}", NO, "in the past - skipped")
            continue
        T = dte / 365.0
        fwd = spot * math.exp((r - q) * T)
        recs = [dict(rw) for rw in rows]
        no_quote = 0
        for rw in recs:
            rw["flags"] = []
            b, a = rw["bid"], rw["ask"]
            if b is None or a is None or a <= 0 or b < 0:
                rw["flags"].append("no live quote")
                no_quote += 1
            elif a < b:
                rw["flags"].append("bid > ask")
            rw["mid"] = 0.5 * (b + a) if not rw["flags"] else float("nan")
            rw["spread_pct"] = (a - b) / rw["mid"] if not rw["flags"] and rw["mid"] > 0 else float("nan")
        live = [rw for rw in recs if not rw["flags"]]
        if live:
            iv = iv_vec([rw["mid"] for rw in live], spot, np.array([rw["strike"] for rw in live]), T, r, q,
                        np.array([rw["kind"] == "call" for rw in live]))
            for rw, v in zip(live, iv):
                rw["iv"] = float(v)
                if not np.isfinite(v):
                    rw["flags"].append("price outside no-arbitrage bounds")
        for kind in ("call", "put"):  # real arbitrage only: you could buy one strike and sell its neighbour for free money
            side = sorted([rw for rw in recs if rw["kind"] == kind and not rw["flags"]], key=lambda x: x["strike"])
            prev = None
            for rw in side:
                if prev is not None:
                    broken = rw["bid"] > prev["ask"] + 0.01 if kind == "call" else prev["bid"] > rw["ask"] + 0.01
                    if broken:
                        rw["flags"].append(f"quote crosses the {prev['strike']:g} strike (arbitrage = bad print)")
                        continue
                prev = rw
        clean = [rw for rw in recs if not rw["flags"]]
        atm = sorted(clean, key=lambda x: abs(x["strike"] - fwd))[:4]
        atm_iv = float(np.mean([x["iv"] for x in atm])) if atm else float("nan")
        for rw in clean:  # only judge the near-the-money rows the bot can use; wings legitimately skew
            if abs(rw["strike"] / spot - 1) > brief["moneyness"]:
                continue
            if np.isfinite(atm_iv) and not (lo_b * atm_iv <= rw["iv"] <= hi_b * atm_iv):
                rw["flags"].append(f"IV {pct(rw['iv'])} outside {lo_b}-{hi_b}x ATM {pct(atm_iv)}")
        clean = [rw for rw in recs if not rw["flags"]]
        recheck = [rw for rw in recs if rw["flags"] and rw["flags"] != ["no live quote"]]
        par_txt, par_mark = "no matched call/put pair", WARN
        pairs = {}
        for rw in clean:
            pairs.setdefault(rw["strike"], {})[rw["kind"]] = rw
        both = [k for k, v in pairs.items() if len(v) == 2]
        if both:
            k0 = min(both, key=lambda k: abs(k - fwd))
            implied = (pairs[k0]["call"]["mid"] - pairs[k0]["put"]["mid"] + k0 * math.exp(-r * T)) * math.exp(q * T)
            dev = abs(implied / spot - 1)
            par_mark = OK if dev <= brief["parity_warn"] else (WARN if dev <= brief["parity_fail"] else NO)
            par_txt = f"parity-implied price {implied:.2f} vs last {spot:.2f} ({pct(dev, 2)} apart)"
        near = [rw for rw in clean if abs(rw["strike"] / spot - 1) <= brief["moneyness"]]
        ok_exp = len(near) >= 4 and par_mark != NO
        add(f"Chain {exp} ({dte}d)", OK if ok_exp and not recheck else (WARN if ok_exp else NO),
            f"{len(clean)}/{len(recs)} rows clean, {no_quote} without a live quote, "
            f"{len(recheck)} need re-check; {par_txt}")
        if ok_exp:
            usable[exp] = dict(dte=dte, T=T, fwd=fwd, atm_iv=atm_iv, clean=clean,
                               recheck=[(rw["kind"], rw["strike"], "; ".join(rw["flags"])) for rw in recheck])
    if not usable:
        add("Usable option chain", NO, "no expiry has 4+ clean near-the-money rows "
            "(weekend/holiday feeds often show zero bids - rerun in market hours)", critical=True)
    return dict(status="FAIL" if crit else "PASS", checks=checks, missing=missing, expiries=usable)


# ============================================================================
# 3. SCAN - market's distribution vs ours
# ============================================================================
def scan(snap, ver, brief, shash):
    close = np.asarray(snap["close"], float)
    spot, lr = float(close[-1]), np.diff(np.log(close))
    sma50, r, q = float(close[-50:].mean()), float(snap["r"]), float(snap["q"])
    sums, cands = [], []
    for exp, e in ver["expiries"].items():
        T, dte, atm_iv = e["T"], e["dte"], e["atm_iv"]
        fc, info = forecast_vol(lr, dte * 252 / 365, atm_iv, brief)
        seed = seed_for(shash, exp, "fourier")
        x = forecast_samples(lr, fc, T, r, q, brief["n_paths_fourier"], np.random.default_rng(seed))
        a, b = sample_bounds(x)
        A = coeffs_from_samples(x, a, b, brief["n_terms"])
        aL, bL = lognormal_bounds(r, q, fc, T)
        AL = coeffs_from_cf(lambda u: lognormal_cf(u, r, q, fc, T), aL, bL, 256)
        model_err = abs(float(cos_price_vec(AL, aL, bL, spot, spot, T, r, True)[0]) - bs_price(spot, spot, T, r, q, fc, "call"))
        st = dist_stats(x)
        mkt_sd = atm_iv * math.sqrt(T)
        sums.append(dict(expiry=exp, dte=dte, atm_iv=atm_iv, our_vol=fc, hist_blend=info["hist_blend"],
                         mkt_move=spot * mkt_sd, our_move=spot * st["sd"], skew=st["skew"],
                         ex_kurt=st["ex_kurt"], p_beyond=float(np.mean(np.abs(x - x.mean()) > mkt_sd)),
                         model_err=model_err, fourier_seed=seed))
        rows = [rw for rw in e["clean"] if abs(rw["strike"] / spot - 1) <= brief["moneyness"]]
        if not rows:
            continue
        K = np.array([rw["strike"] for rw in rows])
        isc = np.array([rw["kind"] == "call" for rw in rows])
        iv = np.array([rw["iv"] for rw in rows])
        dl = delta_vec(spot, K, T, r, q, iv, isc)
        keep = (np.abs(dl) >= brief["delta_min"]) & (np.abs(dl) <= brief["delta_max"])
        if not keep.any():
            continue
        rows = [rw for rw, k in zip(rows, keep) if k]
        K, isc, iv, dl = K[keep], isc[keep], iv[keep], dl[keep]
        fair = cos_price_vec(A, a, b, spot, K, T, r, isc)
        xs, lk = np.sort(x), np.log(K / spot)
        above = 1.0 - np.searchsorted(xs, lk, side="right") / len(xs)
        p_ours = np.where(isc, above, 1.0 - above)
        _, d2, _ = _d12(spot, K, T, r, q, iv)
        p_mkt = np.where(isc, ndtr(d2), ndtr(-d2))
        for i, rw in enumerate(rows):
            ask = rw["ask"]
            edge = (fair[i] - ask) / ask
            oi = rw["oi"]
            g = dict(
                LIQUIDITY=None if oi is None else bool(oi >= brief["min_oi"] and rw["spread_pct"] <= brief["max_spread_pct"]),
                MODEL=bool(model_err < 1e-6),
                TREND=bool(spot > sma50) if isc[i] else bool(spot < sma50),
                VOL_EDGE=bool((fc - iv[i]) * 100 >= brief["vol_edge_pts"]),
                PRICE_EDGE=bool(edge >= brief["price_edge_pct"]))
            cands.append(dict(expiry=exp, dte=dte, kind=rw["kind"], strike=float(K[i]), bid=rw["bid"], ask=ask,
                              mid=rw["mid"], oi=oi, spread_pct=rw["spread_pct"], iv=float(iv[i]), our_vol=fc,
                              delta=float(dl[i]), fair=float(fair[i]), edge_pct=float(edge),
                              p_itm_ours=float(p_ours[i]), p_itm_mkt=float(p_mkt[i]), **g,
                              gates_passed=sum(bool(v) for v in g.values()),
                              verdict="PASS" if all(v is True for v in g.values()) else "FAIL"))
    return sums, cands


# ============================================================================
# 4. PAPER - exit plan on simulated paths
# ============================================================================
def paper_trade(S0, K, kind, dte, r, q, iv, entry, spread_pct, stop_dist, rel, brief, iv_shift=0.0, crush_day=None):
    """Stock stop, scale out in thirds at the targets, time stop at half the window.
    Buy at the ask, sell at model value minus half the spread. P&L per contract ($)."""
    n_paths, n_days = rel.shape
    hold = max(1, min(n_days, int(round(n_days / 2))))
    hs = 0.5 * spread_pct if np.isfinite(spread_pct) else 0.0
    is_call = kind == "call"
    stop = S0 - stop_dist if is_call else S0 + stop_dist
    tg = brief["targets"]
    nt = len(tg)
    open_f, pnl = np.ones(n_paths), np.zeros(n_paths)
    stopped, hit = np.zeros(n_paths, bool), np.zeros((n_paths, nt), bool)
    closed = np.full(n_paths, hold, float)
    for k in range(1, hold + 1):
        S = S0 * rel[:, k - 1]
        T = max((dte - k * 365.0 / 252.0) / 365.0, 1.0 / 365.0)
        vol = iv + iv_shift * k / hold
        if crush_day is not None and k >= crush_day:
            vol -= brief["earnings_crush_pts"] / 100.0
        sell = bs_vec(S, K, T, r, q, max(vol, 0.05), is_call) * (1.0 - hs)
        was = open_f > 1e-9
        st = was & ((S <= stop) if is_call else (S >= stop))
        pnl[st] += open_f[st] * (sell[st] - entry)
        open_f[st] = 0.0
        stopped |= st
        for j, m in enumerate(tg):
            h = (open_f > 1e-9) & ~hit[:, j] & (sell >= m * entry)
            pnl[h] += (1.0 / nt) * (sell[h] - entry)
            open_f[h] -= 1.0 / nt
            hit[h, j] = True
        open_f[open_f < 1e-9] = 0.0
        closed[was & (open_f == 0.0)] = k
        if not (open_f > 0).any():
            break
    rest = open_f > 0
    pnl[rest] += open_f[rest] * (sell[rest] - entry)
    reason = np.where(stopped, "stop", np.where(hit.all(axis=1), "targets", "time"))
    return dict(pnl=pnl * 100.0, reason=reason, hold=hold, days=closed)


def summarize(res):
    p = res["pnl"]
    return dict(win=float(np.mean(p > 0)), avg=float(np.mean(p)), median=float(np.median(p)),
                p1=float(np.percentile(p, 1)), p5=float(np.percentile(p, 5)), p95=float(np.percentile(p, 95)),
                stop=float(np.mean(res["reason"] == "stop")), targets=float(np.mean(res["reason"] == "targets")),
                time=float(np.mean(res["reason"] == "time")), avg_days=float(np.mean(res["days"])), hold=res["hold"])


def pick(cands, kind):
    """Best contract to buy: liquid, then ITM-style delta, then most gates, then edge.
    NaN-safe (the old version could rank NaN edges unpredictably)."""
    sub = [c for c in cands if c["kind"] == kind]
    if not sub:
        return None
    key = lambda c: (c["LIQUIDITY"] is True, 0.60 <= abs(c["delta"]) <= 0.80, c["gates_passed"],
                     c["edge_pct"] if np.isfinite(c["edge_pct"]) else -1e9, -c["strike"] if kind == "call" else c["strike"])
    return max(sub, key=key)


def context(snap):
    c, h, l = (np.asarray(snap[k], float) for k in ("close", "high", "low"))
    v = np.asarray(snap["volume"], float)
    spy = np.asarray(snap["spy_close"], float)
    return dict(spot=float(c[-1]), sma50=float(c[-50:].mean()), rsi=rsi(c), atr=atr(h, l, c),
                vol_ratio=float(v[-1] / v[-51:-1].mean()) if v[-51:-1].mean() > 0 else float("nan"),
                lr=np.diff(np.log(c)), r=float(snap["r"]), q=float(snap["q"]),
                earnings=dt.date.fromisoformat(snap["earnings"]) if snap.get("earnings") else None,
                exdiv=dt.date.fromisoformat(snap["exdiv"]) if snap.get("exdiv") else None,
                mkt=dict(spy=float(spy[-1]), sma50=float(spy[-50:].mean()), sma200=float(spy[-200:].mean()),
                         vix=float(snap["vix"]) if snap.get("vix") is not None else float("nan")))


def paper_side(kind, cand, ctx, brief, shash, today, path_cache):
    dte = cand["dte"]
    n_days = max(2, int(round(dte * 252 / 365)))
    key = (cand["expiry"], round(cand["our_vol"], 10))
    if key not in path_cache:  # one simulation per expiry, shared by the call and the put
        path_cache[key] = simulate_paths(ctx["lr"], cand["our_vol"], n_days, ctx["r"], ctx["q"],
                                         brief["n_paths_paper"], np.random.default_rng(seed_for(shash, cand["expiry"], "paper")))
    paths = path_cache[key]
    stop_dist = brief["stop_atr"] * ctx["atr"]
    args = (ctx["spot"], cand["strike"], kind, dte, ctx["r"], ctx["q"], cand["iv"], cand["ask"],
            cand["spread_pct"], stop_dist, paths, brief)
    hold = max(1, min(n_days, int(round(n_days / 2))))
    crush = None
    if ctx["earnings"] and today < ctx["earnings"] <= dt.date.fromisoformat(cand["expiry"]):
        cd = int(np.busday_count(today, ctx["earnings"])) + 1
        crush = cd if cd <= hold else None
    base = summarize(paper_trade(*args, crush_day=crush))
    iv_dn = summarize(paper_trade(*args, iv_shift=-0.05, crush_day=crush))
    iv_up = summarize(paper_trade(*args, iv_shift=+0.05, crush_day=crush))
    stress = max(-base["p1"], 1.0)
    budget = brief["account"] * brief["risk_pct"]
    contracts = int(budget // stress)
    return dict(kind=kind, cand=cand, base=base, iv_dn=iv_dn, iv_up=iv_up, crush_day=crush,
                stress=stress, budget=budget, contracts=contracts, premium=cand["ask"] * 100,
                stop_level=ctx["spot"] - stop_dist if kind == "call" else ctx["spot"] + stop_dist,
                hold=hold, paths_key=key)


# ============================================================================
# 6. VERDICT - 10-gate checklist, every gate carries its source
# ============================================================================
def G(mark, note, src, manual=False):
    return dict(mark=mark, note=note, src=src, manual=manual)


def score(kind, t, ctx, brief, missing, confirmed):
    c, b, m = t["cand"], t["base"], ctx["mkt"]
    g = {0: G(OK, f"stop {t['stop_level']:.2f} on the stock, targets +25/+50/+100%, time stop day {t['hold']}", "calc:plan")}
    up = m["spy"] > m["sma50"] and m["spy"] > m["sma200"]
    dn = m["spy"] < m["sma50"]
    fits = (kind == "call" and up) or (kind == "put" and dn)
    fights = (kind == "call" and dn) or (kind == "put" and up)
    mtxt = f"SPY {m['spy']:.2f} vs 50d {m['sma50']:.2f}/200d {m['sma200']:.2f}, VIX {m['vix']:.1f}"
    g[1] = (G(NO, "trade fights the market: " + mtxt, "snapshot:spy_close") if fights else
            G(WARN, "direction fits; internals (TICK/ADD) need a manual check: " + mtxt, "snapshot:spy_close", True) if fits else
            G(WARN, "market mixed: " + mtxt, "snapshot:spy_close"))
    liq_txt = f"OI {c['oi']}, spread {pct(c['spread_pct'])} of mid"
    g[2] = (G(WARN, "open interest missing from the feed", f"snapshot:chain[{c['expiry']}]") if c["LIQUIDITY"] is None else
            G(NO, "thin options: " + liq_txt, f"snapshot:chain[{c['expiry']}]") if not c["LIQUIDITY"] else
            G(WARN, "liquid (" + liq_txt + "); CANSLIM leadership needs a manual check", f"snapshot:chain[{c['expiry']}]", True))
    ok3 = (ctx["spot"] > ctx["sma50"] and ctx["rsi"] > 50) if kind == "call" else (ctx["spot"] < ctx["sma50"] and ctx["rsi"] < 50)
    s3 = f"spot {ctx['spot']:.2f} vs 50d {ctx['sma50']:.2f}, RSI {ctx['rsi']:.0f}, volume {ctx['vol_ratio']:.1f}x avg"
    g[3] = (G(WARN, "trend + RSI agree (" + s3 + "); breakout/3-time-frame need a manual check", "calc:sma50,rsi14,volume", True)
            if ok3 else G(NO, "trend/RSI against the trade: " + s3, "calc:sma50,rsi14"))
    edge_txt = f"our vol {pct(c['our_vol'])} vs IV {pct(c['iv'])}, fair {c['fair']:.2f} vs ask {c['ask']:.2f} ({pct(c['edge_pct'])})"
    if not (c["VOL_EDGE"] and c["PRICE_EDGE"]):
        g[4] = G(NO, "no edge: " + edge_txt, "calc:forecast_vol,fourier_fair")
    elif "next earnings date" in missing:
        g[4] = G(WARN, "edge found but earnings date missing: " + edge_txt, "calc:forecast_vol,fourier_fair")
    elif t["crush_day"] or (ctx["earnings"] and ctx["today"] <= ctx["earnings"] <= dt.date.fromisoformat(c["expiry"])):
        g[4] = G(WARN, f"edge found but earnings {ctx['earnings']} fall before expiry (crush modelled): " + edge_txt, "calc:fourier_fair")
    else:
        g[4] = G(OK, edge_txt, "calc:forecast_vol,fourier_fair")
    d = abs(c["delta"])
    g[5] = (G(OK, f"ITM-style delta {d:.2f} with IV not rich", "calc:bs_delta") if 0.60 <= d <= 0.80 and c["iv"] <= c["our_vol"] else
            G(WARN, f"delta {d:.2f}, IV {pct(c['iv'])} vs ours {pct(c['our_vol'])}: checklist prefers a debit vertical here", "calc:bs_delta"))
    exd = ctx.get("exdiv")
    if kind == "call" and exd and ctx["today"] <= exd <= dt.date.fromisoformat(c["expiry"]) and c["strike"] < ctx["spot"]:
        extrinsic = c["mid"] - (ctx["spot"] - c["strike"])
        div = ctx["q"] * ctx["spot"] / 4
        if extrinsic < div:
            last = np.busday_offset(exd, -1, roll="backward")
            g[5] = G(WARN, f"ex-dividend {exd}: time value {extrinsic:.2f} < dividend ~{div:.2f}, early-exercise risk; "
                     f"last day to exercise {last} (T+1)", "snapshot:exdiv + calc")
    g[6] = (G(OK, f"fair {c['fair']:.2f} > ask {c['ask']:.2f}, spread {pct(c['spread_pct'])}", "calc:fourier_fair + chain")
            if np.isfinite(c["spread_pct"]) and c["spread_pct"] <= brief["max_spread_pct"] and c["fair"] > c["ask"]
            else G(NO, f"would overpay or spread too wide (fair {c['fair']:.2f}, ask {c['ask']:.2f}, spread {pct(c['spread_pct'])})", "calc:fourier_fair + chain"))
    size_txt = f"{t['contracts']} contract(s): stress loss {money(-t['stress'])}/contract vs budget {D}{t['budget']:,.0f}"
    if t["contracts"] < 1:
        g[7] = G(NO, size_txt, "calc:paper p1 loss")
    else:
        extra = "; 1-2 contracts can't scale out in thirds" if t["contracts"] < 3 else ""
        if t["premium"] > t["budget"]:
            extra += f"; a gap through the stop could lose the full {D}{t['premium']:,.0f} premium"
        g[7] = G(OK, size_txt + extra, "calc:paper p1 loss")
    ok8 = b["avg"] > 0 and b["win"] >= brief["min_pop"] and t["iv_dn"]["avg"] > 0
    g[8] = G(OK if ok8 else NO, f"win {b['win']:.0%}, avg {money(b['avg'])}, IV-5pts avg {money(t['iv_dn']['avg'])}", "calc:paper_trade")
    g[9] = G(OK, "logged to the hash-chained journal", "file:journal.jsonl")
    for k in confirmed:
        if k in g and g[k]["manual"] and g[k]["mark"] == WARN:
            g[k] = G(OK, g[k]["note"].split(";")[0] + " - confirmed by Aaron", "Aaron (--confirm)")
    marks = [x["mark"] for x in g.values()]
    return g, ("NO TRADE" if NO in marks else "WAIT" if WARN in marks else "TRADE")


# ============================================================================
# 5. AUDIT - independent recompute (scalar formulas, plain Monte Carlo, raw data)
# ============================================================================
def audit(snap, ver, sums, cands, tests, gates, verdicts, ctx, brief, shash):
    out = []

    def chk(name, ok, detail):
        out.append(dict(check=name, ok=bool(ok), detail=detail))

    close = np.asarray(snap["close"], float)
    spot, r, q = float(close[-1]), float(snap["r"]), float(snap["q"])
    chk("Spot matches raw data", abs(ctx["spot"] - spot) < 1e-9, f"{spot:.2f}")
    chk("50-day average recomputed", abs(ctx["sma50"] - close[-50:].mean()) < 1e-9, f"{close[-50:].mean():.2f}")
    by_exp = {s["expiry"]: s for s in sums}
    for kind, t in tests.items():
        c = t["cand"]
        raw = [rw for rw in snap["expiries"][c["expiry"]] if rw["kind"] == kind and rw["strike"] == c["strike"]]
        chk(f"{kind}: quote traced to snapshot", len(raw) == 1 and raw[0]["ask"] == c["ask"] and raw[0]["bid"] == c["bid"],
            f"{c['expiry']} {c['strike']:g} bid/ask {c['bid']}/{c['ask']}")
        mid = 0.5 * (c["bid"] + c["ask"])
        chk(f"{kind}: spread % recomputed", abs((c["ask"] - c["bid"]) / mid - c["spread_pct"]) < 1e-9, pct(c["spread_pct"]))
        T = c["dte"] / 365.0
        rt = bs_price(spot, c["strike"], T, r, q, c["iv"], kind)
        chk(f"{kind}: IV reprices the mid", abs(rt - mid) <= 0.005 * mid + 1e-4, f"BS@IV {rt:.4f} vs mid {mid:.4f}")
        chk(f"{kind}: delta recomputed", abs(bs_delta(spot, c["strike"], T, r, q, c["iv"], kind) - c["delta"]) < 1e-6, f"{c['delta']:.3f}")
        s = by_exp[c["expiry"]]
        x = forecast_samples(np.diff(np.log(close)), c["our_vol"], T, r, q, brief["n_paths_fourier"],
                             np.random.default_rng(s["fourier_seed"]))
        pay = np.maximum(spot * np.exp(x) - c["strike"], 0) if kind == "call" else np.maximum(c["strike"] - spot * np.exp(x), 0)
        mc = math.exp(-r * T) * pay.mean()
        se = math.exp(-r * T) * pay.std() / math.sqrt(len(x))
        chk(f"{kind}: Fourier fair = plain Monte Carlo", abs(mc - c["fair"]) <= max(0.02 * mc, 4 * se, 0.005),
            f"Fourier {c['fair']:.4f} vs MC {mc:.4f}")
        chk(f"{kind}: sizing arithmetic", t["contracts"] == int(t["budget"] // t["stress"]),
            f"floor({t['budget']:.0f} / {t['stress']:.0f}) = {t['contracts']}")
        trend = spot > close[-50:].mean() if kind == "call" else spot < close[-50:].mean()
        chk(f"{kind}: trend gate follows the rule", c["TREND"] == trend, f"TREND={c['TREND']}")
        g = gates[kind]
        chk(f"{kind}: every gate has a source", all(x_["src"] for x_ in g.values()) and len(g) == 10, "10 gates sourced")
        marks = [x_["mark"] for x_ in g.values()]
        replay = "NO TRADE" if NO in marks else "WAIT" if WARN in marks else "TRADE"
        chk(f"{kind}: verdict replays from gates", replay == verdicts[kind], f"{replay}")
        chk(f"{kind}: missing data never scored ❌", not any(x_["mark"] == NO and "missing" in x_["note"] for x_ in g.values()), "ok")
    return dict(status="PASS" if all(x["ok"] for x in out) else "FAIL", checks=out)


# ============================================================================
# 7. LOG - journal + consistency check
# ============================================================================
def journal(record):
    path = f"{OUT}/journal.jsonl"
    prev = "0" * 64
    if os.path.exists(path):
        with open(path) as f:
            lines = f.read().strip().splitlines()
        if lines:
            prev = json.loads(lines[-1])["hash"]
    h = hashlib.sha256((prev + json.dumps(record, sort_keys=True, default=str)).encode()).hexdigest()
    with open(path, "a") as f:
        f.write(json.dumps(dict(record, prev=prev, hash=h), default=str) + "\n")
    return h


def consistency(ticker, shash, bhash, verdicts):
    path = f"{OUT}/runs.jsonl"
    prior = []
    if os.path.exists(path):
        with open(path) as f:
            prior = [json.loads(x) for x in f if x.strip()]
    same = [p for p in prior if p["snapshot"] == shash and p["brief"] == bhash]
    with open(path, "a") as f:
        f.write(json.dumps(dict(time=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), ticker=ticker,
                                snapshot=shash, brief=bhash, verdicts=verdicts)) + "\n")
    if not same:
        return OK, "first run on this exact data + rules"
    if all(p["verdicts"] == verdicts for p in same):
        return OK, f"matches {len(same)} earlier run(s) on the same data"
    return NO, "MISMATCH: same data + rules gave a different verdict before - investigate"


# ============================================================================
# Pipeline
# ============================================================================
def run_ticker(tk, provider, brief, bhash, today, confirmed, snap=None, save=True):
    times, rep = {}, dict(ticker=tk)
    t0 = time.time()
    if snap is None:
        snap = provider.snapshot(tk, brief, today)
    snap["fetched_utc"] = snap.get("fetched_utc") or dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    times["collect"] = time.time() - t0
    t0 = time.time()
    ver = verify(snap, brief, today)
    # one re-fetch for rows flagged re-check (live data only); still bad = excluded, never guessed
    if provider is not None and any(e["recheck"] for e in ver["expiries"].values()):
        for exp, e in ver["expiries"].items():
            if e["recheck"]:
                try:
                    snap["expiries"][exp] = provider.chain(tk, exp)
                except Exception:
                    pass
        ver = verify(snap, brief, today)
        ver["refetched"] = True
    times["verify"] = time.time() - t0
    shash = snapshot_hash(snap)
    rep.update(snap=snap, shash=shash, ver=ver, snap_path=save_snapshot(snap) if save else "(not saved)")
    if ver["status"] != "PASS":
        rep.update(verdicts=dict(call="WAIT", put="WAIT"), times=times, stopped="DATA: FAIL")
        return rep
    t0 = time.time()
    sums, cands = scan(snap, ver, brief, shash)
    times["scan"] = time.time() - t0
    rep.update(sums=sums, cands=cands)
    t0 = time.time()
    ctx, tests, gates, verdicts, cache = context(snap), {}, {}, {}, {}
    ctx["today"] = today
    for kind in ("call", "put"):
        c = pick(cands, kind)
        if c is None:
            verdicts[kind] = "NO TRADE"
            continue
        tests[kind] = paper_side(kind, c, ctx, brief, shash, today, cache)
        gates[kind], verdicts[kind] = score(kind, tests[kind], ctx, brief, ver["missing"], confirmed)
    times["paper"] = time.time() - t0
    t0 = time.time()
    aud = audit(snap, ver, sums, cands, tests, gates, verdicts, ctx, brief, shash)
    times["audit"] = time.time() - t0
    if aud["status"] != "PASS":
        verdicts = {k: ("WAIT" if v == "TRADE" else v) for k, v in verdicts.items()}
    rep.update(ctx=ctx, tests=tests, gates=gates, verdicts=verdicts, audit=aud, times=times)
    return rep


def print_report(rep, brief, bhash):
    tk, ver = rep["ticker"], rep["ver"]
    print("\n" + "=" * 82)
    print(f"{tk} | snapshot {rep['shash'][:10]} ({rep['snap']['provider']}) | rules {bhash[:10]} | {rep['snap_path']}")
    print("=" * 82)
    print(f"[A] DATA CHECK{' (re-fetched flagged rows once)' if ver.get('refetched') else ''}")
    for c in ver["checks"]:
        print(f"   {c['mark']} {c['check']:<26} {c['detail']}")
    exc = [(exp, k_, s_, w_) for exp, e in ver["expiries"].items() for k_, s_, w_ in e["recheck"]]
    for exp, kind, k, why in exc[:8]:
        print(f"      excluded {exp} {kind} {k:g}: {why}")
    if len(exc) > 8:
        print(f"      ... +{len(exc) - 8} more excluded rows (listed in the snapshot report)")
    print(f"   DATA: {ver['status']}")
    if rep.get("stopped"):
        print(f"   Pipeline stopped before analysis. Verdict: WAIT (data). Missing: {', '.join(ver['missing']) or 'see checks'}")
        return
    print("[B] DISTRIBUTIONS: market (BS IV) vs ours (Fourier)        source: calc on snapshot")
    for s in rep["sums"]:
        print(f"   {s['expiry']} ({s['dte']:>2}d) IV {pct(s['atm_iv']):>6} vs ours {pct(s['our_vol']):>6} | "
              f"move ±{s['mkt_move']:.2f} vs ±{s['our_move']:.2f} | skew {s['skew']:+.2f} kurt {s['ex_kurt']:+.2f} | "
              f"P(>1 mkt SD) {pct(s['p_beyond'])} vs 31.7%")
    df = pd.DataFrame(rep["cands"])
    print(f"[C] SCAN: {len(df)} contracts in the strike/delta window")
    if len(df):
        print("   " + "  ".join(f"{g}:{int((df[g] == True).sum())}" for g in SCAN_GATES) +
              f"  ALL:{int((df.verdict == 'PASS').sum())}")
    print("[D] TRADE CONSENSUS CHECKLIST")
    tests, gates = rep["tests"], rep["gates"]
    print(f"   {'Gate':<22} {'CALL':^6} {'PUT':^6}")
    for i, name in enumerate(GATES):
        cm = gates.get("call", {}).get(i, {}).get("mark", "-")
        pm = gates.get("put", {}).get(i, {}).get("mark", "-")
        print(f"   {i} {name:<20} {cm:^6} {pm:^6}")
    print(f"   {'VERDICT':<22} {rep['verdicts']['call']:^6} {rep['verdicts']['put']:^6}")
    for kind in ("call", "put"):
        if kind not in tests:
            print(f"\n   BUY {kind.upper()}: no clean contract in the window")
            continue
        t, c, b = tests[kind], tests[kind]["cand"], tests[kind]["base"]
        print(f"\n   BUY {kind.upper()} {c['expiry']} {D}{c['strike']:g}  bid/ask {c['bid']:.2f}/{c['ask']:.2f} "
              f"OI {c['oi']}  [snapshot:chain[{c['expiry']}]]")
        print(f"     IV {pct(c['iv'])} vs ours {pct(c['our_vol'])}, delta {abs(c['delta']):.2f}, fair {c['fair']:.2f} "
              f"(edge {pct(c['edge_pct'])}), P(ITM) ours {pct(c['p_itm_ours'])} vs mkt {pct(c['p_itm_mkt'])}  [calc]")
        print(f"     paper: win {b['win']:.0%}, avg {money(b['avg'])}, worst 1% {money(b['p1'])}, best 5% {money(b['p95'])}; "
              f"exits stop {b['stop']:.0%} / targets {b['targets']:.0%} / time {b['time']:.0%}  [calc:paper_trade]")
        print(f"     IV stress avg: same {money(b['avg'])} | -5 pts {money(t['iv_dn']['avg'])} | +5 pts {money(t['iv_up']['avg'])}"
              + (f" | earnings crush -{brief['earnings_crush_pts']:.0f} pts on day {t['crush_day']} included" if t["crush_day"] else ""))
        for i, g in gates[kind].items():
            if g["mark"] != OK:
                print(f"     G{i} {g['mark']} {g['note']}  [{g['src']}]")
    a = rep["audit"]
    bad = [c for c in a["checks"] if not c["ok"]]
    print(f"\n[E] AUDIT: {len(a['checks']) - len(bad)}/{len(a['checks'])} independent checks agree -> AUDIT: {a['status']}")
    for c in bad:
        print(f"   {NO} {c['check']}: {c['detail']}")
    print(f"[F] CONSISTENCY: {rep['consistency'][0]} {rep['consistency'][1]}")
    print("[G] TIMINGS: " + "  ".join(f"{k} {v:.1f}s" for k, v in rep["times"].items()))


def run_selftests():
    res = []

    def check(name, ok, detail):
        res.append(dict(test=name, result="PASS" if ok else "FAIL", detail=detail))

    S0, r, T, sig = 100.0, 0.10, 1.0, 0.25
    a, b = lognormal_bounds(r, 0.0, sig, T)
    A = coeffs_from_cf(lambda u: lognormal_cf(u, r, 0.0, sig, T), a, b, 256)
    Ks = np.array([90.0, 100.0, 110.0])
    err = float(np.max(np.abs(cos_price_vec(A, a, b, S0, Ks, T, r, False) - [bs_price(S0, k, T, r, 0, sig, "put") for k in Ks])))
    check("Fourier = Black-Scholes (paper's put test)", err < 1e-8, f"max error {err:.1e}")
    q = 0.015
    a, b = lognormal_bounds(r, q, sig, T)
    A = coeffs_from_cf(lambda u: lognormal_cf(u, r, q, sig, T), a, b, 256)
    c_, p_ = cos_price_vec(A, a, b, S0, [105.0, 105.0], T, r, [True, False])
    par = abs(c_ - p_ - (S0 * math.exp(-q * T) - 105 * math.exp(-r * T)))
    errc = abs(c_ - bs_price(S0, 105, T, r, q, sig, "call"))
    check("Calls with dividends + put-call parity", errc < 1e-8 and par < 1e-8, f"call {errc:.1e}, parity {par:.1e}")
    Kv = np.array([100.0, 120, 140, 100, 120, 140])
    cv = np.array([True] * 3 + [False] * 3)
    pr = bs_vec(120, Kv, 0.2, 0.04, 0.01, 0.37, cv)
    e3 = float(np.max(np.abs(iv_vec(pr, 120, Kv, 0.2, 0.04, 0.01, cv) - 0.37)))
    e3b = float(np.max(np.abs(pr - [bs_price(120, k, 0.2, 0.04, 0.01, 0.37, "call" if c else "put") for k, c in zip(Kv, cv)])))
    check("Vector IV solver round trip + matches scalar BS", e3 < 1e-6 and e3b < 1e-10, f"IV {e3:.1e}, price {e3b:.1e}")
    rng = np.random.default_rng(1)
    y = (r - 0.5 * sig ** 2) * T + sig * math.sqrt(T) * rng.standard_normal(50000)
    a, b = sample_bounds(y)
    A = coeffs_from_samples(y, a, b, 256)
    fo = cos_price_vec(A, a, b, S0, Ks, T, r, False)
    gaps = [abs(fo[i] - math.exp(-r * T) * np.maximum(k - S0 * np.exp(y), 0).mean()) / max(fo[i], .01) for i, k in enumerate(Ks)]
    check("Fourier-from-samples = Monte Carlo", max(gaps) < 0.01, f"max gap {max(gaps):.2%}")
    lr = np.random.default_rng(2).standard_t(4, size=500) * 0.02
    x = forecast_samples(lr, 0.40, 30 / 365, 0.04, 0.01, 20000, np.random.default_rng(3))
    mart = abs(float(np.mean(np.exp(x))) - math.exp(0.03 * 30 / 365))
    check("Forecast centred on forward at target vol", mart < 1e-9 and abs(np.std(x) - 0.4 * math.sqrt(30 / 365)) < 1e-6, f"{mart:.1e}")
    a, b = sample_bounds(x)
    A = coeffs_from_samples(x, a, b, 256)
    cp = cos_price_vec(A, a, b, 100.0, np.linspace(85, 115, 13), 30 / 365, 0.04, True)
    check("Forecast prices arbitrage-free", bool(np.all(np.diff(cp) < 1e-9) and np.all(np.diff(cp, 2) > -1e-6)), "decreasing + convex")
    br, _ = lock_brief()
    paths = simulate_paths(np.random.default_rng(5).standard_normal(600) * 0.02, 0.35, 30, 0.04, 0.0, 40000, np.random.default_rng(6))
    fe = abs(float(paths[:, -1].mean()) - math.exp(0.04 * 30 / 252))
    check("Paths grow at the fair rate", fe < 2e-3, f"{fe:.1e}")
    entry = bs_price(100, 95, 42 / 365, 0.04, 0, 0.4, "call")
    up = np.exp(np.linspace(0.01, 0.30, 29))[None, :]
    dn = np.exp(np.linspace(-0.01, -0.30, 29))[None, :]
    ru = paper_trade(100, 95, "call", 42, 0.04, 0, 0.4, entry, 0.0, 4.5, up, br)
    rd = paper_trade(100, 95, "call", 42, 0.04, 0, 0.4, entry, 0.0, 4.5, dn, br)
    rf = paper_trade(100, 95, "call", 42, 0.04, 0, 0.4, entry, 0.0, 4.5, np.ones((1, 29)), br)
    pe = bs_price(100, 105, 42 / 365, 0.04, 0, 0.4, "put")
    rp = paper_trade(100, 105, "put", 42, 0.04, 0, 0.4, pe, 0.0, 4.5, dn, br)
    check("Exit plan: rally/drop/flat/put", ru["reason"][0] == "targets" and rd["reason"][0] == "stop" and
          rf["reason"][0] == "time" and rf["pnl"][0] < 0 and rp["reason"][0] == "targets",
          f"{ru['reason'][0]}/{rd['reason'][0]}/{rf['reason'][0]}/{rp['reason'][0]}")
    today = ny_now().date()
    sp = SyntheticProvider(today)
    snap = sp.snapshot("SELFTEST", br, today)
    v = verify(snap, br, today)
    caught = sum(len(e["recheck"]) for e in v["expiries"].values())
    first = next(iter(v["expiries"].values()), {"recheck": []})
    flags = " | ".join(w for _, _, w in first["recheck"])
    check("Verifier catches injected bad rows", "bid > ask" in flags and caught >= 2, f"{caught} rows excluded")
    snap2 = json.loads(json.dumps(snap))
    check("Snapshot hash survives save/load", snapshot_hash(snap) == snapshot_hash(snap2), snapshot_hash(snap)[:10])
    stale = dict(snap, dates=snap["dates"][:-1] + ["2020-01-02"])
    check("Verifier fails stale data", verify(stale, br, today)["status"] == "FAIL", "stale -> DATA: FAIL")
    bh = sha(dict(br))
    r1 = run_ticker("SELFTEST", None, br, bh, today, set(), snap=json.loads(json.dumps(snap)), save=False)
    r2 = run_ticker("SELFTEST", None, br, bh, today, set(), snap=json.loads(json.dumps(snap)), save=False)
    same = r1["verdicts"] == r2["verdicts"] and all(
        r1["tests"][k]["base"]["avg"] == r2["tests"][k]["base"]["avg"] for k in r1["tests"])
    check("Same data -> identical numbers and verdict", same, str(r1["verdicts"]))
    check("Auditor agrees on a clean run", r1.get("audit", {}).get("status") == "PASS",
          f"{sum(c['ok'] for c in r1.get('audit', {}).get('checks', []))}/{len(r1.get('audit', {}).get('checks', []))}")
    return pd.DataFrame(res)


def main(argv=None):
    ap = argparse.ArgumentParser(description="HUBB Trade Infrastructure v3")
    ap.add_argument("--tickers", default="", help="comma-separated (no stocks are saved in this notebook)")
    ap.add_argument("--synthetic", action="store_true", help="offline fake market for testing")
    ap.add_argument("--snapshot", default="", help="re-run saved snapshot file(s), comma-separated")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--account", type=float)
    ap.add_argument("--risk-pct", type=float)
    ap.add_argument("--min-oi", type=int)
    ap.add_argument("--max-spread-pct", type=float)
    ap.add_argument("--confirm", default="", help="gates Aaron checked by hand, e.g. 1,2,3")
    ap.add_argument("--debug", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tests = run_selftests()
    print("[0] CODE SELF-TESTS (bugs, not market conditions)")
    for t in tests.itertuples():
        print(f"   {OK if t.result == 'PASS' else NO} {t.test:<46} {t.detail}")
    if not (tests.result == "PASS").all():
        print("Self-tests failed: fix the code before trusting any output.")
        return 1
    print(f"   all {len(tests)} passed in {time.time() - t0:.1f}s")
    if a.selftest:
        return 0
    brief, bhash = lock_brief(account=a.account, risk_pct=a.risk_pct, min_oi=a.min_oi, max_spread_pct=a.max_spread_pct)
    with open(f"{OUT}/brief.json", "w") as f:
        json.dump(dict(brief, hash=bhash), f, indent=1)
    today = ny_now().date()
    confirmed = {int(x) for x in a.confirm.split(",") if x.strip().isdigit()}
    jobs = []
    if a.snapshot:
        for p in [x.strip() for x in a.snapshot.split(",") if x.strip()]:
            with open(p) as f:
                s = json.load(f)
            jobs.append((s["ticker"], s))
        today = dt.date.fromisoformat(jobs[0][1]["asof"])
        provider = None
    else:
        tickers = [x.strip().upper() for x in a.tickers.split(",") if x.strip()]
        if not tickers:
            ap.error("give --tickers, --synthetic --tickers, or --snapshot (no stocks are saved here)")
        provider = SyntheticProvider(today) if a.synthetic else YFinanceProvider()
        jobs = [(tk, None) for tk in tickers]
    print(f"\nRULES {bhash[:10]}: account {D}{brief['account']:,.0f}, risk {brief['risk_pct']:.0%}/trade, "
          f"OI >= {brief['min_oi']}, spread <= {brief['max_spread_pct']:.0%}, DTE {brief['dte_min']}-{brief['dte_max']} | "
          f"{today} | {'market OPEN' if market_is_open(ny_now()) else 'market CLOSED'}")
    summary = []
    for tk, snap in jobs:
        try:
            rep = run_ticker(tk, provider, brief, bhash, today, confirmed, snap=snap)
            rep["consistency"] = consistency(tk, rep["shash"], bhash, rep["verdicts"])
            print_report(rep, brief, bhash)
            if rep.get("stopped"):
                print(f"[F] CONSISTENCY: {rep['consistency'][0]} {rep['consistency'][1]}")
            for kind, v in rep["verdicts"].items():
                t = rep.get("tests", {}).get(kind)
                rec = dict(date=today, ticker=tk, side=kind, verdict=v, snapshot=rep["shash"][:16], rules=bhash[:16],
                           expiry=t["cand"]["expiry"] if t else None, strike=t["cand"]["strike"] if t else None,
                           ask=t["cand"]["ask"] if t else None, avg_paper=round(t["base"]["avg"], 2) if t else None,
                           audit=rep.get("audit", {}).get("status", "n/a"))
                rec["journal"] = journal(rec)[:12]
                summary.append(rec)
            if rep.get("cands"):
                pd.DataFrame(rep["cands"]).to_csv(f"{OUT}/{tk}_contracts.csv", index=False)
        except Exception as exc:
            print(f"\n{NO} {tk}: could not run - {type(exc).__name__}: {exc}")
            if a.debug:
                traceback.print_exc()
            summary.append(dict(ticker=tk, side="-", verdict=f"ERROR: {exc}"))
    print("\n" + "=" * 82 + "\nSUMMARY")
    for s in summary:
        print(f"   {s['ticker']:<9} {s['side']:<5} {s['verdict']:<9} "
              + (f"{s.get('expiry')} {D}{s.get('strike'):g} ask {s.get('ask')}  audit {s.get('audit')}" if s.get("expiry") else ""))
    print("\nASSUMPTIONS TO CONFIRM")
    print(f"   account {D}{brief['account']:,.0f} and risk {brief['risk_pct']:.0%} per trade "
          f"{'(placeholder - pass --account and --risk-pct)' if a.account is None else '(from you)'}")
    print("   manual gates: G1 market internals (TICK/ADD), G2 CANSLIM leadership, G3 breakout/volume/3 time frames "
          "-> check them, then rerun with --confirm 1,2,3")
    print("   option data comes from Yahoo (delayed); check the live bid/ask before any order")
    print(f"\nOutputs in {OUT}/ (snapshots, brief.json, journal.jsonl, runs.jsonl, *_contracts.csv). "
          f"Total {time.time() - t0:.1f}s.\nNever places trades. Educational tool, not financial advice.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

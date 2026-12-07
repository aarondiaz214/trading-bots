# =============================================================================
# HUBB Options Buy-Signal Bot  v4.0  -  Macro/News Brain + TA + Fourier Edge
# -----------------------------------------------------------------------------
# Every hour the US market is open (9:35, 10:35 ... 15:35 ET) the bot:
#   1. reads the macro backdrop (FRED) and the last 24h of market news
#   2. scores sectors and builds a fresh watchlist from that backdrop
#   3. runs technical analysis on the watchlist (daily + 60-minute)
#   4. scans option chains for contracts with a Fourier-vs-IV pricing edge
#   5. sends BUY CALL / BUY PUT alerts to HUBB's own Telegram bot, each with
#      a chart, a technical summary and a written thesis
# Tuned for a $500 account. Alert-only: it never places trades.
# No paper trading, no hypothetical P&L, no path simulations.
#
# Secrets (Colab "Secrets" panel or environment variables):
#   HUBB_BOT_TOKEN  - token of the HUBB Telegram bot (@hubb_options_scanner_aaron_bot)
#   HUBB_CHAT_ID    - chat / channel id for HUBB alerts (falls back to TELEGRAM_CHAT_ID)
#   HUBB_BOT_USERNAME - optional lock: alerts are sent only if the token belongs to this bot
#   FRED_API_KEY    - optional (falls back to FRED's public CSV download)
#   NEWSAPI_KEY     - optional (Google News RSS + GDELT work without a key)
# Alerts only ever go to HUBB_BOT_TOKEN - never to another strategy's bot.
# GitHub Actions: python bots/hubb/hubb_signal_bot.py --once | --force | --test
# =============================================================================
import argparse
import datetime as dt
import html
import io
import json
import logging
import math
import os
import re
import sys
import time
import xml.etree.ElementTree as XML
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

try:
    from scipy.special import ndtr
except ImportError:  # pragma: no cover
    _erf = np.vectorize(math.erf)

    def ndtr(x):
        return 0.5 * (1.0 + _erf(np.asarray(x, float) / math.sqrt(2.0)))

NY = ZoneInfo("America/New_York")
OUT = os.environ.get("HUBB_OUT", "hubb_out")
STATE_FILE = os.environ.get("HUBB_STATE") or os.path.join(os.environ.get("BOT_STATE_DIR", OUT), "hubb_state.json")
os.makedirs(OUT, exist_ok=True)
logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # hide yfinance's noisy 404 logs

# =============================================================================
# SETTINGS - tuned for a $500 account (aggressive but practical)
# =============================================================================
SETTINGS = dict(
    version="4.1",
    account=500.0,
    max_premium_pct=0.40,   # one contract may cost up to 40% of the account ($200)
    min_premium=0.20,       # skip sub-$20 lottery tickets
    dte_min=7, dte_max=45, max_expiries=3,
    moneyness=0.15,         # strikes within +/-15% of spot
    delta_min=0.30, delta_max=0.75, target_delta=0.55,
    min_oi=100, max_spread_pct=0.20,
    vol_edge_pts=1.0,       # forecast vol must beat IV by >= 1 vol point ...
    price_edge_pct=0.02,    # ... or Fourier fair value must beat the ask by >= 2%
    n_paths=8000, n_terms=256, hist_weight=0.70,
    min_history=120, max_stale_days=5,
    watchlist_size=14, max_per_sector=3,
    max_alerts_per_run=3, min_score=65, min_ta=55,
    realert_hours=20,       # don't repeat the same contract within 20h
    run_minute=35,          # runs at 9:35, 10:35 ... 15:35 ET
    late_window_min=55,     # a late GitHub run still counts for its slot for 55 minutes
    send_hourly_update=True,  # send the macro/watchlist update even with no BUY
)

# Universe the macro/news brain chooses from (liquid options, many affordable)
SECTORS = {
    "semis":     dict(label="AI & semiconductors", etf="SMH", names=["NVDA", "AMD", "AVGO", "MU", "INTC", "MRVL", "ARM", "TSM", "SMCI"]),
    "software":  dict(label="Software & AI apps", etf="IGV", names=["PLTR", "MSFT", "CRM", "ORCL", "SNOW", "SOUN"]),
    "megatech":  dict(label="Mega-cap tech", etf="XLK", names=["AAPL", "GOOGL", "META", "AMZN"]),
    "energy":    dict(label="Energy", etf="XLE", names=["XOM", "CVX", "OXY", "SLB", "HAL", "DVN"]),
    "banks":     dict(label="Banks & financials", etf="XLF", names=["BAC", "WFC", "C", "JPM", "SCHW", "KRE"]),
    "fintech":   dict(label="Fintech & crypto", etf="ARKF", names=["SOFI", "HOOD", "COIN", "PYPL", "MARA"]),
    "discretionary": dict(label="Consumer discretionary", etf="XLY", names=["TSLA", "NKE", "SBUX", "F", "GM", "UBER", "CCL"]),
    "staples":   dict(label="Consumer staples", etf="XLP", names=["KO", "PEP", "WMT", "PG"]),
    "healthcare": dict(label="Healthcare", etf="XLV", names=["PFE", "MRNA", "UNH", "LLY", "CVS", "ABBV"]),
    "defense":   dict(label="Defense & aerospace", etf="ITA", names=["LMT", "RTX", "NOC", "BA", "GE"]),
    "utilities": dict(label="Utilities & power", etf="XLU", names=["VST", "CEG", "NEE", "SO"]),
    "housing":   dict(label="Housing", etf="XHB", names=["DHI", "LEN", "HD", "TOL"]),
    "metals":    dict(label="Gold & metals", etf="GDX", names=["NEM", "GDX", "SLV", "FCX"]),
    "china":     dict(label="China", etf="FXI", names=["BABA", "PDD", "JD", "NIO", "FXI"]),
    "bonds":     dict(label="Treasury bonds", etf="TLT", names=["TLT"]),
    "smallcaps": dict(label="Small caps", etf="IWM", names=["IWM"]),
}

ALIASES = {
    "NVDA": ["nvidia"], "AMD": ["amd", "advanced micro"], "AVGO": ["broadcom"], "MU": ["micron"],
    "INTC": ["intel"], "MRVL": ["marvell"], "ARM": ["arm holdings"], "TSM": ["tsmc", "taiwan semiconductor"],
    "SMCI": ["supermicro", "super micro"], "PLTR": ["palantir"], "MSFT": ["microsoft"], "CRM": ["salesforce"],
    "ORCL": ["oracle"], "SNOW": ["snowflake"], "SOUN": ["soundhound"], "AAPL": ["apple"],
    "GOOGL": ["alphabet", "google"], "META": ["meta platforms", "facebook"], "AMZN": ["amazon"],
    "XOM": ["exxon"], "CVX": ["chevron"], "OXY": ["occidental"], "SLB": ["schlumberger"],
    "HAL": ["halliburton"], "DVN": ["devon energy"], "BAC": ["bank of america"], "WFC": ["wells fargo"],
    "C": ["citigroup"], "JPM": ["jpmorgan"], "SCHW": ["schwab"], "SOFI": ["sofi"], "HOOD": ["robinhood"],
    "COIN": ["coinbase"], "PYPL": ["paypal"], "MARA": ["mara holdings", "marathon digital"],
    "TSLA": ["tesla"], "NKE": ["nike"], "SBUX": ["starbucks"], "F": ["ford motor"], "GM": ["general motors"],
    "UBER": ["uber"], "CCL": ["carnival"], "KO": ["coca-cola"], "PEP": ["pepsico"], "WMT": ["walmart"],
    "PG": ["procter"], "PFE": ["pfizer"], "MRNA": ["moderna"], "UNH": ["unitedhealth"], "LLY": ["eli lilly"],
    "CVS": ["cvs health"], "ABBV": ["abbvie"], "LMT": ["lockheed"], "RTX": ["raytheon", "rtx"],
    "NOC": ["northrop"], "BA": ["boeing"], "GE": ["ge aerospace"], "VST": ["vistra"],
    "CEG": ["constellation energy"], "NEE": ["nextera"], "SO": ["southern company"],
    "DHI": ["d.r. horton", "dr horton"], "LEN": ["lennar"], "HD": ["home depot"], "TOL": ["toll brothers"],
    "NEM": ["newmont"], "FCX": ["freeport"], "BABA": ["alibaba"], "PDD": ["pdd holdings", "temu"],
    "JD": ["jd.com"], "NIO": ["nio"],
}

# How each sector tends to respond to each macro factor (+ = helped)
MACRO_BETAS = {
    "semis":     {"rates_down": .6, "risk_off": -.6, "dollar_up": -.2},
    "software":  {"rates_down": .7, "risk_off": -.5},
    "megatech":  {"rates_down": .5, "risk_off": -.4},
    "energy":    {"oil_up": 1.0, "inflation_hot": .3},
    "banks":     {"curve_steep": .8, "credit_stress": -.7, "labor_weak": -.3},
    "fintech":   {"rates_down": .8, "risk_off": -.7, "credit_stress": -.3},
    "discretionary": {"rates_down": .4, "labor_weak": -.6, "oil_up": -.3, "inflation_hot": -.3},
    "staples":   {"risk_off": .4, "labor_weak": .2, "inflation_hot": -.2},
    "healthcare": {"risk_off": .3},
    "defense":   {"risk_off": .2},
    "utilities": {"rates_down": .6, "risk_off": .3},
    "housing":   {"rates_down": 1.0, "labor_weak": -.3},
    "metals":    {"dollar_up": -.7, "rates_down": .5, "risk_off": .3, "inflation_hot": .3},
    "china":     {"dollar_up": -.5, "risk_off": -.3},
    "bonds":     {"rates_down": 1.0, "inflation_hot": -.4, "labor_weak": .3},
    "smallcaps": {"rates_down": .7, "credit_stress": -.5, "labor_weak": -.4},
}

FACTOR_TEXT = {
    "rates_down": ("falling Treasury yields", "rising Treasury yields"),
    "curve_steep": ("a steepening yield curve", "a flattening yield curve"),
    "inflation_hot": ("hotter inflation", "cooling inflation"),
    "oil_up": ("rising crude oil", "falling crude oil"),
    "dollar_up": ("a stronger dollar", "a weaker dollar"),
    "credit_stress": ("widening credit spreads", "tightening credit spreads"),
    "labor_weak": ("a softening labor market", "a firm labor market"),
    "risk_off": ("elevated fear (VIX)", "calm, risk-on markets (low VIX)"),
}

# News themes -> sector effects
THEMES = {
    "AI / data-center spending": (["artificial intelligence", "ai chip", "ai chips", "data center", "data centers", "gpu", "gpus", "hyperscaler", "ai spending", "ai infrastructure", "ai demand"], {"semis": 1.0, "software": .6, "utilities": .5, "megatech": .4}),
    "Fed easing / rate cuts": (["rate cut", "rate cuts", "cut rates", "cuts rates", "dovish", "fed easing", "lower rates"], {"housing": 1.0, "smallcaps": .8, "fintech": .7, "software": .5, "bonds": .6, "metals": .4}),
    "Hawkish Fed / higher yields": (["rate hike", "rate hikes", "hawkish", "higher for longer", "yields jump", "yields surge", "yields climb", "bond selloff"], {"housing": -1.0, "smallcaps": -.7, "fintech": -.6, "software": -.4, "bonds": -.8, "banks": .3}),
    "Hot inflation": (["inflation accelerates", "hotter-than-expected", "sticky inflation", "inflation rises", "inflation jumps", "prices surge"], {"bonds": -.6, "discretionary": -.4, "energy": .3, "metals": .4}),
    "Cooling inflation": (["inflation cools", "inflation eases", "cooler-than-expected", "disinflation", "inflation slows"], {"bonds": .6, "housing": .6, "smallcaps": .5, "software": .4}),
    "Oil supply squeeze": (["opec+ cut", "opec cut", "oil jumps", "oil surges", "oil rises", "crude rallies", "supply disruption", "strait of hormuz", "oil prices rise"], {"energy": 1.0, "discretionary": -.3, "defense": .2}),
    "Falling crude": (["oil falls", "oil slumps", "crude falls", "oil prices fall", "oversupply", "oil glut", "raise output", "output increase"], {"energy": -1.0, "discretionary": .3}),
    "Tariffs / trade war": (["tariff", "tariffs", "trade war", "export controls", "export curbs", "trade tensions"], {"china": -1.0, "semis": -.4, "discretionary": -.4, "staples": .2}),
    "War / geopolitical tension": (["missile", "airstrike", "airstrikes", "invasion", "military escalation", "war", "troops", "drone attack", "geopolitical"], {"defense": 1.0, "energy": .5, "metals": .6, "smallcaps": -.3, "china": -.2}),
    "Ceasefire / de-escalation": (["ceasefire", "peace deal", "peace talks", "de-escalation"], {"defense": -.5, "energy": -.3, "smallcaps": .3}),
    "Recession / layoffs": (["recession", "layoffs", "job cuts", "jobless claims rise", "slowdown", "contraction"], {"staples": .4, "bonds": .6, "metals": .3, "discretionary": -.6, "banks": -.5, "smallcaps": -.6}),
    "Strong economy": (["strong jobs", "beats expectations", "gdp grew", "robust growth", "consumer spending rose", "retail sales rise", "hiring surge"], {"discretionary": .6, "banks": .5, "smallcaps": .5, "bonds": -.3}),
    "Crypto rally": (["bitcoin rallies", "bitcoin surges", "bitcoin hits record", "crypto rally", "bitcoin jumps", "bitcoin climbs"], {"fintech": 1.0}),
    "Crypto selloff": (["bitcoin falls", "bitcoin slides", "crypto crash", "bitcoin tumbles", "crypto selloff", "bitcoin drops"], {"fintech": -1.0}),
    "China stimulus": (["china stimulus", "pboc", "beijing stimulus", "china eases"], {"china": 1.0, "metals": .4}),
    "Gold rally": (["gold hits record", "gold rallies", "gold surges", "safe-haven demand", "gold climbs"], {"metals": 1.0}),
    "Mortgage relief": (["mortgage rates fall", "mortgage rates drop", "home sales rise", "housing starts rise"], {"housing": 1.0}),
    "Drug-pricing pressure": (["drug pricing", "drug prices", "medicare negotiation", "pbm reform"], {"healthcare": -.6}),
    "Power demand / grid": (["power demand", "electricity demand", "nuclear power", "power grid"], {"utilities": .8}),
    "Bank stress": (["bank failure", "deposit flight", "regional bank", "credit losses"], {"banks": -1.0, "bonds": .3}),
}

POS_WORDS = ["beats", "beat", "surge", "surges", "soar", "soars", "jumps", "rally", "rallies", "record high",
             "upgrade", "upgraded", "raises guidance", "raises outlook", "strong demand", "wins", "approval",
             "approved", "buyback", "partnership", "outperform", "climbs", "gains", "boost"]
NEG_WORDS = ["miss", "misses", "plunge", "plunges", "tumble", "tumbles", "falls", "slump", "slumps", "downgrade",
             "downgraded", "cuts guidance", "lawsuit", "probe", "investigation", "recall", "layoffs", "warns",
             "weak", "halt", "delay", "delays", "fraud", "selloff", "sell-off", "slides", "drops", "sinks"]

NEWS_QUERIES = ["stock market", "Federal Reserve", "inflation CPI", "oil prices", "tariffs trade",
                "AI chips data center", "geopolitical tensions", "earnings stocks", "bitcoin",
                "jobs report layoffs", "treasury yields", "china economy", "mortgage rates"]

# NYSE full holidays and 1 PM early closes
NYSE_HOLIDAYS = {
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
    "2026-09-07", "2026-11-26", "2026-12-25",
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
    "2027-09-06", "2027-11-25", "2027-12-24",
}
NYSE_EARLY_CLOSE = {"2026-11-27", "2026-12-24", "2027-11-26"}


# =============================================================================
# Small utilities
# =============================================================================
def log(*a):
    print(f"[{ny_now():%H:%M:%S}]", *a, flush=True)


def ny_now():
    return dt.datetime.now(NY)


def secret(name):
    v = os.environ.get(name)
    if v:
        return v.strip()
    try:
        from google.colab import userdata  # type: ignore
        v = userdata.get(name)
        return v.strip() if v else None
    except Exception:
        return None


def http_get(url, params=None, timeout=20):
    r = requests.get(url, params=params, timeout=timeout,
                     headers={"User-Agent": "Mozilla/5.0 (HUBB options signal bot)"})
    r.raise_for_status()
    return r


def fmt_pct(v, d=1, sign=False):
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v*100:+.{d}f}%" if sign else f"{v*100:.{d}f}%"


def esc(s):
    return html.escape(str(s), quote=False)


def clip1(x):
    return float(max(-1.0, min(1.0, x)))


def market_close_time(day):
    return dt.time(13, 0) if day.isoformat() in NYSE_EARLY_CLOSE else dt.time(16, 0)


def is_trading_day(day):
    return day.weekday() < 5 and day.isoformat() not in NYSE_HOLIDAYS


def market_is_open(now=None):
    now = now or ny_now()
    if not is_trading_day(now.date()):
        return False
    return dt.time(9, 30) <= now.time() < market_close_time(now.date())


def run_slots(day):
    """Hourly scan times for a trading day: 9:35, 10:35 ... last full hour before close."""
    m = SETTINGS["run_minute"]
    close = market_close_time(day)
    slots = []
    for h in range(9, 16):
        t = dt.time(h, m)
        if dt.time(9, 30) <= t < close:
            slots.append(dt.datetime.combine(day, t, NY))
    return slots


def due_slot(now=None):
    """The hourly slot a run at `now` belongs to (handles late GitHub starts), or None."""
    now = now or ny_now()
    if not market_is_open(now):
        return None
    past = [s for s in run_slots(now.date()) if s <= now]
    if not past or now - past[-1] > dt.timedelta(minutes=SETTINGS["late_window_min"]):
        return None
    return past[-1]


# =============================================================================
# Pricing math: Black-Scholes, implied vol, Fourier (COS) pricer
# =============================================================================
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


def theta_day_vec(S, K, T, r, q, sig, is_call):
    """Black-Scholes theta in $ per share per calendar day."""
    d1, d2, T = _d12(S, K, T, r, q, sig)
    S, K, sig = np.asarray(S, float), np.asarray(K, float), np.asarray(sig, float)
    pdf = np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)
    common = -S * math.exp(-q * T) * pdf * sig / (2 * math.sqrt(T))
    call = common - r * K * math.exp(-r * T) * ndtr(d2) + q * S * math.exp(-q * T) * ndtr(d1)
    put = common + r * K * math.exp(-r * T) * ndtr(-d2) - q * S * math.exp(-q * T) * ndtr(-d1)
    return np.where(is_call, call, put) / 365.0


def iv_vec(price, S, K, T, r, q, is_call, iters=60):
    price = np.asarray(price, float)
    K = np.asarray(K, float)
    is_call = np.asarray(is_call, bool)
    if T <= 0 or price.size == 0:
        return np.full(price.shape, np.nan)
    lo = np.full(price.shape, 1e-4)
    hi = np.full(price.shape, 5.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        above = bs_vec(S, K, T, r, q, mid, is_call) > price
        hi = np.where(above, mid, hi)
        lo = np.where(above, lo, mid)
    iv = 0.5 * (lo + hi)
    return np.where((iv > 0.02) & (iv < 4.0), iv, np.nan)


def fourier_coeffs(y, a, b, n):
    """Cosine-series coefficients of the density of log-return samples y on [a, b]."""
    u = np.arange(n) * np.pi / (b - a)
    acc = np.zeros(n)
    for i in range(0, len(y), 2000):
        acc += np.cos(np.outer(u, y[i:i + 2000] - a)).sum(axis=1)
    return (2.0 / (b - a)) * acc / len(y)


def fourier_prices(A, a, b, S0, K, T, r, q):
    """COS-method prices. Puts priced from the density, calls via put-call parity
    (the samples are risk-neutral: E[e^y] = e^{(r-q)T})."""
    K = np.atleast_1d(np.asarray(K, float))
    u = (np.arange(len(A)) * np.pi / (b - a))[None, :]
    c = np.clip(np.log(K / S0), a, b)[:, None]
    chi = (np.cos(u * (c - a)) * np.exp(c) - np.exp(a) + u * np.sin(u * (c - a)) * np.exp(c)) / (1 + u * u)
    safe_u = np.where(u == 0, 1.0, u)
    psi = np.where(u == 0, c - a, np.sin(u * (c - a)) / safe_u)
    w = np.ones(len(A))
    w[0] = 0.5
    put = math.exp(-r * T) * ((K[:, None] * psi - S0 * chi) * (w * A)[None, :]).sum(axis=1)
    put = np.maximum(put, 0.0)
    call = np.maximum(put + S0 * math.exp(-q * T) - K * math.exp(-r * T), 0.0)
    return call, put


def forecast_vol(lr, trading_days, atm_iv, hist_weight):
    """Natenberg-style blend: windows near the option's life weigh more, then blend with IV."""
    windows = [w for w in (20, 60, 120) if len(lr) >= w + 1]
    if not windows:
        raise ValueError("not enough price history")
    hv = {w: float(np.std(lr[-w:], ddof=1) * math.sqrt(252)) for w in windows}
    wts = {w: 1.0 / (1.0 + abs(math.log(w / max(trading_days, 1)))) for w in windows}
    blend = sum(hv[w] * wts[w] for w in windows) / sum(wts.values())
    var = float(np.var(lr[:20], ddof=1))
    for x in lr[20:]:
        var = 0.94 * var + 0.06 * x * x
    hist = 0.7 * blend + 0.3 * math.sqrt(var * 252)
    return hist_weight * hist + (1 - hist_weight) * atm_iv if np.isfinite(atm_iv) else hist


def return_samples(lr, sig, T, r, q, n, rng):
    """Fat-tailed log-return samples: block-bootstrap of the stock's own standardized
    daily returns, rescaled to the forecast vol and made risk-neutral."""
    n_days = max(1, int(round(T * 252)))
    z = (lr - lr.mean()) / (lr.std(ddof=1) + 1e-12)
    block = 5
    nb = int(math.ceil(n_days / block))
    starts = rng.integers(0, len(z) - block + 1, size=(n, nb))
    idx = (starts[..., None] + np.arange(block)).reshape(n, nb * block)[:, :n_days]
    x = z[idx].sum(axis=1)
    x = (x - x.mean()) / (x.std() + 1e-12) * sig * math.sqrt(T)
    return x + (r - q) * T - math.log(float(np.mean(np.exp(x))))


# =============================================================================
# Market data (yfinance)
# =============================================================================
class MarketData:
    def __init__(self):
        import yfinance as yf
        self.yf = yf
        self._tk = {}

    def ticker(self, tk):
        if tk not in self._tk:
            self._tk[tk] = self.yf.Ticker(tk)
        return self._tk[tk]

    def daily_bars(self, tickers, period="1y"):
        data = self.yf.download(sorted(set(tickers)), period=period, interval="1d", auto_adjust=True,
                                group_by="ticker", threads=True, progress=False)
        out = {}
        for tk in set(tickers):
            try:
                df = data[tk] if isinstance(data.columns, pd.MultiIndex) else data
                df = df[["Open", "High", "Low", "Close", "Volume"]].astype(float).dropna(subset=["Close"])
                if len(df) >= 30:
                    df.index = pd.to_datetime(df.index).tz_localize(None)
                    out[tk] = df
            except Exception:
                continue
        return out

    def intraday(self, tk):
        try:
            df = self.ticker(tk).history(period="30d", interval="60m", auto_adjust=True)
            return df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        except Exception:
            return None

    def vix(self):
        try:
            return float(self.ticker("^VIX").history(period="5d")["Close"].iloc[-1])
        except Exception:
            return float("nan")

    def next_earnings(self, tk):
        try:
            cal = self.ticker(tk).calendar
            d = cal.get("Earnings Date") if isinstance(cal, dict) else None
            if isinstance(d, (list, tuple)) and d:
                d = d[0]
            if d is not None:
                return pd.Timestamp(d).date()
        except Exception:
            pass
        return None

    def chains(self, tk, today):
        t = self.ticker(tk)
        exps = [e for e in t.options
                if SETTINGS["dte_min"] <= (dt.date.fromisoformat(e) - today).days <= SETTINGS["dte_max"]]
        out = {}
        for exp in exps[:SETTINGS["max_expiries"]]:
            try:
                oc = t.option_chain(exp)
            except Exception:
                continue
            rows = []
            for kind, df in (("call", oc.calls), ("put", oc.puts)):
                for row in df.itertuples():
                    rows.append(dict(
                        kind=kind, strike=float(row.strike),
                        bid=float(row.bid) if pd.notna(row.bid) else None,
                        ask=float(row.ask) if pd.notna(row.ask) else None,
                        last=float(row.lastPrice) if pd.notna(row.lastPrice) else None,
                        oi=int(row.openInterest) if pd.notna(row.openInterest) else 0,
                        volume=int(row.volume) if pd.notna(row.volume) else 0,
                    ))
            out[exp] = rows
        return out


# =============================================================================
# MACRO BRAIN (FRED)
# =============================================================================
FRED_SERIES = ["DGS10", "DGS2", "DGS3MO", "T10Y2Y", "CPIAUCSL", "UNRATE", "ICSA",
               "DCOILWTICO", "DTWEXBGS", "BAMLH0A0HYM2", "VIXCLS"]


def fred_series(sid, key, start):
    if key:
        js = http_get("https://api.stlouisfed.org/fred/series/observations",
                      dict(series_id=sid, api_key=key, file_type="json", observation_start=start)).json()
        s = pd.Series({pd.Timestamp(o["date"]): float(o["value"])
                       for o in js.get("observations", []) if o["value"] not in (".", "")})
    else:
        txt = http_get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}").text
        df = pd.read_csv(io.StringIO(txt))
        df.columns = ["date", "v"]
        df["v"] = pd.to_numeric(df["v"], errors="coerce")
        s = pd.Series(df["v"].values, index=pd.to_datetime(df["date"])).dropna()
    return s.sort_index()


def _ago(s, days):
    """Value of series s roughly N calendar days before its last point."""
    if s is None or len(s) < 2:
        return np.nan
    cutoff = s.index[-1] - pd.Timedelta(days=days)
    past = s[s.index <= cutoff]
    return float(past.iloc[-1]) if len(past) else float(s.iloc[0])


def build_macro(md, fred_key, live_vix=float("nan")):
    start = (dt.date.today() - dt.timedelta(days=800)).isoformat()
    S = {}
    for sid in FRED_SERIES:
        try:
            S[sid] = fred_series(sid, fred_key, start)
        except Exception as e:
            log(f"FRED {sid} unavailable: {e}")
            S[sid] = None

    def last(sid):
        s = S.get(sid)
        return float(s.iloc[-1]) if s is not None and len(s) else np.nan

    f, facts = {}, []
    y10, y10_30 = last("DGS10"), _ago(S.get("DGS10"), 30)
    if np.isfinite(y10) and np.isfinite(y10_30):
        chg = y10 - y10_30
        f["rates_down"] = clip1(-chg / 0.30)
        facts.append(f"10y Treasury {y10:.2f}% ({chg*100:+.0f} bp in 30d)")
    curve, curve_30 = last("T10Y2Y"), _ago(S.get("T10Y2Y"), 30)
    if np.isfinite(curve) and np.isfinite(curve_30):
        f["curve_steep"] = clip1((curve - curve_30) / 0.25)
        facts.append(f"10y-2y curve {curve:+.2f} ({(curve-curve_30)*100:+.0f} bp in 30d)")
    cpi = S.get("CPIAUCSL")
    if cpi is not None and len(cpi) >= 16:
        yoy = float(cpi.iloc[-1] / cpi.iloc[-13] - 1)
        yoy3 = float(cpi.iloc[-4] / cpi.iloc[-16] - 1)
        f["inflation_hot"] = clip1(0.5 * (yoy - 0.025) / 0.01 + 0.5 * (yoy - yoy3) / 0.003)
        facts.append(f"CPI {yoy*100:.1f}% y/y ({'rising' if yoy > yoy3 else 'easing'} vs 3 months ago)")
    oil, oil_30 = last("DCOILWTICO"), _ago(S.get("DCOILWTICO"), 30)
    if np.isfinite(oil) and np.isfinite(oil_30) and oil_30 > 0:
        f["oil_up"] = clip1((oil / oil_30 - 1) / 0.10)
        facts.append(f"WTI crude ${oil:.0f} ({fmt_pct(oil/oil_30-1, 0, True)} in 30d)")
    usd, usd_30 = last("DTWEXBGS"), _ago(S.get("DTWEXBGS"), 30)
    if np.isfinite(usd) and np.isfinite(usd_30) and usd_30 > 0:
        f["dollar_up"] = clip1((usd / usd_30 - 1) / 0.02)
        facts.append(f"Broad dollar index {fmt_pct(usd/usd_30-1, 1, True)} in 30d")
    hy, hy_30 = last("BAMLH0A0HYM2"), _ago(S.get("BAMLH0A0HYM2"), 30)
    if np.isfinite(hy) and np.isfinite(hy_30):
        f["credit_stress"] = clip1((hy - hy_30) / 0.40 + max(0.0, hy - 5.0) / 2.0)
        facts.append(f"High-yield credit spread {hy:.2f}% ({(hy-hy_30)*100:+.0f} bp in 30d)")
    ur, ur_90 = last("UNRATE"), _ago(S.get("UNRATE"), 90)
    claims, claims_60 = last("ICSA"), _ago(S.get("ICSA"), 60)
    lw = 0.0
    if np.isfinite(ur) and np.isfinite(ur_90):
        lw += (ur - ur_90) / 0.3
        facts.append(f"Unemployment {ur:.1f}% ({ur-ur_90:+.1f} pt in 3 months)")
    if np.isfinite(claims) and np.isfinite(claims_60) and claims_60 > 0:
        lw += (claims / claims_60 - 1) / 0.15
    f["labor_weak"] = clip1(lw)
    vix = live_vix if np.isfinite(live_vix) else last("VIXCLS")
    if np.isfinite(vix):
        f["risk_off"] = clip1((vix - 18.0) / 8.0)
        facts.append(f"VIX {vix:.1f}")
    r = last("DGS3MO")
    r = r / 100 if np.isfinite(r) else 0.04
    return dict(factors=f, facts=facts, r=r, vix=vix)


# =============================================================================
# NEWS BRAIN (Google News RSS + GDELT + optional NewsAPI)
# =============================================================================
def _clean_title(t):
    t = re.sub(r"\s+-\s+[^-]{2,60}$", "", t or "").strip()
    return re.sub(r"\s+", " ", t)


def fetch_news(newsapi_key=None, hours=30):
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
    items = []
    for q in NEWS_QUERIES:
        try:
            url = "https://news.google.com/rss/search"
            xml = http_get(url, dict(q=f"{q} when:1d", hl="en-US", gl="US", ceid="US:en")).content
            for it in XML.fromstring(xml).iter("item"):
                title = _clean_title(it.findtext("title"))
                pub = it.findtext("pubDate")
                try:
                    when = parsedate_to_datetime(pub) if pub else None
                except Exception:
                    when = None
                if when is None or when >= cutoff:
                    items.append(dict(title=title, src="Google News", when=when))
        except Exception as e:
            log(f"Google News '{q}' failed: {e}")
    try:
        js = http_get("https://api.gdeltproject.org/api/v2/doc/doc", dict(
            query='(economy OR "stock market" OR "federal reserve" OR inflation OR tariffs OR oil) sourcelang:english',
            mode="artlist", maxrecords=150, format="json", timespan="24h"), timeout=25).json()
        for a in js.get("articles", []):
            items.append(dict(title=_clean_title(a.get("title")), src="GDELT", when=None))
    except Exception as e:
        log(f"GDELT unavailable: {e}")
    if newsapi_key:
        try:
            js = http_get("https://newsapi.org/v2/top-headlines",
                          dict(category="business", country="us", pageSize=100, apiKey=newsapi_key)).json()
            for a in js.get("articles", []):
                items.append(dict(title=_clean_title(a.get("title")), src="NewsAPI", when=None))
        except Exception as e:
            log(f"NewsAPI unavailable: {e}")
    seen, uniq = set(), []
    for it in items:
        k = re.sub(r"[^a-z0-9 ]", "", it["title"].lower())[:90]
        if k and k not in seen:
            seen.add(k)
            uniq.append(it)
    return uniq


def _kw_regex(words):
    parts = [r"\b" + re.escape(w) + (r"\b" if w[-1].isalnum() else "") for w in words]
    return re.compile("|".join(parts))


_THEME_RX = {name: _kw_regex(kws) for name, (kws, _) in THEMES.items()}
_POS_RX, _NEG_RX = _kw_regex(POS_WORDS), _kw_regex(NEG_WORDS)
_ALIAS_RX = {tk: _kw_regex(names) for tk, names in ALIASES.items()}


def analyze_news(items):
    themes = {name: [] for name in THEMES}
    tickers = {}
    for it in items:
        t, low = it["title"], it["title"].lower()
        for name, rx in _THEME_RX.items():
            if rx.search(low) or (name.startswith("AI") and re.search(r"\bAI\b", t)):
                themes[name].append(t)
        tone = len(_POS_RX.findall(low)) - len(_NEG_RX.findall(low))
        for tk, rx in _ALIAS_RX.items():
            if rx.search(low) or re.search(rf"\(({tk})\)|\${tk}\b", t):
                d = tickers.setdefault(tk, dict(n=0, tone=0, heads=[]))
                d["n"] += 1
                d["tone"] += tone
                if len(d["heads"]) < 3:
                    d["heads"].append(t)
    strength = {k: min(1.0, math.log1p(len(v)) / math.log1p(15)) for k, v in themes.items() if v}
    for d in tickers.values():
        d["score"] = math.tanh(d["tone"] / 3.0)
    return dict(n=len(items), themes=themes, strength=strength, tickers=tickers)


# =============================================================================
# SECTOR SCORING + WATCHLIST
# =============================================================================
def _ret(df, n):
    c = df["Close"]
    return float(c.iloc[-1] / c.iloc[-1 - n] - 1) if len(c) > n else np.nan


def score_sectors(macro, news, bars):
    spy = bars.get("SPY")
    spy20 = _ret(spy, 20) if spy is not None else 0.0
    out = {}
    for key, sec in SECTORS.items():
        fac = MACRO_BETAS.get(key, {})
        macro_s = sum(b * macro["factors"].get(fn, 0.0) for fn, b in fac.items())
        contrib = sorted(((b * macro["factors"].get(fn, 0.0), fn) for fn, b in fac.items()),
                         key=lambda x: -abs(x[0]))
        news_s, news_why = 0.0, []
        for name, (_, eff) in THEMES.items():
            if key in eff and news["strength"].get(name):
                v = news["strength"][name] * eff[key]
                news_s += v
                news_why.append((v, name, len(news["themes"][name])))
        news_why.sort(key=lambda x: -abs(x[0]))
        etf = bars.get(sec["etf"])
        rs = (_ret(etf, 20) - spy20) if etf is not None else 0.0
        mom = clip1(rs / 0.06) if np.isfinite(rs) else 0.0
        total = 0.45 * math.tanh(macro_s) + 0.30 * math.tanh(news_s) + 0.25 * mom
        out[key] = dict(label=sec["label"], etf=sec["etf"], score=total, macro=math.tanh(macro_s),
                        news=math.tanh(news_s), mom=mom, rs20=rs, macro_why=contrib, news_why=news_why)
    return out


def build_watchlist(sectors, news, bars):
    spy = bars.get("SPY")
    cands = []
    for key, sec in SECTORS.items():
        s = sectors[key]
        for tk in sec["names"]:
            df = bars.get(tk)
            if df is None or len(df) < SETTINGS["min_history"]:
                continue
            ta = technicals(df, spy)
            tn = news["tickers"].get(tk, {}).get("score", 0.0)
            bias = s["score"] + 0.5 * tn
            if abs(bias) >= 0.12:
                side = "call" if bias > 0 else "put"
            else:  # neutral backdrop -> only strong charts qualify
                side = "call" if ta["bull"]["score"] >= ta["bear"]["score"] else "put"
                if ta[("bull" if side == "call" else "bear")]["score"] < 70:
                    continue
            tscore = ta["bull" if side == "call" else "bear"]["score"]
            if tscore < 45:
                continue
            pre = abs(bias) * 50 + tscore * 0.5
            cands.append(dict(ticker=tk, sector=key, side=side, bias=bias, pre=pre, ta=ta))
    cands.sort(key=lambda x: -x["pre"])
    picked, per = [], {}
    for c in cands:
        if per.get(c["sector"], 0) >= SETTINGS["max_per_sector"]:
            continue
        picked.append(c)
        per[c["sector"]] = per.get(c["sector"], 0) + 1
        if len(picked) >= SETTINGS["watchlist_size"]:
            break
    return picked


# =============================================================================
# TECHNICAL ANALYSIS
# =============================================================================
def _pivots(series, win, kind):
    vals = series.values
    idx = []
    for i in range(win, len(vals) - win):
        seg = vals[i - win:i + win + 1]
        if (kind == "low" and vals[i] == seg.min()) or (kind == "high" and vals[i] == seg.max()):
            idx.append(i)
    return [float(vals[i]) for i in idx]


def technicals(df, spy=None):
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    e8 = c.ewm(span=8, adjust=False).mean()
    e21 = c.ewm(span=21, adjust=False).mean()
    e50 = c.ewm(span=50, adjust=False).mean()
    s200 = c.rolling(200, min_periods=120).mean()
    d = c.diff()
    au = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    ad = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi = 100 - 100 / (1 + au / ad.replace(0, np.nan))
    rsi = rsi.fillna(100.0)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    hist = macd - macd.ewm(span=9, adjust=False).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean()
    bb_mid, bb_sd = c.rolling(20).mean(), c.rolling(20).std()

    px, A = float(c.iloc[-1]), float(atr.iloc[-1])
    last = dict(close=px, e8=float(e8.iloc[-1]), e21=float(e21.iloc[-1]), e50=float(e50.iloc[-1]),
                s200=float(s200.iloc[-1]) if np.isfinite(s200.iloc[-1]) else np.nan,
                rsi=float(rsi.iloc[-1]), hist=float(hist.iloc[-1]), hist_prev=float(hist.iloc[-2]),
                atr=A, atr_pct=A / px, hi20=float(h.iloc[-21:-1].max()), lo20=float(l.iloc[-21:-1].min()),
                hi52=float(h.iloc[-252:].max()), lo52=float(l.iloc[-252:].min()),
                vol_ratio=float(v.iloc[-5:].mean() / max(v.iloc[-25:-5].mean(), 1.0)),
                ret5=_ret(df, 5), ret20=_ret(df, 20))
    last["rs20"] = (last["ret20"] - _ret(spy, 20)) if spy is not None and len(spy) > 21 else 0.0
    lows = sorted(p for p in _pivots(l.iloc[-250:], 3, "low") if p < px)
    highs = sorted(p for p in _pivots(h.iloc[-250:], 3, "high") if p > px)
    last["support"] = lows[-1] if lows else float(l.iloc[-20:].min())
    last["resistance"] = highs[0] if highs else max(last["hi52"], px + 2 * A)
    # profit targets: levels at least 0.75 ATR away, else a 2-ATR measured move
    up_t = [p for p in highs if p >= px + 0.75 * A]
    dn_t = [p for p in lows if p <= px - 0.75 * A][::-1]
    last["bull_targets"] = (up_t + [px + 2 * A, px + 3 * A])[:2]
    last["bear_targets"] = (dn_t + [px - 2 * A, px - 3 * A])[:2]
    # stops: nearest of support/21-EMA on the wrong side, at least 0.5 ATR away
    below = [p for p in (last["support"], float(e21.iloc[-1])) if p <= px - 0.5 * A]
    above = [p for p in (last["resistance"], float(e21.iloc[-1])) if p >= px + 0.5 * A]
    last["bull_stop"] = max(below) if below else px - 1.0 * A
    last["bear_stop"] = min(above) if above else px + 1.0 * A
    touched21 = bool(((l.iloc[-3:] - e21.iloc[-3:]).abs() <= 0.5 * A).any())
    touched21_hi = bool(((h.iloc[-3:] - e21.iloc[-3:]).abs() <= 0.5 * A).any())
    ext = (px - last["e21"]) / A if A > 0 else 0.0
    last["ext_atr"] = ext

    def side_checks(bull):
        sgn = 1 if bull else -1
        pts, notes = 0, []
        stack = (px > last["e21"] > last["e50"]) if bull else (px < last["e21"] < last["e50"])
        if stack:
            pts += 20
            notes.append(f"Trend stack {'up' if bull else 'down'}: price {'>' if bull else '<'} 21-EMA "
                         f"({last['e21']:.2f}) {'>' if bull else '<'} 50-EMA ({last['e50']:.2f})")
        if np.isfinite(last["s200"]) and sgn * (px - last["s200"]) > 0:
            pts += 10
            notes.append(f"{'Above' if bull else 'Below'} the 200-day average ({last['s200']:.2f})")
        r_ = last["rsi"]
        good = (50 <= r_ <= 72) if bull else (28 <= r_ <= 50)
        ok = (45 <= r_ <= 78) if bull else (22 <= r_ <= 55)
        if good:
            pts += 15
            notes.append(f"RSI {r_:.0f} - {'bullish' if bull else 'bearish'} momentum without being stretched")
        elif ok:
            pts += 7
            notes.append(f"RSI {r_:.0f} - acceptable momentum")
        hs, hp = last["hist"], last["hist_prev"]
        if sgn * hs > 0 and sgn * (hs - hp) > 0:
            pts += 15
            notes.append(f"MACD histogram {'positive and rising' if bull else 'negative and falling'}")
        elif sgn * hs > 0:
            pts += 8
            notes.append(f"MACD histogram {'positive' if bull else 'negative'}")
        if sgn * last["rs20"] > 0:
            pts += 10
            notes.append(f"20-day relative strength vs SPY {fmt_pct(last['rs20'], 1, True)}")
        if last["vol_ratio"] >= 1.0 and sgn * last["ret5"] > 0:
            pts += 10
            notes.append(f"Volume {last['vol_ratio']:.1f}x its 20-day average behind the move")
        setup = None
        if bull and px >= last["hi20"] * 0.995:
            setup = f"Breakout through the 20-day high ({last['hi20']:.2f})"
        elif not bull and px <= last["lo20"] * 1.005:
            setup = f"Breakdown through the 20-day low ({last['lo20']:.2f})"
        elif bull and touched21 and px > last["e21"]:
            setup = "Pullback to the 21-EMA that held (buy-the-dip entry)"
        elif not bull and touched21_hi and px < last["e21"]:
            setup = "Failed rally at the 21-EMA (sell-the-rip entry)"
        if setup:
            pts += 15
            notes.append(setup)
        if sgn * ext > 3.0:
            pts -= 10
            notes.append(f"Caution: stretched {abs(ext):.1f} ATR from the 21-EMA")
        return dict(score=max(0, min(100, pts)), notes=notes, setup=setup or "Trend continuation")

    series = dict(e8=e8, e21=e21, e50=e50, s200=s200, rsi=rsi, macd=macd, hist=hist,
                  bb_up=bb_mid + 2 * bb_sd, bb_dn=bb_mid - 2 * bb_sd)
    return dict(last=last, bull=side_checks(True), bear=side_checks(False), series=series)


def intraday_confirm(df60, side):
    """60-minute chart check: price on the right side of the hourly 21-EMA and last 3 bars agree."""
    if df60 is None or len(df60) < 30:
        return 0, "60-min data unavailable"
    c = df60["Close"]
    e21 = c.ewm(span=21, adjust=False).mean()
    up = float(c.iloc[-1]) > float(e21.iloc[-1])
    drift = float(c.iloc[-1] - c.iloc[-4])
    if side == "call":
        if up and drift > 0:
            return 3, "60-min chart confirms: above hourly 21-EMA and rising"
        if not up:
            return -3, "60-min chart lagging: below hourly 21-EMA"
    else:
        if not up and drift < 0:
            return 3, "60-min chart confirms: below hourly 21-EMA and falling"
        if up:
            return -3, "60-min chart lagging: above hourly 21-EMA"
    return 0, "60-min chart mixed"


# =============================================================================
# OPTIONS EDGE SCAN (Fourier fair value vs implied volatility)
# =============================================================================
def scan_contracts(df, chains, side, today, r, q=0.0):
    close = df["Close"].values.astype(float)
    spot = float(close[-1])
    lr = np.diff(np.log(close))
    is_call_side = side == "call"
    max_cost = SETTINGS["account"] * SETTINGS["max_premium_pct"]
    out = []
    for exp, rows in chains.items():
        dte = (dt.date.fromisoformat(exp) - today).days
        if dte <= 0:
            continue
        T = dte / 365.0
        clean = []
        for rw in rows:
            b, a = rw["bid"], rw["ask"]
            if b is None or a is None or a <= 0 or b <= 0 or a < b:
                continue
            rw = dict(rw, mid=0.5 * (a + b))
            rw["spread_pct"] = (a - b) / rw["mid"]
            clean.append(rw)
        if len(clean) < 4:
            continue
        K = np.array([x["strike"] for x in clean])
        isc = np.array([x["kind"] == "call" for x in clean])
        ivs = iv_vec(np.array([x["mid"] for x in clean]), spot, K, T, r, q, isc)
        for x, iv in zip(clean, ivs):
            x["iv"] = float(iv)
        clean = [x for x in clean if np.isfinite(x["iv"])]
        atm = sorted(clean, key=lambda x: abs(x["strike"] - spot))[:4]
        if not atm:
            continue
        atm_iv = float(np.nanmean([x["iv"] for x in atm]))
        our_vol = forecast_vol(lr, dte * 252 / 365, atm_iv, SETTINGS["hist_weight"])
        rows_s = [x for x in clean if (x["kind"] == "call") == is_call_side
                  and abs(x["strike"] / spot - 1) <= SETTINGS["moneyness"]]
        if not rows_s:
            continue
        Ks = np.array([x["strike"] for x in rows_s])
        ivs_s = np.array([x["iv"] for x in rows_s])
        dl = delta_vec(spot, Ks, T, r, q, ivs_s, is_call_side)
        th = theta_day_vec(spot, Ks, T, r, q, ivs_s, is_call_side)
        rng = np.random.default_rng(int(exp.replace("-", "")) + int(spot * 100))
        y = return_samples(lr, our_vol, T, r, q, SETTINGS["n_paths"], rng)
        m, s = float(y.mean()), float(y.std())
        a_, b_ = min(float(y.min()), m - 8 * s), max(float(y.max()), m + 8 * s)
        A = fourier_coeffs(y, a_, b_, SETTINGS["n_terms"])
        fc, fp = fourier_prices(A, a_, b_, spot, Ks, T, r, q)
        fair = fc if is_call_side else fp
        for i, x in enumerate(rows_s):
            ad = abs(float(dl[i]))
            if not (SETTINGS["delta_min"] <= ad <= SETTINGS["delta_max"]):
                continue
            ask = x["ask"]
            cost = ask * 100
            be = x["strike"] + ask if is_call_side else x["strike"] - ask
            be_move = be / spot - 1 if is_call_side else 1 - be / spot
            sigma_T = x["iv"] * math.sqrt(T)
            c = dict(expiry=exp, dte=dte, kind=x["kind"], strike=x["strike"], bid=x["bid"], ask=ask,
                     mid=x["mid"], oi=x["oi"], volume=x["volume"], spread_pct=x["spread_pct"],
                     iv=x["iv"], atm_iv=atm_iv, our_vol=our_vol, delta=ad, theta=float(th[i]),
                     fair=float(fair[i]), edge_pct=(float(fair[i]) - ask) / ask,
                     vol_edge_pts=(our_vol - x["iv"]) * 100, cost=cost, breakeven=be,
                     be_move=be_move, be_sigma=max(0.0, be_move) / sigma_T if sigma_T > 0 else 9.9,
                     exp_move=spot * sigma_T, spot=spot)
            c["liquid"] = (x["oi"] or 0) >= SETTINGS["min_oi"] and x["spread_pct"] <= SETTINGS["max_spread_pct"]
            c["affordable"] = SETTINGS["min_premium"] <= ask and cost <= max_cost
            c["edge_ok"] = c["vol_edge_pts"] >= SETTINGS["vol_edge_pts"] or c["edge_pct"] >= SETTINGS["price_edge_pct"]
            out.append(c)
    return out


def best_contract(cands):
    pool = [c for c in cands if c["affordable"]]
    if not pool:
        return None

    def key(c):
        edge = max(c["vol_edge_pts"] / 5.0, c["edge_pct"] / 0.10)
        quality = edge - 2 * abs(c["delta"] - SETTINGS["target_delta"]) - 2 * c["spread_pct"] - max(0.0, c["be_sigma"] - 0.8)
        return (c["edge_ok"] and c["liquid"], c["liquid"], quality)
    return max(pool, key=key)


# =============================================================================
# SCORING + THESIS
# =============================================================================
def score_signal(item, sec, tick_news, con, intra_pts, earnings):
    side = item["side"]
    sgn = 1 if side == "call" else -1
    align = sgn * sec["score"]
    tn = tick_news.get("score", 0.0) if tick_news else 0.0
    macro_pts = max(0.0, min(25.0, 12.5 + 12.5 * align / 0.6 + 4 * sgn * tn))
    ta_score = item["ta"]["bull" if side == "call" else "bear"]["score"]
    ta_pts = max(0.0, min(35.0, ta_score / 100 * 35 + intra_pts))
    edge_pts = min(1.0, max(0.0, con["vol_edge_pts"]) / 6.0) * 15 + min(1.0, max(0.0, con["edge_pct"]) / 0.15) * 10
    con_pts = (5 if con["liquid"] else 0) \
        + 5 * max(0.0, 1 - abs(con["delta"] - SETTINGS["target_delta"]) / 0.25) \
        + 5 * max(0.0, 1 - con["be_sigma"] / 1.5)
    total = macro_pts + ta_pts + edge_pts + con_pts
    earn_before = earnings is not None and dt.date.today() <= earnings <= dt.date.fromisoformat(con["expiry"])
    if earn_before:
        total -= 5
    gates = {
        "Technical confirmation": ta_score >= SETTINGS["min_ta"],
        "Options edge (Fourier vs IV)": con["edge_ok"],
        "Liquidity (OI & spread)": con["liquid"],
        "Fits a $500 account": con["affordable"],
        "Macro/news not against the trade": align >= -0.10,
    }
    verdict = "BUY" if all(gates.values()) and total >= SETTINGS["min_score"] else "PASS"
    return dict(total=round(total), macro=round(macro_pts), ta=round(ta_pts), edge=round(edge_pts),
                contract=round(con_pts), gates=gates, verdict=verdict, align=align, earn_before=earn_before)


def macro_reasons(sec, side, macro):
    sgn = 1 if side == "call" else -1
    lines = []
    for v, fn in sec["macro_why"]:
        fv = macro["factors"].get(fn, 0.0)
        if abs(v) < 0.08 or sgn * v <= 0:
            continue
        txt = FACTOR_TEXT[fn][0 if fv > 0 else 1]
        lines.append(f"{txt}: historically a {'tailwind' if v > 0 else 'headwind'} for {sec['label']}")
    for v, name, n in sec["news_why"]:
        if abs(v) < 0.05 or sgn * v <= 0:
            continue
        lines.append(f"News theme \"{name}\" ({n} headline{'s' if n != 1 else ''} in 24h) is a {'tailwind' if v > 0 else 'headwind'} "
                     f"for {sec['label']}")
    if sgn * sec["mom"] > 0.1:
        lines.append(f"{sec['etf']} is {'leading' if sec['rs20'] > 0 else 'lagging'} SPY by "
                     f"{fmt_pct(abs(sec['rs20']), 1)} over 20 days - money is already rotating "
                     f"{'in' if sec['rs20'] > 0 else 'out'}")
    return lines[:4]


def write_thesis(tk, item, sec, tick_news, con, sc, intra_note, earnings, macro):
    side = item["side"]
    bull = side == "call"
    ta = item["ta"]
    L, chk = ta["last"], ta["bull" if bull else "bear"]
    exp_d = dt.date.fromisoformat(con["expiry"])
    stop = L["bull_stop"] if bull else L["bear_stop"]
    target1, target2 = L["bull_targets"] if bull else L["bear_targets"]
    reasons = macro_reasons(sec, side, macro)
    theta_txt = f"−${abs(con['theta'])*100:.2f}/day"
    move_txt = f"needs a {abs(con['be_move'])*100:.1f}% {'rise' if bull else 'drop'} by expiry"
    word = "bullish" if bull else "bearish"
    direction = "higher" if bull else "lower"

    head = (f"{'🟢' if bull else '🔴'} <b>BUY {side.upper()} — {esc(tk)} ${con['strike']:g} "
            f"{'C' if bull else 'P'} · {exp_d:%b %d} ({con['dte']} DTE)</b>\n"
            f"Score <b>{sc['total']}/100</b> (Macro {sc['macro']}/25 · TA {sc['ta']}/35 · "
            f"Edge {sc['edge']}/25 · Contract {sc['contract']}/15)")
    trade = (f"\n\n<b>📌 Contract</b>\n"
             f"• Stock ${L['close']:.2f} · Ask ${con['ask']:.2f} (bid ${con['bid']:.2f}) → "
             f"<b>${con['cost']:.0f} per contract</b> ({con['cost']/SETTINGS['account']*100:.0f}% of $"
             f"{SETTINGS['account']:.0f})\n"
             f"• Delta {con['delta']:.2f} · IV {fmt_pct(con['iv'])} · Theta {theta_txt}\n"
             f"• Break-even ${con['breakeven']:.2f} at expiry ({move_txt}, "
             f"≈{con['be_sigma']:.2f}σ of the expected move)\n"
             f"• OI {con['oi']:,} · spread {fmt_pct(con['spread_pct'], 0)}")
    ta_txt = "\n\n<b>📊 Technical analysis</b>\n" + "\n".join(f"• {esc(n)}" for n in chk["notes"][:6])
    ta_txt += f"\n• {esc(intra_note)}"
    ta_txt += (f"\n• Key levels: support ${L['support']:.2f} · resistance ${L['resistance']:.2f} · "
               f"ATR ${L['atr']:.2f} ({fmt_pct(L['atr_pct'])}/day)")
    mac_txt = "\n\n<b>🌎 Why the backdrop favors this trade</b>\n"
    mac_txt += "\n".join(f"• {esc(x[0].upper() + x[1:])}" for x in reasons) if reasons else \
        "• Backdrop is neutral for this sector; the trade rests on the chart and the options edge"
    if tick_news and tick_news.get("n"):
        tone = "positive" if tick_news["score"] > 0.1 else "negative" if tick_news["score"] < -0.1 else "mixed"
        mac_txt += f"\n• {tick_news['n']} {esc(tk)} headline(s) in 24h, tone {tone}: \"{esc(tick_news['heads'][0][:110])}\""
    edge_txt = (f"\n\n<b>🧮 Options edge</b>\n"
                f"• Our volatility forecast {fmt_pct(con['our_vol'])} vs this contract's IV {fmt_pct(con['iv'])} "
                f"({con['vol_edge_pts']:+.1f} vol pts)\n"
                f"• Fourier fat-tail fair value ${con['fair']:.2f} vs ask ${con['ask']:.2f} "
                f"({fmt_pct(con['edge_pct'], 1, True)})")

    lead = reasons[0] if reasons else "the macro and news backdrop is neutral for the group"
    setup = chk["setup"].lower()
    if reasons:
        backdrop = (f"{esc(lead)}, which puts {esc(sec['label'])} on the "
                    f"{'right' if bull else 'wrong'} side of today's tape (sector tilt {sec['score']:+.2f})")
    else:
        backdrop = esc(lead)
    if con["vol_edge_pts"] >= 0:
        price_leg = (f"the ${con['strike']:g} {side} is priced on {fmt_pct(con['iv'])} IV while the stock's own "
                     f"fat-tailed forecast says {fmt_pct(con['our_vol'])}, so the premium is cheap relative to the "
                     f"move we expect")
    else:
        price_leg = (f"the ${con['strike']:g} {side} asks ${con['ask']:.2f} while the Fourier fair value from the "
                     f"stock's own fat-tailed return history is ${con['fair']:.2f}, so the contract is priced "
                     f"below what that history implies")
    thesis = (f"\n\n<b>🧠 Thesis</b>\n"
              f"{esc(tk)} is a {word} setup on three independent legs. <i>Backdrop:</i> {backdrop}. "
              f"<i>Chart:</i> {esc(setup)} with the trend stack and momentum "
              f"pointing {direction} ({chk['score']}/100 on the {'long' if bull else 'short'} checklist), so the "
              f"path of least resistance is toward ${target1:.2f}, then ${target2:.2f}. <i>Price:</i> "
              f"{price_leg}. A {con['delta']:.2f}-delta contract with {con['dte']} days gives the move time to "
              f"play out while keeping the cost to ${con['cost']:.0f}.")
    risk = (f"\n\n<b>⚠️ Plan &amp; invalidation</b>\n"
            f"• Size: 1 contract. Max loss is the ${con['cost']:.0f} premium.\n"
            f"• Exit if {esc(tk)} closes {'below' if bull else 'above'} ${stop:.2f} "
            f"(the {'support/21-EMA' if bull else 'resistance/21-EMA'} line) or the option loses 50% of its value.\n"
            f"• Take profits into ${target1:.2f}, then ${target2:.2f}; don't hold into the final week "
            f"(theta {theta_txt} and rising).")
    if sc["earn_before"]:
        risk += f"\n• Earnings {earnings:%b %d} before expiry: expect an IV crush after the report."
    if macro.get("vix", 0) and np.isfinite(macro["vix"]) and macro["vix"] > 25:
        risk += f"\n• VIX {macro['vix']:.0f}: wide swings; give the stop room or wait for the hourly close."
    foot = "\n\n<i>Alert only, not financial advice. Check the live quote before acting.</i>"
    return head + trade + ta_txt + mac_txt + edge_txt + thesis + risk + foot


# =============================================================================
# CHART
# =============================================================================
def make_chart(tk, df, ta, con, side, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = 100
    d = df.iloc[-n:]
    S = {k: v.iloc[-n:] for k, v in ta["series"].items()}
    x = np.arange(len(d))
    L = ta["last"]
    fig = plt.figure(figsize=(11, 7.5), dpi=110)
    gs = fig.add_gridspec(4, 1, height_ratios=[3.2, 0.9, 0.9, 0.9], hspace=0.06)
    ax = fig.add_subplot(gs[0])
    up = d["Close"] >= d["Open"]
    col = np.where(up, "#1a9850", "#d73027")
    ax.vlines(x, d["Low"], d["High"], color=col, linewidth=0.8)
    ax.bar(x, (d["Close"] - d["Open"]).abs().clip(lower=1e-6), bottom=np.minimum(d["Open"], d["Close"]),
           color=col, width=0.6)
    ax.fill_between(x, S["bb_dn"], S["bb_up"], color="#9ecae1", alpha=0.15, label="Bollinger 20,2")
    ax.plot(x, S["e8"], color="#ff7f0e", lw=1.0, label="8 EMA")
    ax.plot(x, S["e21"], color="#1f77b4", lw=1.4, label="21 EMA")
    ax.plot(x, S["e50"], color="#7b3294", lw=1.2, label="50 EMA")
    if S["s200"].notna().any():
        ax.plot(x, S["s200"], color="#555555", lw=1.0, ls="--", label="200 SMA")
    ax.axhline(L["support"], color="#1a9850", ls=":", lw=1.2)
    ax.axhline(L["resistance"], color="#d73027", ls=":", lw=1.2)
    ax.text(1, L["support"], f" support {L['support']:.2f}", va="bottom", fontsize=8, color="#1a9850")
    ax.text(1, L["resistance"], f" resistance {L['resistance']:.2f}", va="bottom", fontsize=8, color="#d73027")
    ax.axhline(con["strike"], color="#000000", lw=1.0, ls="-.")
    ax.text(len(d) - 1, con["strike"], f"strike {con['strike']:g} ", ha="right", va="bottom", fontsize=8)
    ax.axhline(con["breakeven"], color="#e6ab02", lw=1.0, ls="--")
    ax.text(len(d) - 1, con["breakeven"], f"break-even {con['breakeven']:.2f} ", ha="right", va="top",
            fontsize=8, color="#a6761d")
    ax.set_title(f"{tk}  ·  BUY {side.upper()} ${con['strike']:g} exp {con['expiry']}  ·  "
                 f"last {L['close']:.2f}", fontsize=12, loc="left")
    ax.legend(loc="upper left", fontsize=7, ncol=5, frameon=False)
    ax.grid(alpha=0.2)
    ax.tick_params(labelbottom=False)

    axv = fig.add_subplot(gs[1], sharex=ax)
    axv.bar(x, d["Volume"] / 1e6, color=col, width=0.6, alpha=0.7)
    axv.plot(x, d["Volume"].rolling(20).mean() / 1e6, color="#333333", lw=1)
    axv.set_ylabel("Vol (M)", fontsize=8)
    axv.tick_params(labelbottom=False, labelsize=7)
    axv.grid(alpha=0.2)

    axr = fig.add_subplot(gs[2], sharex=ax)
    axr.plot(x, S["rsi"], color="#6a3d9a", lw=1.1)
    for lvl in (30, 50, 70):
        axr.axhline(lvl, color="#999999", lw=0.7, ls="--")
    axr.set_ylim(0, 100)
    axr.set_ylabel("RSI", fontsize=8)
    axr.tick_params(labelbottom=False, labelsize=7)
    axr.grid(alpha=0.2)

    axm = fig.add_subplot(gs[3], sharex=ax)
    axm.bar(x, S["hist"], color=np.where(S["hist"] >= 0, "#1a9850", "#d73027"), width=0.6)
    axm.plot(x, S["macd"], color="#1f77b4", lw=1)
    axm.set_ylabel("MACD", fontsize=8)
    axm.tick_params(labelsize=7)
    axm.grid(alpha=0.2)
    ticks = x[::max(1, len(x) // 8)]
    axm.set_xticks(ticks)
    axm.set_xticklabels([d.index[i].strftime("%b %d") for i in ticks])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


# =============================================================================
# TELEGRAM (HUBB's own bot only)
# =============================================================================
class Telegram:
    OWN_BOT = "hubb_options_scanner_aaron_bot"

    def __init__(self, token, chat_id, dry_run=False):
        self.token, self.chat_id = token, chat_id
        self.dry = dry_run or not (token and chat_id)
        if self.dry:
            log("Telegram: DRY RUN (missing HUBB_BOT_TOKEN/HUBB_CHAT_ID or --dry-run) - printing instead")
            return
        want = (secret("HUBB_BOT_USERNAME") or self.OWN_BOT).lstrip("@").lower()
        try:
            name = requests.get(self._api("getMe"), timeout=15).json()["result"]["username"].lower()
        except Exception as e:
            log(f"Telegram: could not confirm which bot the token belongs to ({type(e).__name__}) - printing instead")
            self.dry = True
            return
        if name != want:
            log(f"Telegram: BLOCKED - HUBB_BOT_TOKEN belongs to @{name}, not @{want}. Printing instead.")
            self.dry = True

    def _api(self, method):
        return f"https://api.telegram.org/bot{self.token}/{method}"

    def text(self, msg):
        if self.dry:
            print("\n" + re.sub(r"<[^>]+>", "", msg) + "\n")
            return True
        for chunk in [msg[i:i + 4000] for i in range(0, len(msg), 4000)]:
            r = requests.post(self._api("sendMessage"), data=dict(
                chat_id=self.chat_id, text=chunk, parse_mode="HTML", disable_web_page_preview=True), timeout=30)
            if not r.ok:
                log(f"Telegram sendMessage failed: {r.status_code} {r.text[:200]}")
                return False
        return True

    def photo(self, path, caption):
        if self.dry:
            print(f"[chart saved: {path}]  {re.sub(r'<[^>]+>', '', caption)}")
            return True
        with open(path, "rb") as fh:
            r = requests.post(self._api("sendPhoto"), data=dict(
                chat_id=self.chat_id, caption=caption[:1000], parse_mode="HTML"),
                files=dict(photo=fh), timeout=60)
        if not r.ok:
            log(f"Telegram sendPhoto failed: {r.status_code} {r.text[:200]}")
        return r.ok


# =============================================================================
# STATE (no repeat alerts, one scan per hour)
# =============================================================================
def load_state():
    try:
        with open(STATE_FILE) as fh:
            return json.load(fh)
    except Exception:
        return {"alerted": {}, "slots": []}


def save_state(st):
    cutoff = (ny_now() - dt.timedelta(days=3)).isoformat()
    st["alerted"] = {k: v for k, v in st["alerted"].items() if v >= cutoff}
    st["slots"] = st["slots"][-60:]
    os.makedirs(os.path.dirname(STATE_FILE) or ".", exist_ok=True)
    with open(STATE_FILE, "w") as fh:
        json.dump(st, fh, indent=1)


def recently_alerted(st, key):
    t = st["alerted"].get(key)
    if not t:
        return False
    return ny_now() - dt.datetime.fromisoformat(t) < dt.timedelta(hours=SETTINGS["realert_hours"])


# =============================================================================
# ONE HOURLY SCAN
# =============================================================================
def hourly_update(now, macro, news, sectors, watch, n_buy, n_checked):
    lines = [f"<b>🕐 HUBB hourly scan · {now:%a %b %d, %I:%M %p} ET</b>", "", "<b>Macro backdrop</b>"]
    lines += [f"• {esc(f)}" for f in macro["facts"][:7]]
    top_t = sorted(((len(v), k) for k, v in news["themes"].items() if v), reverse=True)[:4]
    if top_t:
        lines += ["", f"<b>News themes</b> ({news['n']} headlines, 24h)"]
        lines += [f"• {esc(k)} ({n})" for n, k in top_t]
    ranked = sorted(sectors.values(), key=lambda s: -s["score"])
    bulls = [s for s in ranked if s["score"] > 0.1][:3]
    bears = [s for s in ranked[::-1] if s["score"] < -0.1][:3]
    lines += ["", "<b>Sector tilt</b>"]
    if bulls:
        lines.append("🟢 " + " · ".join(f"{esc(s['label'])} {s['score']:+.2f}" for s in bulls))
    if bears:
        lines.append("🔴 " + " · ".join(f"{esc(s['label'])} {s['score']:+.2f}" for s in bears))
    if not bulls and not bears:
        lines.append("Neutral across sectors")
    wl = ", ".join(f"{w['ticker']}{'↑' if w['side'] == 'call' else '↓'}" for w in watch)
    lines += ["", f"<b>Watchlist from the brain ({len(watch)}):</b> {esc(wl) or 'none'}",
              f"<b>Result:</b> " + (f"{n_buy} BUY signal(s) below ⬇️" if n_buy else
                                    f"no contract passed every gate this hour ({n_checked} checked).")]
    return "\n".join(lines)


def run_cycle(force=False, dry_run=False):
    now = ny_now()
    today = now.date()
    st = load_state()
    slot = None
    if not force:
        due = due_slot(now)
        if due is None:
            log("No hourly scan due now (market closed or between slots).")
            return []
        slot = due.strftime("%Y-%m-%d %H:%M")
        if slot in st["slots"]:
            log(f"Scan for {slot} ET already sent - skipping duplicate run.")
            return []

    tg = Telegram(secret("HUBB_BOT_TOKEN"), secret("HUBB_CHAT_ID") or secret("TELEGRAM_CHAT_ID"), dry_run)
    md = MarketData()
    log("Macro brain: FRED ...")
    macro = build_macro(md, secret("FRED_API_KEY"), md.vix())
    log("News brain: headlines ...")
    news = analyze_news(fetch_news(secret("NEWSAPI_KEY")))
    log(f"  {news['n']} headlines, themes: {', '.join(k for k in news['strength']) or 'none'}")
    universe = {"SPY"} | {s["etf"] for s in SECTORS.values()} | {t for s in SECTORS.values() for t in s["names"]}
    log(f"Price history for {len(universe)} symbols ...")
    bars = md.daily_bars(sorted(universe))
    sectors = score_sectors(macro, news, bars)
    watch = build_watchlist(sectors, news, bars)
    log("Watchlist: " + ", ".join(f"{w['ticker']}({w['side']})" for w in watch))

    results = []
    for item in watch:
        tk, side = item["ticker"], item["side"]
        try:
            df = bars[tk]
            last_day = df.index[-1].date()
            if (today - last_day).days > SETTINGS["max_stale_days"]:
                log(f"  {tk}: stale price data")
                continue
            chains = md.chains(tk, today)
            cands = scan_contracts(df, chains, side, today, macro["r"])
            con = best_contract(cands)
            if con is None:
                log(f"  {tk}: no affordable {side} in range")
                continue
            intra_pts, intra_note = intraday_confirm(md.intraday(tk), side)
            earnings = md.next_earnings(tk)
            sec = sectors[item["sector"]]
            tnews = news["tickers"].get(tk)
            sc = score_signal(item, sec, tnews, con, intra_pts, earnings)
            log(f"  {tk} {side} ${con['strike']:g} {con['expiry']}: score {sc['total']} -> {sc['verdict']} "
                f"(fails: {[k for k, v in sc['gates'].items() if not v]})")
            if sc["verdict"] == "BUY":
                results.append(dict(item=item, sec=sec, tnews=tnews, con=con, sc=sc,
                                    intra_note=intra_note, earnings=earnings))
        except Exception as e:
            log(f"  {tk}: error {e}")

    results.sort(key=lambda r: -r["sc"]["total"])
    fresh = []
    for r_ in results:
        key = f"{r_['item']['ticker']}|{r_['con']['kind']}|{r_['con']['strike']}|{r_['con']['expiry']}"
        if not force and recently_alerted(st, key):
            continue
        r_["key"] = key
        fresh.append(r_)
        if len(fresh) >= SETTINGS["max_alerts_per_run"]:
            break

    if SETTINGS["send_hourly_update"] or fresh:
        tg.text(hourly_update(now, macro, news, sectors, watch, len(fresh), len(watch)))
    for r_ in fresh:
        tk, con, side = r_["item"]["ticker"], r_["con"], r_["item"]["side"]
        png = make_chart(tk, bars[tk], r_["item"]["ta"], con, side,
                         os.path.join(OUT, f"{tk}_{side}_{today}.png"))
        cap = (f"{'🟢' if side == 'call' else '🔴'} <b>BUY {side.upper()} {esc(tk)} ${con['strike']:g}</b> · "
               f"exp {con['expiry']} · ask ${con['ask']:.2f} · score {r_['sc']['total']}/100")
        tg.photo(png, cap)
        tg.text(write_thesis(tk, r_["item"], r_["sec"], r_["tnews"], con, r_["sc"], r_["intra_note"],
                             r_["earnings"], macro))
        st["alerted"][r_["key"]] = ny_now().isoformat()
    if slot:
        st["slots"].append(slot)
    save_state(st)
    log(f"Done: {len(fresh)} alert(s) sent.")
    return fresh


# =============================================================================
# SCHEDULER
# =============================================================================
def next_slot(now=None):
    now = now or ny_now()
    day = now.date()
    for _ in range(10):
        if is_trading_day(day):
            for s in run_slots(day):
                if s > now:
                    return s
        day += dt.timedelta(days=1)
    return None


def run_forever(dry_run=False):
    """Keeps running (Colab / server): one scan every hour while the market is open."""
    log(f"HUBB bot v{SETTINGS['version']} scheduler started (scans at :{SETTINGS['run_minute']:02d} "
        f"past each hour, 9:35-15:35 ET, trading days only)")
    if due_slot():
        run_cycle(dry_run=dry_run)
    while True:
        nxt = next_slot()
        wait = (nxt - ny_now()).total_seconds()
        log(f"Next scan {nxt:%a %b %d %H:%M} ET (in {wait/3600:.1f} h)")
        while wait > 0:
            time.sleep(min(wait, 300))
            wait = (nxt - ny_now()).total_seconds()
        try:
            run_cycle(dry_run=dry_run)
        except Exception as e:
            log(f"scan failed: {e}")


def send_test():
    tg = Telegram(secret("HUBB_BOT_TOKEN"), secret("HUBB_CHAT_ID") or secret("TELEGRAM_CHAT_ID"))
    if tg.dry:
        log("Test message not sent (see the Telegram line above).")
        return False
    return tg.text(f"✅ <b>HUBB Options Buy-Signal Bot v{SETTINGS['version']} is live</b>\n"
                   "Every hour the market is open (9:35 AM-3:35 PM ET) it reads FRED macro data and the day's "
                   "news, builds a watchlist of stocks the backdrop favors, checks the charts and the "
                   "Fourier-vs-IV options edge, and sends BUY CALL / BUY PUT alerts with a chart and a written "
                   "thesis. Tuned for a $500 account. Alert only - never places trades.")


def main():
    ap = argparse.ArgumentParser(description="HUBB options buy-signal bot")
    ap.add_argument("--once", action="store_true", help="one scan if the market is open (GitHub Actions)")
    ap.add_argument("--force", action="store_true", help="scan now even if the market is closed (test)")
    ap.add_argument("--loop", action="store_true", help="run every hour while the market is open")
    ap.add_argument("--dry-run", action="store_true", help="print alerts instead of sending to Telegram")
    ap.add_argument("--test", action="store_true", help="send a Telegram test message")
    args, _ = ap.parse_known_args()
    if args.test:
        sys.exit(0 if send_test() else 1)
    if args.force:
        run_cycle(force=True, dry_run=args.dry_run)
    elif args.once:
        run_cycle(dry_run=args.dry_run)
    else:
        run_forever(dry_run=args.dry_run)


if __name__ == "__main__" and "google.colab" not in sys.modules:
    main()

# =============================================================================
# COLAB CONTROLS (ignored outside Colab)
#   "test"      -> one scan right now, printed below, nothing sent to Telegram
#   "send_test" -> one scan right now, sent to the HUBB Telegram bot
#   "live"      -> scan every hour while the market is open (keep this tab open)
# =============================================================================
COLAB_MODE = "test"
if __name__ == "__main__" and "google.colab" in sys.modules:
    if COLAB_MODE == "test":
        run_cycle(force=True, dry_run=True)
    elif COLAB_MODE == "send_test":
        run_cycle(force=True)
    else:
        run_forever()

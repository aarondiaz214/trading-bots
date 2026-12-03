#!/usr/bin/env python3
# Potter x Fourier options bot - GitHub Actions edition (built from the Colab notebook, cell 2).
# GitHub starts it every 30 min on weekdays; it runs one options market update per slot
# (8:30 AM CT open, then every hour until 3:00 PM CT) and skips slots it already sent.
# Posts ONLY as @potter_and_fourier_bot (Telegram lock). Alert only - places no trades. Not financial advice.
import os, pathlib
_STATE = pathlib.Path(os.environ.get("BOT_STATE_DIR", pathlib.Path(__file__).resolve().parent / "state"))
_STATE.mkdir(parents=True, exist_ok=True)
os.chdir(_STATE)   # state_dir() then resolves to <state>/PotterFourierBot

# =====================================================================
#  POTTER x FOURIER OPTIONS BOT  v2  —  alert-only scanner (places NO trades)
#  Every 30 min in market hours it builds a FRESH list of stocks from
#  market-wide screens, skips names already covered (today's study list +
#  anything scanned recently), and sends only NEW qualifying contracts to
#  Telegram.  Strategy: Sarah Potter ITM directionals (trend on 3 time
#  frames, market agrees, low IV, delta 0.60-0.80, pullback entry) priced
#  by a fat-tailed Fourier (COS/NIG) model with a Natenberg vol forecast.
#  Data: Yahoo Finance (delayed). Not financial advice.
# =====================================================================
import math, time, json, hashlib, io, os, random, traceback, datetime as dt, warnings
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm
warnings.filterwarnings("ignore")
CT = ZoneInfo("America/Chicago")

# (GitHub version: memory is kept in the repo under state/potter and committed after each run)

# ---------------------------- SETTINGS -------------------------------
# Names we already studied on Nov 29 2026 - never scanned again unless removed here.
EXCLUDE = {"AAPL","MSFT","NVDA","AMZN","GOOGL","GOOG","META","TSLA","AMD","AVGO","NFLX","ORCL","CRM",
           "ADBE","INTC","MU","QCOM","PLTR","UBER","DIS","WMT","COST","HD","TGT","NKE","SBUX","MCD",
           "PEP","KO","JPM","BAC","GS","V","MA","AXP","PYPL","XOM","CVX","OXY","UNH","LLY","PFE","MRK",
           "BA","CAT","DE","UPS","HPE","VZ","IBM","CMG","NVO","XYZ","RBLX","DOW","KSS","SNDK","SPCX",
           "HUBB","ANET","ETN","GEV"}
BATCH_SIZE      = 50      # new names checked per 30-minute scan
RESCAN_HOURS    = 48      # a scanned name rests this long before it can be scanned again
ALERT_COOLDOWN_DAYS = 10  # a stock that produced an alert is skipped this long
MIN_PRICE, MIN_MCAP, MIN_AVG_VOL = 10, 2e9, 1_000_000
SCAN_EVERY_MIN = 60 # v3: one options market update + scan per hour (plus one at the 8:30 AM CT open)
MARKET_OPEN_CT, MARKET_CLOSE_CT = (8, 30), (15, 0)
MAX_SCAN_SECONDS = 20 * 60   # hard stop so one scan never overlaps the next
RISK_FREE      = 0.0375
DTE_MIN, DTE_MAX, DTE_TARGET = 30, 60, 45
DELTA_LO, DELTA_HI = 0.60, 0.80
MAX_SPREAD_PCT = 0.10
MIN_OI         = 500
MIN_ADX        = 20
IVHV_MAX       = 1.00
SKEW, EXKURT   = -0.35, 1.5
SEND_ALERTS    = True
ALERT_VERDICTS = ("SIGNAL", "WATCH")
SEND_MARKET_UPDATES = True # hourly market snapshot to Telegram in market hours (+ one at the open)
MARKET_UPDATE_EVERY_MIN = 60
UPDATE_TICKERS = [("SPY", "S&P 500"), ("QQQ", "Nasdaq-100"), ("IWM", "Russell 2000"), ("^VIX", "VIX")]
# NYSE full-day holidays (Dec 2026 - Dec 2027)
HOLIDAYS = {dt.date(2026,12,25), dt.date(2027,1,1), dt.date(2027,1,18), dt.date(2027,2,15),
            dt.date(2027,3,26), dt.date(2027,5,31), dt.date(2027,6,18), dt.date(2027,7,5),
            dt.date(2027,9,6), dt.date(2027,11,25), dt.date(2027,12,24)}

def state_dir():
    d = "/content/drive/MyDrive/PotterFourierBot"
    if os.path.isdir("/content/drive/MyDrive"):
        os.makedirs(d, exist_ok=True); return d
    d = "/content/PotterFourierBot" if os.path.isdir("/content") else "./PotterFourierBot"
    os.makedirs(d, exist_ok=True); return d
STATE_FILE = lambda: os.path.join(state_dir(), "bot_state.json")
LOG_FILE   = lambda: os.path.join(state_dir(), "potter_fourier_journal.csv")

# --------------------------- INDICATORS ------------------------------
def ema(s, n):  return s.ewm(span=n, adjust=False).mean()
def rsi(c, n=14):
    d = c.diff(); up = d.clip(lower=0).ewm(alpha=1/n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1/n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))
def atr(df, n=14):
    pc = df.Close.shift()
    tr = pd.concat([df.High - df.Low, (df.High - pc).abs(), (df.Low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()
def adx(df, n=14):
    up, dn = df.High.diff(), -df.Low.diff()
    pdm = np.where((up > dn) & (up > 0), up, 0.0); ndm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, n)
    pdi = 100 * pd.Series(pdm, df.index).ewm(alpha=1/n, adjust=False).mean() / a
    ndi = 100 * pd.Series(ndm, df.index).ewm(alpha=1/n, adjust=False).mean() / a
    dx = 100 * (pdi - ndi).abs() / (pdi + ndi).replace(0, np.nan)
    return dx.ewm(alpha=1/n, adjust=False).mean(), pdi, ndi
def hv(c, n):
    lr = np.log(c / c.shift()).dropna().tail(n)
    return float(lr.std() * math.sqrt(252))
def weekly(df):
    return df.resample("W-FRI").agg({"Open": "first", "High": "max", "Low": "min",
                                     "Close": "last", "Volume": "sum"}).dropna()
def trend_state(df):
    c = df.Close; e13, e21, e50 = ema(c, 13).iloc[-1], ema(c, 21).iloc[-1], ema(c, 50).iloc[-1]
    px = c.iloc[-1]
    if px > e21 and e13 > e21 > e50: return "up"
    if px < e21 and e13 < e21 < e50: return "down"
    return "flat"

# ------------------------ OPTION MATH --------------------------------
def bs_price(S, K, T, vol, cp, r=RISK_FREE):
    if T <= 0 or vol <= 0: return max(0.0, (S - K) if cp == "C" else (K - S))
    d1 = (math.log(S / K) + (r + 0.5 * vol * vol) * T) / (vol * math.sqrt(T)); d2 = d1 - vol * math.sqrt(T)
    if cp == "C": return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
def bs_delta(S, K, T, vol, cp, r=RISK_FREE):
    d1 = (math.log(S / K) + (r + 0.5 * vol * vol) * T) / (vol * math.sqrt(T))
    return norm.cdf(d1) if cp == "C" else norm.cdf(d1) - 1
def implied_vol(price, S, K, T, cp):
    intrinsic = max(0.0, (S - K) if cp == "C" else (K - S))
    if price <= intrinsic + 1e-4: return np.nan
    try: return brentq(lambda v: bs_price(S, K, T, v, cp) - price, 0.01, 5.0, xtol=1e-6)
    except ValueError: return np.nan
def _nig(vol, T, skew, exkurt):
    var = vol * vol * T
    p2 = 1.0 / (3 * exkurt / skew**2 - 4)
    dg = 3 * (1 + 4 * p2) / exkurt
    alpha = math.sqrt(dg / (var * (1 - p2) ** 2)); beta = math.copysign(math.sqrt(p2), skew) * alpha
    gamma = math.sqrt(alpha**2 - beta**2); delta = dg / gamma
    return alpha, beta, delta
def fourier_fair(S, K, T, vol, cp, r=RISK_FREE, skew=SKEW, exkurt=EXKURT, N=512, L=12):
    """COS (Fourier-cosine) price under a fat-tailed NIG law with variance = vol^2 T."""
    a, b, d = _nig(vol, T, skew, exkurt)
    mu = r * T + d * (math.sqrt(a*a - (b + 1)**2) - math.sqrt(a*a - b*b))
    cf = lambda u: np.exp(1j*u*mu + d*(np.sqrt(a*a - b*b) - np.sqrt(a*a - (b + 1j*u)**2)))
    lo, hi = -L * vol * math.sqrt(T), L * vol * math.sqrt(T)
    k = np.arange(N); u = k * np.pi / (hi - lo); x = math.log(S / K)
    def chi(c, e):
        return (np.cos(u*(e-lo))*np.exp(e) - np.cos(u*(c-lo))*np.exp(c)
                + u*np.sin(u*(e-lo))*np.exp(e) - u*np.sin(u*(c-lo))*np.exp(c)) / (1 + u*u)
    def psi(c, e):
        out = np.empty_like(u); out[0] = e - c
        out[1:] = (np.sin(u[1:]*(e-lo)) - np.sin(u[1:]*(c-lo))) / u[1:]; return out
    V = 2/(hi-lo) * ((chi(0, hi) - psi(0, hi)) if cp == "C" else (-chi(lo, 0) + psi(lo, 0)))
    terms = np.real(cf(u) * np.exp(1j*u*(x - lo))) * V; terms[0] *= 0.5
    return float(K * math.exp(-r*T) * terms.sum())
def forecast_vol(iv, hv20, hv60, hv252):
    hist = 0.5*hv20 + 0.3*hv60 + 0.2*hv252
    return 0.75*hist + 0.25*iv, hist

# --------------------------- DATA LAYER -------------------------------
BACKUP_POOL = """ABBV ABT ACN ADI ADM ADP AEP AFL AIG AMAT AMGN AMT APD APH APO ARM ASML AZO BABA BDX BIIB
BK BKNG BLK BMY BSX BX C CARR CB CCI CDNS CEG CHTR CI CL CMCSA CME CNC COF COP CPRT CRWD CSCO CSX CTAS
CVS DAL DASH DD DDOG DELL DG DHI DHR DKNG DLTR DUK EA EBAY ECL EL ELV EMR ENPH EOG EQIX EXC EXPE F FCX
FDX FI FTNT GD GE GILD GIS GLW GM HAL HCA HLT HON HOOD HSY HUM ICE ILMN INTU ISRG ITW JD JNJ KDP KHC KKR
KLAC KMB KMI KR LEN LIN LMT LOW LRCX LULU LUV LVS LYFT MAR MCHP MCK MDB MDLZ MDT MELI MET MMM MO MPC MRNA
MRVL MS MSCI MSI NEE NEM NET NOC NOW NSC NTAP NUE NXPI OKTA ON ORLY PANW PARA PCAR PDD PG PGR PH PINS
PM PNC PSX PYPL QCOM REGN RIVN ROKU ROST RTX SBUX SCHW SE SHOP SLB SMCI SNAP SNOW SO SPG SPGI SQ STZ
SYK SYY T TEAM TER TFC TJX TMO TMUS TRV TSM TTD TTWO TXN U UAL ULTA UNP USB VLO VRTX WBA WBD WDAY WDC
WFC WM WYNN X ZM ZS AAL ABNB AFRM AI ALB APP BIDU CAVA CCL CELH CHWY COIN CVNA DECK DOCU ELF ETSY EXAS
FSLR GME GRAB HIMS INSM IONQ JBLU KVUE LI LCID MARA MSTR NCLH NIO PATH RCL RDDT RIOT RKLB SOFI TOST
UPST VRT W XPEV ZIM""".split()

class YahooData:
    def __init__(self):
        import yfinance as yf; self.yf = yf; self._t = {}
    def t(self, s):
        if s not in self._t: self._t[s] = self.yf.Ticker(s)
        return self._t[s]
    def _retry(self, fn, tries=3):
        for i in range(tries):
            try: return fn()
            except Exception as e:
                if i == tries - 1: raise
                time.sleep(5 * (i + 1) ** 2)      # back off 5s, 20s (rate limits / network blips)
    def screen_pool(self):
        """Today's movers & liquid names from Yahoo's market-wide screeners."""
        out, yf = {}, self.yf
        def take(quotes, tag):
            for q in quotes or []:
                s = str(q.get("symbol", "")).upper()
                if not s or "^" in s or "=" in s: continue
                if q.get("quoteType", "EQUITY") != "EQUITY": continue
                px = q.get("regularMarketPrice") or 0; cap = q.get("marketCap") or 0
                vol = q.get("averageDailyVolume3Month") or q.get("regularMarketVolume") or 0
                if px >= MIN_PRICE and cap >= MIN_MCAP and vol >= MIN_AVG_VOL:
                    out.setdefault(s, tag)
        for name in ["most_actives", "day_gainers", "day_losers", "most_shorted_stocks",
                     "undervalued_large_caps", "growth_technology_stocks", "undervalued_growth_stocks"]:
            try: take(self._retry(lambda: yf.screen(name, count=100)).get("quotes"), f"screen:{name}")
            except Exception as e: print(f"  screener {name} unavailable ({e})")
        try:
            from yfinance import EquityQuery as EQ
            q = EQ("and", [EQ("eq", ["region", "us"]), EQ("gt", ["intradaymarketcap", MIN_MCAP]),
                           EQ("gt", ["avgdailyvol3m", MIN_AVG_VOL]), EQ("gt", ["intradayprice", MIN_PRICE])])
            for off in (0, 250, 500):
                r = self._retry(lambda: yf.screen(q, sortField="dayvolume", sortAsc=False, size=250, offset=off))
                take(r.get("quotes"), "screen:liquid_us")
        except Exception as e: print(f"  custom screener unavailable ({e})")
        return out
    def index_pool(self):
        """S&P 500 + Nasdaq-100 + S&P 400 constituents (backup source)."""
        import requests
        out = {}
        for url, tag in [("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", "sp500"),
                         ("https://en.wikipedia.org/wiki/Nasdaq-100", "ndx"),
                         ("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies", "sp400")]:
            try:
                html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
                for tb in pd.read_html(io.StringIO(html)):
                    col = next((c for c in tb.columns if str(c).lower() in ("symbol", "ticker")), None)
                    if col is not None and len(tb) > 50:
                        for s in tb[col].astype(str): out.setdefault(s.strip().upper().replace(".", "-"), tag)
                        break
            except Exception as e: print(f"  index list {tag} unavailable ({e})")
        return out
    def daily_bulk(self, syms):
        """One request for many tickers' 2-year daily bars."""
        frames = {}
        try:
            df = self._retry(lambda: self.yf.download(syms, period="2y", interval="1d", group_by="ticker",
                                                      auto_adjust=False, threads=True, progress=False))
            for s in syms:
                try:
                    sub = df[s] if isinstance(df.columns, pd.MultiIndex) else df
                    sub = sub[["Open", "High", "Low", "Close", "Volume"]].dropna()
                    if len(sub): frames[s] = sub
                except Exception: pass
        except Exception as e: print(f"  bulk download failed ({e}); falling back to one-by-one")
        for s in syms:
            if s not in frames:
                try: frames[s] = self.history(s, "2y", "1d")
                except Exception: pass
        return frames
    def history(self, s, period, interval):
        def get():
            df = self.t(s).history(period=period, interval=interval, auto_adjust=False)
            if df is None or df.empty: self._t.pop(s, None); raise RuntimeError(f"Yahoo returned no data for {s}")
            return df
        return self._retry(get)[["Open", "High", "Low", "Close", "Volume"]].dropna()
    def expiries(self, s): return list(self._retry(lambda: self.t(s).options))
    def chain(self, s, exp, cp):
        ch = self._retry(lambda: self.t(s).option_chain(exp)); return (ch.calls if cp == "C" else ch.puts).copy()
    def next_earnings(self, s):
        try:
            cal = self.t(s).calendar
            ed = cal.get("Earnings Date") if isinstance(cal, dict) else cal.loc["Earnings Date"].iloc[0]
            ed = ed[0] if isinstance(ed, (list, tuple)) else ed
            return pd.Timestamp(ed).date()
        except Exception: return None

# --------------------------- STATE ------------------------------------
def load_state():
    try:
        with open(STATE_FILE()) as f: st = json.load(f)
    except Exception: st = {}
    st.setdefault("scanned", {}); st.setdefault("alerted", {}); st.setdefault("alert_syms", {})
    st.setdefault("scan_no", 0)
    return st
def save_state(st):
    now = dt.datetime.now(CT)
    keep = lambda d, days: {k: v for k, v in d.items() if now - dt.datetime.fromisoformat(v) < dt.timedelta(days=days)}
    st["scanned"] = keep(st["scanned"], 30); st["alerted"] = keep(st["alerted"], 60)
    st["alert_syms"] = keep(st["alert_syms"], 60)
    tmp = STATE_FILE() + ".tmp"
    with open(tmp, "w") as f: json.dump(st, f)
    os.replace(tmp, STATE_FILE())             # atomic write - no half-written state

# --------------------------- UNIVERSE ---------------------------------
_pool_cache = {"date": None, "index": {}}
def build_pool(data):
    """Fresh candidates every scan: live screeners first, then index lists, then backup list."""
    pool = {}
    try: pool.update(data.screen_pool())
    except Exception as e: print(f"  screeners failed ({e})")
    today = dt.datetime.now(CT).date()
    if _pool_cache["date"] != today:            # index lists change rarely: fetch once a day
        try: _pool_cache["index"] = data.index_pool(); _pool_cache["date"] = today
        except Exception as e: print(f"  index lists failed ({e})")
    for s, tag in _pool_cache["index"].items(): pool.setdefault(s, tag)
    for s in BACKUP_POOL: pool.setdefault(s, "backup")
    return pool

MOVER_TAGS = {"screen:most_actives", "screen:day_gainers", "screen:day_losers", "screen:most_shorted_stocks"}
def pick_batch(pool, st, now):
    rnd = random.Random(now.strftime("%Y%m%d%H%M"))
    def age_h(ts): return (now - dt.datetime.fromisoformat(ts)).total_seconds() / 3600
    eligible = []
    for s, tag in pool.items():
        if s in EXCLUDE: continue
        if s in st["scanned"] and age_h(st["scanned"][s]) < RESCAN_HOURS: continue
        if s in st["alert_syms"] and age_h(st["alert_syms"][s]) < ALERT_COOLDOWN_DAYS * 24: continue
        never = s not in st["scanned"]
        last = age_h(st["scanned"][s]) if not never else 1e9
        tier = 0 if tag in MOVER_TAGS else 1 if tag.startswith("screen:") else 3 if tag == "backup" else 2
        eligible.append((tier, 0 if never else 1, -round(last), rnd.random(), s))  # today's movers first, then shuffled
    eligible.sort()
    return [e[-1] for e in eligible[:BATCH_SIZE]], len(eligible)

# --------------------------- THE SCAN ---------------------------------
_last_market = {}
def market_gate(data):
    """SPY/QQQ regime. If Yahoo fails, reuse the last good reading, else 'unknown' (blocks SIGNALs)."""
    try:
        out = _market_gate(data); _last_market.clear(); _last_market.update(out); return out
    except Exception as e:
        print(f"  market check failed ({e})")
        if _last_market: return {**_last_market, "regime": _last_market["regime"]}
        return {"SPY": {"px": "n/a"}, "QQQ": {"px": "n/a"}, "VIX": {}, "regime": "unknown"}
def _market_gate(data):
    out = {}
    for s in ["SPY", "QQQ"]:
        d = data.history(s, "1y", "1d"); c = d.Close
        out[s] = {"px": round(float(c.iloc[-1]), 2), "trend": trend_state(d),
                  "above200": bool(c.iloc[-1] > c.rolling(200).mean().iloc[-1])}
    try:
        v = data.history("^VIX", "6mo", "1d").Close
        out["VIX"] = {"px": round(float(v.iloc[-1]), 2), "vs20d": round(float(v.iloc[-1] / v.tail(20).mean()), 2)}
    except Exception: out["VIX"] = {}
    sp, qq = out["SPY"], out["QQQ"]
    if sp["trend"] == qq["trend"] == "up" and sp["above200"]: regime = "bull"
    elif sp["trend"] == qq["trend"] == "down": regime = "bear"
    else: regime = "mixed"
    out["regime"] = regime
    return out

def pick_expiry(data, sym, today, earn):
    best = None
    for e in data.expiries(sym):
        dte = (pd.Timestamp(e).date() - today).days
        if not (DTE_MIN <= dte <= DTE_MAX): continue
        if earn and today <= earn <= pd.Timestamp(e).date(): continue
        if best is None or abs(dte - DTE_TARGET) < abs(best[1] - DTE_TARGET): best = (e, dte)
    return best

def scan_symbol(data, sym, regime, today, d=None):
    notes = []
    if d is None: d = data.history(sym, "2y", "1d")
    if d is None or len(d) < 260: return None, "not enough history"
    c = d.Close; px = float(c.iloc[-1])
    if px < MIN_PRICE: return None, "price too low"
    t_w, t_d = trend_state(weekly(d)), trend_state(d)
    if t_w != t_d or t_d == "flat": return None, f"no trend (W:{t_w} D:{t_d})"
    a, pdi, ndi = adx(d); A, P, Nn = float(a.iloc[-1]), float(pdi.iloc[-1]), float(ndi.iloc[-1])
    if A < MIN_ADX: return None, f"weak trend (ADX {A:.0f})"
    try: h = data.history(sym, "60d", "60m"); t_h = trend_state(h) if len(h) > 60 else t_d
    except Exception: t_h = t_d
    if t_h != t_d: return None, f"hourly disagrees (W:{t_w} D:{t_d} H:{t_h})"
    if t_d == "up" and P > Nn: side = "C"
    elif t_d == "down" and Nn > P: side = "P"
    else: return None, "DI does not confirm"
    R = float(rsi(c).iloc[-1]); ATR = float(atr(d).iloc[-1]); e21 = float(ema(c, 21).iloc[-1])
    hv20, hv60, hv252 = hv(c, 20), hv(c, 60), hv(c, 252)
    earn = data.next_earnings(sym)
    ex = pick_expiry(data, sym, today, earn)
    if not ex: return None, f"no {DTE_MIN}-{DTE_MAX} DTE expiry clear of earnings ({earn})"
    exp, dte = ex; T = dte / 365
    raw = data.chain(sym, exp, side)
    ch = raw[(raw.bid > 0) & (raw.ask > 0)].copy()
    if not ch.empty:
        ch["mid"] = (ch.bid + ch.ask) / 2
    elif "lastPrice" in raw and (raw.lastPrice > 0).any():
        ch = raw[raw.lastPrice > 0].copy(); ch["mid"] = ch.lastPrice; ch["bid"] = ch["ask"] = ch.lastPrice
        notes.append("quotes closed - used last trade, recheck bid/ask")
    else: return None, "no quotes"
    ch["iv"] = [implied_vol(m, px, k, T, side) for m, k in zip(ch["mid"], ch.strike)]
    ch = ch.dropna(subset=["iv"])
    if ch.empty: return None, "could not solve IVs"
    ch["delta"] = [bs_delta(px, k, T, v, side) for k, v in zip(ch.strike, ch.iv)]
    atm_iv = float(ch.iloc[(ch.strike - px).abs().argsort()[:2]].iv.mean())
    fvol, hist = forecast_vol(atm_iv, hv20, hv60, hv252)
    ivhv = atm_iv / hist
    band = ch[(ch.delta.abs() >= DELTA_LO) & (ch.delta.abs() <= DELTA_HI)].copy()
    band["spread_pct"] = (band.ask - band.bid) / band["mid"]
    band = band[(band.spread_pct <= MAX_SPREAD_PCT) & (band.openInterest.fillna(0) >= MIN_OI)]
    if band.empty: return None, "no liquid ITM contract at delta 0.60-0.80"
    o = band.iloc[(band.delta.abs() - 0.70).abs().argsort()[:1]].iloc[0]
    K, mid, ask = float(o.strike), float(o["mid"]), float(o.ask)
    fair = fourier_fair(px, K, T, fvol, side)
    edge = fair - mid
    move = px * atm_iv * math.sqrt(T)
    hi52, lo52 = float(d.High.tail(252).max()), float(d.Low.tail(252).min())
    room = (hi52 - px) if side == "C" else (px - lo52)
    dist21 = (px - e21) / ATR
    stop = e21 - 1.5*ATR if side == "C" else e21 + 1.5*ATR
    gates = {"market": (regime == "bull") if side == "C" else (regime == "bear"),
             "low_iv": ivhv <= IVHV_MAX, "edge": edge >= 0,
             "entry": abs(dist21) <= 1.0 and not (side == "C" and R > 70) and not (side == "P" and R < 30),
             "room": room >= 0.5 * move}
    if not gates["entry"]:  notes.append("extended - wait for pullback to 13/21 EMA")
    if not gates["room"]:   notes.append("near 52-wk " + ("high" if side == "C" else "low"))
    if not gates["market"]: notes.append(f"market regime {regime}")
    if not gates["low_iv"]: notes.append(f"IV rich (IV/HV {ivhv:.2f})")
    if not gates["edge"]:   notes.append(f"overpriced by ${-edge:.2f}")
    verdict = "SIGNAL" if all(gates.values()) else ("WATCH" if gates["low_iv"] and gates["edge"] else "PASS")
    return dict(symbol=sym, side="CALL" if side == "C" else "PUT", verdict=verdict, price=round(px, 2),
                contract=f"{sym} {exp} {K:g}{side}", dte=dte, delta=round(float(o.delta), 2),
                bid=float(o.bid), ask=ask, mid=round(mid, 2), spread_pct=round(float(o.spread_pct)*100, 1),
                oi=int(o.openInterest or 0), atm_iv=round(atm_iv*100, 1), hv_blend=round(hist*100, 1),
                iv_hv=round(ivhv, 2), fcst_vol=round(fvol*100, 1), fourier_fair=round(fair, 2),
                edge=round(edge, 2), edge_pct=round(edge/mid*100, 1), implied_move=round(move, 2),
                adx=round(A, 1), rsi=round(R, 1), ema21=round(e21, 2), stop_underlying=round(stop, 2),
                earnings=str(earn), notes="; ".join(notes)), None

def journal(res, mg, now):
    if res.empty: return
    try: prev = pd.read_csv(LOG_FILE()); last = prev["hash"].iloc[-1]
    except Exception: prev, last = None, "GENESIS"
    out = res.copy(); out.insert(0, "scan_time", now.strftime("%Y-%m-%d %H:%M")); out.insert(1, "regime", mg["regime"])
    hashes = []
    for _, r in out.iterrows():
        last = hashlib.sha256((last + json.dumps(r.astype(str).to_dict(), sort_keys=True)).encode()).hexdigest()
        hashes.append(last)
    out["hash"] = hashes
    (pd.concat([prev, out]) if prev is not None else out).to_csv(LOG_FILE(), index=False)

def run_scan(data=None, now=None, verbose=True):
    """One scan cycle on a FRESH batch of names. Returns (market, results, new_alerts, info)."""
    data = data or YahooData(); now = now or dt.datetime.now(CT); t0 = time.time()
    st = load_state(); st["scan_no"] += 1
    mg = market_gate(data)
    pool = build_pool(data)
    batch, n_elig = pick_batch(pool, st, now)
    if verbose:
        print(f"[{now:%a %b %d %I:%M %p} CT] scan #{st['scan_no']}  market={mg['regime'].upper()}  "
              f"pool={len(pool)}  eligible={n_elig}  scanning {len(batch)} new names")
    daily = data.daily_bulk(batch) if batch else {}
    rows, skipped = [], {}
    for s in batch:
        if time.time() - t0 > MAX_SCAN_SECONDS: skipped[s] = "time limit - next scan"; continue
        try:
            r, why = scan_symbol(data, s, mg["regime"], now.date(), daily.get(s))
            if r: rows.append(r)
            else: skipped[s] = why
            st["scanned"][s] = now.isoformat()
        except Exception as e: skipped[s] = f"error: {str(e)[:80]}"; st["scanned"][s] = now.isoformat()
    res = pd.DataFrame(rows)
    if not res.empty:
        order = {"SIGNAL": 0, "WATCH": 1, "PASS": 2}
        res = res.sort_values(["verdict", "edge_pct"],
                              key=lambda col: col.map(order) if col.name == "verdict" else -col).reset_index(drop=True)
    new = res[res.verdict.isin(ALERT_VERDICTS) & ~res.contract.isin(list(st["alerted"]))] if len(res) else res
    for r in new.itertuples():
        st["alerted"][r.contract] = now.isoformat(); st["alert_syms"][r.symbol] = now.isoformat()
    journal(res, mg, now); save_state(st)
    info = dict(scan_no=st["scan_no"], pool=len(pool), eligible=n_elig, scanned=len(batch),
                seconds=round(time.time() - t0), skipped=skipped,
                frames={s: daily[s] for s in (new.symbol if len(new) else []) if s in daily},
                sources=pd.Series([pool[s].split(":")[0] for s in batch]).value_counts().to_dict() if batch else {})
    return mg, res, new, info

# ---------------------------- ALERTS (Telegram) ------------------------
#  Each scan: one boxed summary message, then one chart + boxed card per pick.
def _secret(name):
    try:
        from google.colab import userdata
        v = userdata.get(name); return v.strip() if v else v
    except Exception:
        return os.environ.get(name)

def _tg(method, data, files=None):
    if not SEND_ALERTS: return False
    import requests
    token, cid = _secret("TELEGRAM_BOT_TOKEN"), _secret("TELEGRAM_CHAT_ID")
    if not token or not cid: print("  (Telegram secrets missing - alert not sent)"); return False
    data = {"chat_id": cid, "parse_mode": "HTML", **data}
    for i in range(3):
        try:
            r = requests.post(f"https://api.telegram.org/bot{token}/{method}", data=data, files=files, timeout=30)
            if r.ok: return True
            print(f"  Telegram error: {r.text[:150]}")
            if r.status_code == 400: return False          # bad formatting won't fix itself
        except Exception as e: print(f"  Telegram send failed ({e})")
        time.sleep(5 * (i + 1))
    return False
def send_telegram(text): return _tg("sendMessage", {"text": text[:4000]})
def send_photo(png, caption): return _tg("sendPhoto", {"caption": caption[:1024]}, files={"photo": ("chart.png", png, "image/png")})

def _pick_fields(r):
    """Everything a card/chart needs, derived from a result or journal row."""
    r = dict(r)
    sym, exp, ks = str(r["contract"]).split()
    side = "C" if ks.endswith("C") else "P"; K = float(ks[:-1])
    px, ask, move = float(r["price"]), float(r["ask"]), float(r["implied_move"])
    return dict(sym=sym, exp=pd.Timestamp(exp), K=K, side=side, call=side == "C", px=px, ask=ask,
                bid=float(r["bid"]), mid=float(r["mid"]), fair=float(r["fourier_fair"]),
                edge_pct=float(r["edge_pct"]), delta=float(r["delta"]), dte=int(r["dte"]),
                iv=float(r["atm_iv"]) / 100, stop=float(r["stop_underlying"]), ema21=float(r["ema21"]),
                move=move, target=px + move if side == "C" else px - move,
                breakeven=K + ask if side == "C" else K - ask,
                verdict=str(r["verdict"]), notes=str(r.get("notes") or "")
                if str(r.get("notes")) != "nan" else "")

def _gates(f):
    n = f["notes"]
    return [("Trend", True), ("Market", "market regime" not in n), ("Low IV", "IV rich" not in n),
            ("Fair price", "overpriced" not in n), ("Entry", "extended" not in n),
            ("Room", "near 52-wk" not in n)]

def make_chart(f, d):
    """Price chart with EMAs, entry zone, stop, strike, breakeven and the expected range to expiry."""
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, matplotlib.dates as mdates
    d = d.copy()
    if getattr(d.index, "tz", None) is not None: d.index = d.index.tz_localize(None)   # Yahoo dates are tz-aware
    c_full = d.Close
    e13, e21, e50 = ema(c_full, 13), ema(c_full, 21), ema(c_full, 50)
    d = d.tail(130); c = d.Close; e13, e21, e50 = e13.loc[d.index], e21.loc[d.index], e50.loc[d.index]
    up, green, red, purple, orange, grey = f["call"], "#1a9850", "#d73027", "#6a3d9a", "#ff7f00", "#888888"
    accent = green if up else red
    fig = plt.figure(figsize=(9, 7.2), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[3.3, 1], width_ratios=[1.25, 1], hspace=0.32, wspace=0.08)
    ax = fig.add_subplot(gs[0, :]); bx = fig.add_subplot(gs[1, 0]); gx = fig.add_subplot(gs[1, 1])
    # price + averages
    ax.plot(c.index, c, color="#222222", lw=1.8, label="Stock price")
    ax.plot(e13.index, e13, color="#4daf4a", lw=1, alpha=.8, label="13 EMA")
    ax.plot(e21.index, e21, color="#377eb8", lw=1.4, label="21 EMA")
    ax.plot(e50.index, e50, color=grey, lw=1, ls="--", label="50 EMA")
    # expected range cone (market's 1 standard deviation) out to expiry
    last = c.index[-1]; days = pd.bdate_range(last, f["exp"])
    t = np.arange(len(days)) / 252
    ax.fill_between(days, f["px"] * np.exp(-f["iv"] * np.sqrt(t)), f["px"] * np.exp(f["iv"] * np.sqrt(t)),
                    color=accent, alpha=.10, label="Expected range to expiry")
    # entry zone (between 13 and 21 EMA, Potter pullback)
    lo, hi = sorted([float(e13.iloc[-1]), float(e21.iloc[-1])])
    ax.axhspan(lo, hi, xmin=0.62, xmax=1, color="#377eb8", alpha=.15, label="Entry zone (pullback)")
    span_end = days[-1] if len(days) else last
    for y, col, ls, txt in [(f["stop"], red, "-", "STOP"), (f["K"], purple, "--", "STRIKE"),
                            (f["breakeven"], orange, ":", "BREAKEVEN"), (f["target"], green, ":", "TARGET")]:
        ax.axhline(y, color=col, ls=ls, lw=1.2, alpha=.9)
        ax.annotate(f"{txt} ${y:,.2f}", xy=(span_end, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=9, color=col, fontweight="bold", annotation_clip=False)
    ax.scatter([last], [f["px"]], color=accent, s=60, zorder=5)
    ax.annotate(f"${f['px']:,.2f}", xy=(last, f["px"]), xytext=(-8, 10), textcoords="offset points",
                ha="right", fontsize=10, fontweight="bold", color=accent,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=.85))
    ax.set_xlim(c.index[0], span_end + pd.Timedelta(days=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d")); ax.grid(alpha=.25)
    ax.legend(loc="upper left", fontsize=8, ncol=3, framealpha=.9)
    word = "CALL" if up else "PUT"
    ax.set_title(f"BUY {word}  {f['sym']}  {f['exp']:%b %d %Y}  ${f['K']:g}   —   {f['verdict']}",
                 fontsize=14, fontweight="bold", color=accent, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    # option price vs our fair value
    vals = [f["mid"], f["fair"]]; cols = ["#bbbbbb", green if f["fair"] >= f["mid"] else red]
    bars = bx.barh(["Market price", "Our fair value"], vals, color=cols, height=.55)
    for b, v in zip(bars, vals):
        bx.text(v, b.get_y() + b.get_height() / 2, f"  ${v:,.2f}", va="center", fontsize=10, fontweight="bold")
    bx.set_xlim(0, max(vals) * 1.35); bx.invert_yaxis()
    bx.set_title(("Option looks CHEAP" if f["edge_pct"] >= 0 else "Option looks PRICEY") + f"  ({f['edge_pct']:+.1f}%)",
                 fontsize=11, fontweight="bold", loc="left", color=cols[1])
    bx.spines[["top", "right"]].set_visible(False); bx.tick_params(axis="x", labelsize=8)
    # checklist
    gx.axis("off"); gx.set_title("Checklist", fontsize=11, fontweight="bold", loc="left")
    for i, (name, ok) in enumerate(_gates(f)):
        gx.text(0.02 + (i // 3) * 0.5, 0.78 - (i % 3) * 0.3, ("✔ " if ok else "✘ ") + name,
                fontsize=11, fontweight="bold", color=green if ok else red, transform=gx.transAxes)
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight", facecolor="white"); plt.close(fig)
    return buf.getvalue()

def card_caption(f):
    import html
    word = "CALL" if f["call"] else "PUT"
    if f["verdict"] == "SIGNAL":
        head = f"{'🟢' if f['call'] else '🔴'} <b>BUY {word} — SIGNAL</b> (every gate passed)"
    else:
        head = f"🟡 <b>BUY {word} — WATCH</b> (good price, wait for the setup)"
    rows = [f"{f['sym']}  {f['exp']:%b %d %Y}  ${f['K']:g} {word}",
            "─" * 30,
            f"{'Stock price':<15}${f['px']:,.2f}",
            f"{'Option bid/ask':<15}${f['bid']:,.2f} / ${f['ask']:,.2f}",
            f"{'Fair value':<15}${f['fair']:,.2f} ({f['edge_pct']:+.1f}%)",
            f"{'Delta':<15}{f['delta']:+.2f}",
            f"{'Breakeven':<15}${f['breakeven']:,.2f}",
            f"{'Target':<15}${f['target']:,.2f}",
            f"{'Stop (stock)':<15}${f['stop']:,.2f}",
            f"{'Expires in':<15}{f['dte']} days"]
    box = "<pre>" + html.escape("\n".join(rows)) + "</pre>"
    why = ""
    if f["notes"]:
        why = "\n<blockquote>⏳ " + html.escape(f["notes"].replace("; ", "\n⏳ ")) + "</blockquote>"
    return f"{head}\n{box}{why}"

def alert(mg, new, info, now, data=None, frames=None, max_cards=6):
    import html
    n_sig = int((new.verdict == "SIGNAL").sum()) if len(new) else 0
    n_w = int((new.verdict == "WATCH").sum()) if len(new) else 0
    rows = [f"{'Scan':<12}#{info['scan_no']} · {now:%a %b %d %I:%M %p} CT",
            f"{'Market':<12}{str(mg.get('regime', '?')).upper()}",
            f"{'Checked':<12}{info['scanned']} new stocks (pool {info['pool']})",
            f"{'New picks':<12}{len(new)}  ({n_sig} SIGNAL · {n_w} WATCH)"]
    title = "📊 <b>Potter × Fourier scan</b>"
    summary = f"{title}\n<pre>{html.escape(chr(10).join(rows))}</pre>"
    if len(new) == 0:
        return send_telegram(summary + "\nNo new contracts met the criteria.")
    send_telegram(summary)
    data = data or YahooData(); frames = frames or {}
    for _, r in new.head(max_cards).iterrows():
        f = _pick_fields(r)
        try:
            d = frames.get(f["sym"])
            if d is None or len(d) < 60: d = data.history(f["sym"], "1y", "1d")
            ok = send_photo(make_chart(f, d), card_caption(f))
        except Exception as e:
            print(f"  chart failed for {f['sym']} ({e}) - sending text card"); ok = False
        if not ok: send_telegram(card_caption(f))
    if len(new) > max_cards: send_telegram(f"…plus {len(new) - max_cards} more in the notebook table.")
    return True

# ------------------------ HOURLY MARKET UPDATE -------------------------
# Every hour in market hours (and once at the open) the bot sends a market
# snapshot plus the status of every pick alerted in the last 10 days.
def _quote(data, s):
    c = data.history(s, "3mo", "1d").Close
    px, prev = float(c.iloc[-1]), float(c.iloc[-2])
    return px, (px / prev - 1) * 100

def _open_picks(data, st, now, max_rows=15):
    """One line per contract alerted in the last ALERT_COOLDOWN_DAYS days: entry vs now, target/stop status."""
    try: j = pd.read_csv(LOG_FILE())
    except Exception: return []
    cutoff = now - dt.timedelta(days=ALERT_COOLDOWN_DAYS)
    live = {k for k, v in st.get("alerted", {}).items() if dt.datetime.fromisoformat(v) >= cutoff}
    j = j[j.contract.isin(live) & j.verdict.isin(ALERT_VERDICTS)].drop_duplicates("contract", keep="first")
    lines = []
    for _, r in j.tail(max_rows).iterrows():
        try:
            f = _pick_fields(r)
            if f["exp"].date() < now.date(): continue
            px_now, _ = _quote(data, f["sym"])
            gain = (px_now / f["px"] - 1) * 100 * (1 if f["call"] else -1)
            hit_t = px_now >= f["target"] if f["call"] else px_now <= f["target"]
            hit_s = px_now <= f["stop"] if f["call"] else px_now >= f["stop"]
            icon = "🎯" if hit_t else "🛑" if hit_s else "⏳"
            lines.append(f"{f['sym']:<5}{'C' if f['call'] else 'P'} {f['px']:>7.2f}→{px_now:<7.2f}{gain:+5.1f}% {icon}")
        except Exception as e:
            print(f"  pick status failed ({e})")
    return lines

def market_update(data=None, now=None):
    """Send the hourly market snapshot (indexes, VIX, regime, open picks) to Telegram."""
    import html
    data = data or YahooData(); now = now or dt.datetime.now(CT)
    mg = market_gate(data)
    rows = []
    for s, name in UPDATE_TICKERS:
        try:
            px, chg = _quote(data, s)
            rows.append(f"{name:<13}{px:>9,.2f} {'▲' if chg >= 0 else '▼'}{abs(chg):5.2f}%")
        except Exception:
            rows.append(f"{name:<13}{'n/a':>9}")
    regime = str(mg.get("regime", "unknown")).upper()
    meaning = {"BULL": "calls allowed", "BEAR": "puts allowed",
               "MIXED": "WATCH only", "UNKNOWN": "data issue"}.get(regime, "")
    rows += ["─" * 30, f"{'Regime':<13}{regime} · {meaning}"]
    msg = (f"🕐 <b>Potter × Fourier market update</b> · {now:%a %b %d %I:%M %p} CT\n"
           f"<pre>{html.escape(chr(10).join(rows))}</pre>")
    picks = _open_picks(data, load_state(), now)
    if picks:
        msg += (f"\n📋 <b>Open picks</b> (last {ALERT_COOLDOWN_DAYS} days · stock entry → now)\n"
                f"<pre>{html.escape(chr(10).join(picks))}</pre>")
    else:
        msg += "\n📋 No open picks right now."
    nxt = now.replace(minute=0, second=0, microsecond=0) + dt.timedelta(minutes=MARKET_UPDATE_EVERY_MIN)
    msg += (f"\nNext update {nxt:%I:%M %p} CT" if in_session(now) and in_session(nxt)
            else "\nNext update at the next market open (8:30 AM CT)")
    return send_telegram(msg)

# ---------------------------- SCHEDULER --------------------------------
def is_trading_day(d): return d.weekday() < 5 and d not in HOLIDAYS
def in_session(now):
    o = now.replace(hour=MARKET_OPEN_CT[0], minute=MARKET_OPEN_CT[1], second=0, microsecond=0)
    c = now.replace(hour=MARKET_CLOSE_CT[0], minute=MARKET_CLOSE_CT[1], second=0, microsecond=0)
    return is_trading_day(now.date()) and o <= now <= c
def next_slot(now):
    """Next :00/:30 time inside market hours."""
    t = now.replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    while True:
        if t.minute % SCAN_EVERY_MIN == 0 and in_session(t): return t
        t += dt.timedelta(minutes=1)

def run_forever(data=None, verbose=True):
    from IPython.display import clear_output, display
    data = data or YahooData()
    send_telegram(f"🤖 Potter x Fourier bot started · state saved in {state_dir()}\n"
                  f"First scan: {next_slot(dt.datetime.now(CT)):%a %b %d %I:%M %p} CT · then every {SCAN_EVERY_MIN} min until 3:00 PM CT · "
                  f"🕐 market update every hour (+ one at the open)")
    fails = 0
    while True:
        nxt = next_slot(dt.datetime.now(CT))
        print(f"Next scan {nxt:%a %b %d %I:%M %p} CT")
        while dt.datetime.now(CT) < nxt:
            time.sleep(min(60, max(1, (nxt - dt.datetime.now(CT)).total_seconds())))
        now = dt.datetime.now(CT)
        if SEND_MARKET_UPDATES and (nxt.minute % MARKET_UPDATE_EVERY_MIN == 0 or (nxt.hour, nxt.minute) == MARKET_OPEN_CT):
            try: market_update(data, now)
            except Exception as e: print(f"  market update failed ({e})")
        try:
            mg, res, new, info = run_scan(data, now, verbose)
            clear_output(wait=True)
            print(f"Scan #{info['scan_no']} {now:%I:%M %p} CT · market {mg['regime']} · "
                  f"{info['scanned']} names in {info['seconds']}s · {len(new)} new alerts · sources {info['sources']}")
            if len(res): display(res[["verdict","side","contract","delta","bid","ask","fourier_fair","edge_pct","notes"]])
            alert(mg, new, info, now, data, info.get("frames")); fails = 0
            if now.hour == MARKET_CLOSE_CT[0] and now.minute == MARKET_CLOSE_CT[1]:
                send_telegram("🔔 Market closed - bot is idle until the next trading day's open.")
        except Exception as e:
            fails += 1
            msg = f"⚠️ Scan error ({fails} in a row): {str(e)[:300]}"
            print(msg); traceback.print_exc(); send_telegram(msg)
            if fails >= 3: data = YahooData(); time.sleep(60)    # rebuild the data connection

# =====================================================================
# v3 (Nov 30 2026) - HOURLY OPTIONS MARKET UPDATE  (overrides the scheduler above)
# Objective: at the open and every hour until 3:00 PM CT on trading days, send
# the "potter and fourier" Telegram bot an options market update: options flow
# across the market (call/put volume, put/call ratio, unusual activity where
# volume beats open interest), then every option that meets the Potter x Fourier
# rules with its chart, its card and a written thesis for why to buy it.
# Option data: Yahoo Finance option chains (delayed). Barchart and Market
# Chameleon are linked in every thesis for a manual check; the bot does not
# pull data from those sites. Alert only - places no trades. Not financial advice.
# =====================================================================
FLOW_NAMES = 60          # stocks whose option chains are read for the flow summary each hour
FLOW_EXPIRIES = 2        # nearest expirations read per stock
FLOW_MAX_SECONDS = 8 * 60
UNUSUAL_VOL_OI = 1.25    # contract volume / open interest that counts as unusual
UNUSUAL_MIN_VOL = 500
MOVER_TAGS.add("flow:unusual")   # names with unusual flow get scanned first

NL, D = chr(10), "$"   # newline and dollar sign (kept out of string literals)

def _k(x):
    x = float(x)
    return f"{x/1e6:.1f}M" if x >= 1e6 else f"{x/1e3:.1f}k" if x >= 1e3 else f"{x:.0f}"

_build_pool_raw = build_pool
_live_pool = {"t": 0.0, "pool": {}}
def build_pool(data):
    """Same universe as before, cached 15 min so the flow read and the scan share one list."""
    if time.time() - _live_pool["t"] > 900 or not _live_pool["pool"]:
        _live_pool["pool"] = _build_pool_raw(data); _live_pool["t"] = time.time()
    return dict(_live_pool["pool"])

def option_flow(data, sym, today):
    """Today's call/put volume and unusual contracts on the nearest expirations of one stock."""
    exps = [e for e in data.expiries(sym) if pd.Timestamp(e).date() >= today][:FLOW_EXPIRIES]
    calls = puts = 0.0
    unusual = []
    for e in exps:
        ch = data._retry(lambda: data.t(sym).option_chain(e))
        for cp, df in (("C", ch.calls), ("P", ch.puts)):
            v, oi = df.volume.fillna(0), df.openInterest.fillna(0)
            if cp == "C": calls += float(v.sum())
            else: puts += float(v.sum())
            hit = df[(v >= UNUSUAL_MIN_VOL) & (v >= UNUSUAL_VOL_OI * oi.clip(lower=1))]
            for _, r in hit.iterrows():
                vol = float(r.volume)
                o = 0.0 if pd.isna(r.openInterest) else float(r.openInterest)
                last = 0.0 if pd.isna(r.lastPrice) else float(r.lastPrice)
                unusual.append(dict(symbol=sym, side=cp, label=f"{sym} {pd.Timestamp(e):%m/%d} {r.strike:g}{cp}",
                                    vol=vol, oi=o, ratio=vol / max(o, 1.0), premium=vol * last * 100))
    unusual.sort(key=lambda u: -u["premium"])
    return dict(calls=calls, puts=puts, pc=(puts / calls) if calls else 9.99, unusual=unusual)

def market_flow(data, now):
    """Options flow across today's most active / moving stocks."""
    pool = build_pool(data)
    rank = lambda s: 0 if pool[s] in MOVER_TAGS else 1 if pool[s].startswith("screen:") else 2
    names = [s for s in sorted(pool, key=rank) if s not in EXCLUDE][:FLOW_NAMES]
    stats, t0 = {}, time.time()
    for s in names:
        if time.time() - t0 > FLOW_MAX_SECONDS: break
        try: stats[s] = option_flow(data, s, now.date())
        except Exception as e: print(f"  flow {s} skipped ({str(e)[:60]})")
    unusual = sorted([u for v in stats.values() for u in v["unusual"]], key=lambda u: -u["premium"])
    for s in {u["symbol"] for u in unusual}:
        if s in _live_pool["pool"]: _live_pool["pool"][s] = "flow:unusual"
    return dict(stats=stats, unusual=unusual)

def write_thesis(f, r, fl, mg):
    """Plain-English reason to buy, built from the same numbers the rules used."""
    r = dict(r); call = f["call"]; side = "CALL" if call else "PUT"; way = "up" if call else "down"
    regime = str(mg.get("regime", "unknown")).lower()
    mkt_ok = regime == ("bull" if call else "bear")
    ivhv, edge = float(r["iv_hv"]), float(r["edge_pct"])
    e21 = float(r["ema21"]); away = (f["px"] / e21 - 1) * 100
    earn = str(r.get("earnings"))
    earn = "none found before expiry" if earn in ("None", "nan", "") else f"{earn} (contract expires before it)"
    pts = [
        f"📈 <b>Trend</b>: weekly, daily and hourly charts all point {way}; ADX {float(r['adx']):.0f} (20+ = a real trend).",
        f"🌐 <b>Market</b>: regime {regime.upper()} - " + (f"it backs a {side.lower()}." if mkt_ok else "it doesn't back this side yet, so wait for it."),
        f"🌡 <b>Volatility</b>: IV {r['atm_iv']}% vs our {r['hv_blend']}% historical blend (IV/HV {ivhv:.2f}) - "
        + ("options are cheap, which favors buying." if ivhv <= 1 else "options are rich, which hurts buyers."),
        f"🧮 <b>Fair value</b>: fat-tailed Fourier model {D}{f['fair']:,.2f} vs {D}{f['mid']:,.2f} market ({edge:+.1f}%) - "
        + ("we'd pay below our value." if edge >= 0 else "we'd be overpaying."),
    ]
    if fl:
        same = [u for u in fl.get("unusual", []) if u["side"] == ("C" if call else "P")]
        txt = f"🔥 <b>Options flow</b>: {_k(fl['calls'])} calls vs {_k(fl['puts'])} puts today (put/call {fl['pc']:.2f})"
        if same:
            u = same[0]
            txt += f"; unusual {u['label']} traded {_k(u['vol'])} vs {_k(u['oi'])} open interest ({u['ratio']:.1f}x)"
        agrees = bool(same) or (fl["pc"] < 0.8 if call else fl["pc"] > 1.0)
        pts.append(txt + (" - flow agrees." if agrees else " - flow doesn't confirm yet."))
    pts += [
        f"🎯 <b>Entry</b>: stock is {away:+.1f}% from its 21 EMA ({D}{e21:,.2f}), RSI {float(r['rsi']):.0f} - "
        + ("a pullback entry." if "extended" not in f["notes"] else "extended, wait for a pullback."),
        f"📋 <b>Plan</b>: delta {f['delta']:+.2f} moves like ~{abs(f['delta'])*100:.0f} shares. Target {D}{f['target']:,.2f} "
        f"(1 expected move); exit if the stock closes past {D}{f['stop']:,.2f}; breakeven {D}{f['breakeven']:,.2f} at expiry. "
        "Scale out in thirds, don't roll losers.",
        f"⚠️ <b>What kills it</b>: a close past the stop, the market regime flipping, or IV jumping before entry. Earnings: {earn}.",
    ]
    sym = f["sym"]
    links = (f'Check it: <a href="https://www.barchart.com/stocks/quotes/{sym}/options">Barchart</a> · '
             f'<a href="https://marketchameleon.com/Overview/{sym}/OptionSummary/">Market Chameleon</a>')
    head = f"💡 <b>Why buy the {sym} {f['exp']:%b %d} {D}{f['K']:g} {side}?</b>"
    return NL.join([head] + pts + [links, "<i>Rule-generated thesis · alert only · not financial advice</i>"])

def send_options_update(mg, new, info, flow, now, data):
    """Hourly summary: market, options flow, unusual activity, and how many picks follow."""
    import html
    fl = flow["stats"]
    calls = sum(v["calls"] for v in fl.values()); puts = sum(v["puts"] for v in fl.values())
    pc = puts / calls if calls else float("nan")
    lean = "bullish lean" if pc < 0.7 else "bearish lean" if pc > 1.0 else "neutral"
    regime = str(mg.get("regime", "unknown")).upper()
    meaning = {"BULL": "calls allowed", "BEAR": "puts allowed", "MIXED": "WATCH only", "UNKNOWN": "data issue"}.get(regime, "")
    rows = [f"{'Market':<13}{regime} · {meaning}"]
    for s, name in [("SPY", "SPY"), ("QQQ", "QQQ"), ("^VIX", "VIX")]:
        try:
            px, chg = _quote(data, s)
            rows.append(f"{name:<13}{px:>9,.2f} {'▲' if chg >= 0 else '▼'}{abs(chg):.2f}%")
        except Exception: pass
    rows += ["─" * 30, f"{'Options read':<13}{len(fl)} stocks", f"{'Call volume':<13}{_k(calls)}",
             f"{'Put volume':<13}{_k(puts)}", f"{'Put/Call':<13}{pc:.2f} · {lean}"]
    msg = f"📊 <b>Potter × Fourier options update</b> · {now:%a %b %d %I:%M %p} CT{NL}<pre>{html.escape(chr(10).join(rows))}</pre>"
    un, seen = [], {}   # top 8 by dollars traded, max 2 contracts per stock
    for u in flow["unusual"]:
        if seen.get(u["symbol"], 0) < 2: un.append(u); seen[u["symbol"]] = seen.get(u["symbol"], 0) + 1
        if len(un) == 8: break
    if un:
        lines = [f"{u['label']:<17}{_k(u['vol']):>6} {u['ratio']:>4.1f}x {D}{_k(u['premium'])}" for u in un]
        msg += f"{NL}🔥 <b>Unusual options activity</b> (volume · vol/OI · $ traded){NL}<pre>{html.escape(chr(10).join(lines))}</pre>"
    big = {s: v for s, v in fl.items() if v["calls"] + v["puts"] >= 2000}
    if big:
        bull = sorted(big, key=lambda s: big[s]["pc"])[:3]; bear = sorted(big, key=lambda s: -big[s]["pc"])[:3]
        msg += NL + "📈 Call-heavy: " + ", ".join(f"{s} ({big[s]['pc']:.2f})" for s in bull)
        msg += NL + "📉 Put-heavy: " + ", ".join(f"{s} ({big[s]['pc']:.2f})" for s in bear)
    n_sig = int((new.verdict == "SIGNAL").sum()) if len(new) else 0
    if len(new):
        msg += f"{NL}{NL}✅ <b>{len(new)} option(s) meet the Potter × Fourier rules</b> ({n_sig} SIGNAL · {len(new) - n_sig} WATCH) - chart + thesis below."
    else:
        msg += f"{NL}{NL}⏸ No option met every Potter × Fourier rule this hour ({info['scanned']} stocks checked)."
    msg += f"{NL}Next update {next_slot(now):%a %I:%M %p} CT"
    return send_telegram(msg)

def send_picks(new, flow, mg, data, frames, now, max_cards=6):
    """For each pick: chart + boxed card, then the written thesis."""
    frames = frames or {}
    for _, r in new.head(max_cards).iterrows():
        f = _pick_fields(r)
        try:
            d = frames.get(f["sym"])
            if d is None or len(d) < 60: d = data.history(f["sym"], "1y", "1d")
            ok = send_photo(make_chart(f, d), card_caption(f))
        except Exception as e:
            print(f"  chart failed for {f['sym']} ({e}) - sending text card"); ok = False
        if not ok: send_telegram(card_caption(f))
        fl = flow["stats"].get(f["sym"])
        if fl is None:
            try: fl = option_flow(data, f["sym"], now.date())
            except Exception: fl = None
        _tg("sendMessage", {"text": write_thesis(f, r, fl, mg)[:4000], "disable_web_page_preview": True})
    if len(new) > max_cards: send_telegram(f"…plus {len(new) - max_cards} more in the notebook table.")

def hourly_update(data=None, now=None, verbose=True, send=True):
    """One full cycle: options flow -> Potter x Fourier scan -> Telegram update + picks."""
    data = data or YahooData(); now = now or dt.datetime.now(CT)
    flow = market_flow(data, now)
    mg, res, new, info = run_scan(data, now, verbose)
    if send:
        send_options_update(mg, new, info, flow, now, data)
        send_picks(new, flow, mg, data, info.get("frames"), now)
    return mg, res, new, info, flow

def next_slot(now):
    """Next update time: the 8:30 AM CT open, then every hour on the hour until 3:00 PM CT."""
    t = now.replace(second=0, microsecond=0) + dt.timedelta(minutes=1)
    while True:
        if in_session(t) and (t.minute % SCAN_EVERY_MIN == 0 or (t.hour, t.minute) == MARKET_OPEN_CT): return t
        t += dt.timedelta(minutes=1)

def run_forever(data=None, verbose=True):
    from IPython.display import clear_output, display
    data = data or YahooData()
    send_telegram(f"🤖 Potter × Fourier bot v3 started · options market update at the open and every hour until 3:00 PM CT{NL}"
                  f"First update: {next_slot(dt.datetime.now(CT)):%a %b %d %I:%M %p} CT")
    fails = 0
    while True:
        nxt = next_slot(dt.datetime.now(CT))
        print(f"Next update {nxt:%a %b %d %I:%M %p} CT")
        while dt.datetime.now(CT) < nxt:
            time.sleep(min(60, max(1, (nxt - dt.datetime.now(CT)).total_seconds())))
        now = dt.datetime.now(CT)
        try:
            mg, res, new, info, flow = hourly_update(data, now, verbose)
            clear_output(wait=True)
            print(f"Update {now:%I:%M %p} CT · market {mg['regime']} · flow on {len(flow['stats'])} stocks · "
                  f"{len(flow['unusual'])} unusual contracts · {info['scanned']} stocks scanned · {len(new)} new picks")
            if len(res): display(res[["verdict","side","contract","delta","bid","ask","fourier_fair","edge_pct","notes"]])
            fails = 0
            if (nxt.hour, nxt.minute) == MARKET_CLOSE_CT:
                send_telegram("🔔 Market closed - next options update at the next open (8:30 AM CT).")
        except Exception as e:
            fails += 1
            msg = f"⚠️ Update error ({fails} in a row): {str(e)[:300]}"
            print(msg); traceback.print_exc(); send_telegram(msg)
            if fails >= 3: data = YahooData(); time.sleep(60)

# =====================================================================
# TELEGRAM LOCK (Nov 30 2026): this notebook posts ONLY as @potter_and_fourier_bot.
# Before any message it asks Telegram which bot the token belongs to and refuses
# to send if it is anything else (e.g. @swing_reversal_qubo_bot). Potter x Fourier
# and Swing-Reversal x QUBO are separate bots with separate objectives.
# =====================================================================
OWN_BOT_USERNAME = "potter_and_fourier_bot"
_verified_bots = {}
def _is_own_bot(token):
    import requests
    if token not in _verified_bots:
        try:
            _verified_bots[token] = requests.get(f"https://api.telegram.org/bot{token}/getMe", timeout=15).json()["result"]["username"]
        except Exception as e:
            print(f"  Could not confirm which bot the token belongs to ({type(e).__name__}): not sent"); return False
    if _verified_bots[token].lower() != OWN_BOT_USERNAME:
        print(f"  BLOCKED: TELEGRAM_BOT_TOKEN belongs to @{_verified_bots[token]}, not @{OWN_BOT_USERNAME}. Nothing sent."); return False
    return True

_tg_unlocked = _tg
def _tg(method, data, files=None):
    token = _secret("TELEGRAM_BOT_TOKEN")
    if token and not _is_own_bot(token): return False
    return _tg_unlocked(method, data, files)


# ---------------------------- GITHUB ENTRY POINT ----------------------------
def current_slot(now):
    """Latest scheduled update time <= now: 8:30 AM CT open, then 9:00 ... 3:00 PM CT on the hour."""
    slots = [now.replace(hour=MARKET_OPEN_CT[0], minute=MARKET_OPEN_CT[1], second=0, microsecond=0)]
    slots += [now.replace(hour=h, minute=0, second=0, microsecond=0) for h in range(9, MARKET_CLOSE_CT[0] + 1)]
    past = [s for s in slots if s <= now]
    return past[-1] if past else None

if __name__ == '__main__':
    import sys, pathlib
    now = dt.datetime.now(CT)
    if '--test' in sys.argv:
        ok = send_telegram('✅ <b>Potter × Fourier bot now runs on GitHub</b>' + NL +
                           'Options market update at the 8:30 AM CT open and every hour until 3:00 PM CT on trading days. '
                           'No Mac, Colab or Terminal needed.')
        print('Telegram test sent:', ok); sys.exit(0 if ok else 1)
    force = '--force' in sys.argv
    slot = current_slot(now)
    if not force and (slot is None or not is_trading_day(now.date()) or (now - slot).total_seconds() > 50 * 60):
        print(f'{now:%a %b %d %I:%M %p} CT - no update due'); sys.exit(0)
    done_file = pathlib.Path(state_dir()) / 'last_slot.txt'
    key = slot.isoformat() if slot else now.isoformat()
    if not force and done_file.exists() and done_file.read_text().strip() == key:
        print(f'slot {slot:%I:%M %p} CT already sent - skipped'); sys.exit(0)
    try:
        mg, res, new, info, flow = hourly_update(now=now)
        print(now.strftime('%a %I:%M %p'), 'CT - market', mg['regime'], '- options flow on', len(flow['stats']), 'stocks -', len(new), 'new picks')
        if slot and (slot.hour, slot.minute) == MARKET_CLOSE_CT:
            send_telegram('🔔 Market closed - next options update at the next open (8:30 AM CT).')
    except Exception as e:
        traceback.print_exc(); send_telegram(f'⚠️ Update error: {str(e)[:300]}')
    finally:
        done_file.write_text(key)

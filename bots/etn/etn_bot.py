"""
ETN OPTIONS SCANNER  -  ALERT ONLY  (Aaron's "ETN" strategy: Natenberg x QML-Fourier)
====================================================================================
This program NEVER places trades. It scans, decides DO / DUNNO / DON'T, and sends you
the trades that meet the criteria. You decide and place any trade yourself.

Strategy ("ETN" is the strategy name, not a ticker):
  * Sheldon Natenberg, Option Volatility & Pricing (2nd ed.)
      - forecast vol = weighted historical vol (window nearest the option's life weighted
        most), blended 75/25 with implied vol; a conservative forecast uses only the
        100-day window, so the edge must survive volatility calming down
      - options cheap vs BOTH forecasts -> long strangle (positive vega)
        options rich vs BOTH forecasts  -> short iron butterfly (negative vega, defined risk)
        forecasts disagree               -> no trade
      - IV rises before earnings and collapses after -> skip earnings inside the window
  * Alonso, Leitao & Vazquez, arXiv:2510.19494 (QML Fourier option pricing)
      - price every leg as a Fourier-cosine series (COS) under OUR fat-tailed forecast
        distribution (Merton jumps); the gap to the market's price is the edge
Gates: 1 data (live two-sided quotes) | 2 event (no earnings before expiry) |
       3 vol edge | 4 price edge (after paying the spread) | 5 liquidity.
Account size is NOT checked (alert-only).

Schedule: every 15 minutes, Monday-Friday, 9:30 AM - 4:00 PM Eastern (8:30-3:00 Central).
Alerts: private ntfy feed (name kept in the ETN_NTFY_TOPIC secret) + Mac popup. Each trade alerts once a day.
Educational software, not financial advice. Options can lose 100% of premium.
"""
import json, math, os, time, hashlib, argparse, datetime as dt
from zoneinfo import ZoneInfo
import numpy as np

try:
    from scipy.stats import norm
    _cdf = norm.cdf
except Exception:  # pragma: no cover
    _cdf = lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2)))

ETN_HOME = os.path.expanduser(os.environ.get("ETN_HOME", "~/etn_bot"))
IN_COLAB = os.path.isdir("/content")
ET = ZoneInfo("America/New_York")

# ----------------------------------------------------------------------------- SETTINGS
CONFIG = dict(
    UNIVERSE=["SPY", "QQQ", "IWM", "NVDA", "AMD", "INTC", "MU", "TSLA", "GOOGL", "MSFT",
              "AAPL", "AMZN", "META", "ORCL", "MSTR", "PLTR", "AVGO", "NFLX", "COIN", "SMCI"],
    DTE_MIN=30, DTE_MAX=60, DTE_TARGET=45,
    RATE=0.04,
    MIN_OI=500,                     # open interest per leg
    MAX_SPREAD_PCT=0.10,            # (ask-bid)/mid per leg
    W20=0.30, W50=0.45, W100=0.25,  # Natenberg HV weights (50-day nearest a 45-day option)
    IV_WEIGHT=0.25,                 # forecast = 75% HV blend + 25% IV
    LONG_MIN_EDGE=0.08,             # strangle: fair/cost - 1 under the CONSERVATIVE forecast
    SHORT_MIN_EDGE=0.10,            # iron fly: edge / max loss under the conservative forecast
    SHORT_STRESS_FLOOR=-0.05,       # iron fly: edge / max loss if vol runs 20% above forecast
    TAKE_PROFIT=0.50,               # exit plan sent with each alert
    STOP_LONG=0.35,
    STOP_SHORT=0.50,
    TIME_STOP_FRAC=0.5,
    MARKET_OPEN=(9, 30), MARKET_CLOSE=(16, 0),   # Eastern time
    SCAN_MINUTES=15,
    NTFY_TOPIC=os.environ.get("ETN_NTFY_TOPIC", "").strip(),   # never write the feed name in this public repo
    NTFY_SERVER="https://ntfy.sh",
    NOTIFY_MAC=True,
    BOARD_TO_NTFY=True,             # also post the DO / DUNNO / DON'T summary
    DATA_DIR=os.environ.get("ETN_DATA_DIR", "/content/etn_bot_data" if IN_COLAB else os.path.join(ETN_HOME, "data")),
)
ETF_TICKERS = {"SPY", "QQQ", "IWM", "DIA", "SMH", "XLE", "XLK", "XLF", "GLD", "TLT"}


def load_settings(cfg=CONFIG):
    p = os.path.join(ETN_HOME, "settings.json")
    if os.path.exists(p):
        cfg.update(json.load(open(p)))
    return cfg


# ----------------------------------------------------------------------------- MATH
def bs(S, K, T, r, v, call=True):
    v = max(v, 1e-6)
    d1 = (math.log(S / K) + (r + 0.5 * v * v) * T) / (v * math.sqrt(T))
    d2 = d1 - v * math.sqrt(T)
    if call:
        return S * _cdf(d1) - K * math.exp(-r * T) * _cdf(d2)
    return K * math.exp(-r * T) * _cdf(-d2) - S * _cdf(-d1)


def implied_vol(price, S, K, T, r, call=True):
    intrinsic = max(0.0, (S - K * math.exp(-r * T)) if call else (K * math.exp(-r * T) - S))
    if not price == price or price <= intrinsic + 1e-6:
        return float("nan")
    lo, hi = 1e-3, 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if bs(S, K, T, r, mid, call) > price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def hist_vol(closes, n):
    c = np.asarray(closes, float)[-(n + 1):]
    if len(c) < n + 1:
        return float("nan")
    return float(np.std(np.diff(np.log(c)), ddof=1) * math.sqrt(252))


def natenberg_forecast(h20, h50, h100, iv, cfg=CONFIG):
    w = cfg["IV_WEIGHT"]
    blend = cfg["W20"] * h20 + cfg["W50"] * h50 + cfg["W100"] * h100
    return (1 - w) * blend + w * iv, (1 - w) * h100 + w * iv   # base, conservative


def merton_params(vol, jump_share=0.4, lam=3.0):
    """Fat-tailed forecast distribution: 40% of variance from jumps (mean -0.5*delta)."""
    v = vol * vol
    delta = math.sqrt(jump_share * v / (1.25 * lam))
    return math.sqrt((1 - jump_share) * v), lam, -0.5 * delta, delta


def cos_price(S, K, T, r, vol, call=True, N=2048, L=12):
    """QML-paper idea, classical version: option value as a Fourier-cosine series of the
    forecast density (Fang-Oosterlee COS) under Merton jump-diffusion."""
    sig, lam, muJ, dJ = merton_params(vol)
    var = (sig ** 2 + lam * (muJ ** 2 + dJ ** 2)) * T
    kj = math.exp(muJ + 0.5 * dJ ** 2) - 1
    c1 = (r - 0.5 * sig ** 2 - lam * kj + lam * muJ) * T
    x = math.log(S / K)
    a, b = c1 - L * math.sqrt(var) - abs(x), c1 + L * math.sqrt(var) + abs(x)
    u = np.arange(N) * np.pi / (b - a)

    def chi(c, d):
        return (np.cos(u * (d - a)) * math.exp(d) - np.cos(u * (c - a)) * math.exp(c)
                + u * np.sin(u * (d - a)) * math.exp(d) - u * np.sin(u * (c - a)) * math.exp(c)) / (1 + u ** 2)

    def psi(c, d):
        out = np.empty_like(u)
        out[0] = d - c
        out[1:] = (np.sin(u[1:] * (d - a)) - np.sin(u[1:] * (c - a))) / u[1:]
        return out

    Vk = 2 / (b - a) * K * ((chi(0, b) - psi(0, b)) if call else (psi(a, 0) - chi(a, 0)))
    cf = np.exp(1j * u * (r - lam * kj - 0.5 * sig ** 2) * T - 0.5 * sig ** 2 * u ** 2 * T
                + lam * T * (np.exp(1j * u * muJ - 0.5 * dJ ** 2 * u ** 2) - 1))
    terms = np.real(cf * np.exp(1j * u * (x - a))) * Vk
    terms[0] *= 0.5
    return float(math.exp(-r * T) * terms.sum())


# ----------------------------------------------------------------------------- DATA
class YahooProvider:
    """Free data via yfinance (about 15 minutes delayed). Outside market hours bid/ask are
    often 0, which the data gate turns into DUNNO."""

    def __init__(self):
        import yfinance as yf
        self.yf = yf

    def history(self, t):
        return self.yf.Ticker(t).history(period="1y", auto_adjust=True)["Close"].dropna().values

    def expiries(self, t):
        return list(self.yf.Ticker(t).options)

    def chain(self, t, expiry):
        oc = self.yf.Ticker(t).option_chain(expiry)

        def num(x):
            try:
                x = float(x)
                return 0.0 if x != x else x
            except Exception:
                return 0.0
        f = lambda df: {float(r.strike): dict(sym=r.contractSymbol, bid=num(r.bid), ask=num(r.ask), last=num(r.lastPrice),
                                               oi=int(num(r.openInterest)), vol=int(num(r.volume)))
                        for r in df.itertuples()}
        return f(oc.calls), f(oc.puts)

    def earnings_dates(self, t):
        if t in ETF_TICKERS:
            return []
        try:
            cal = self.yf.Ticker(t).calendar
            d = cal.get("Earnings Date", []) if isinstance(cal, dict) else []
            return [x if isinstance(x, dt.date) else dt.date.fromisoformat(str(x)[:10]) for x in d]
        except Exception:
            return None


class SyntheticProvider:
    """Offline test data: CHEAP (options cheap), RICH (options rich), FAIR (no edge)."""

    def __init__(self, today=None):
        self.today = today or dt.date(2026, 11, 30)
        rng = np.random.default_rng(1)
        self.spec = {"CHEAP": (60.0, 1.10, 0.75), "RICH": (80.0, 0.80, 1.00), "FAIR": (300.0, 0.35, 0.35)}
        self.px = {}
        for t, (s0, rv, _) in self.spec.items():
            r = rng.standard_normal(252) * rv / math.sqrt(252)
            p = s0 * np.exp(np.cumsum(r - r.mean()))
            self.px[t] = p * s0 / p[-1]

    def history(self, t):
        return self.px[t]

    def expiries(self, t):
        return [(self.today + dt.timedelta(days=d)).isoformat() for d in (17, 46, 80)]

    def chain(self, t, expiry):
        S, _, iv = self.spec[t]
        T = (dt.date.fromisoformat(expiry) - self.today).days / 365
        calls, puts = {}, {}
        for K in np.arange(round(S * 0.5), round(S * 1.6), max(1, round(S / 60))):
            K = float(K)
            for book, c in ((calls, True), (puts, False)):
                m = bs(S, K, T, CONFIG["RATE"], iv, c)
                sp = max(0.02, 0.03 * m)
                book[K] = dict(sym=f"{t}{expiry}{'C' if c else 'P'}{K:g}", bid=max(0.0, m - sp / 2),
                               ask=m + sp / 2, last=m, oi=5000, vol=500)
        return calls, puts

    def earnings_dates(self, t):
        return [self.today + dt.timedelta(days=120)]


# ----------------------------------------------------------------------------- STRATEGY
def nearest(book, K):
    return min(book, key=lambda k: abs(k - K)) if book else None


def leg_ok(q, cfg):
    mid = 0.5 * (q["bid"] + q["ask"])
    return q["bid"] > 0 and q["ask"] >= q["bid"] and mid > 0 and q["oi"] >= cfg["MIN_OI"] \
        and (q["ask"] - q["bid"]) / mid <= cfg["MAX_SPREAD_PCT"]


def pick_expiry(exps, today, cfg):
    best = None
    for e in exps:
        d = (dt.date.fromisoformat(e) - today).days
        if cfg["DTE_MIN"] <= d <= cfg["DTE_MAX"] and (best is None or abs(d - cfg["DTE_TARGET"]) < abs(best[1] - cfg["DTE_TARGET"])):
            best = (e, d)
    return best


def analyze(t, prov, today, cfg=CONFIG):
    out = dict(ticker=t, verdict="DON'T", gates={}, reason="")
    px = prov.history(t)
    S = float(px[-1])
    h20, h50, h100 = hist_vol(px, 20), hist_vol(px, 50), hist_vol(px, 100)
    ex = pick_expiry(prov.expiries(t), today, cfg)
    if ex is None or any(map(math.isnan, (h20, h50, h100))):
        out["reason"] = "no expiry 30-60 days out or not enough price history"
        return out
    expiry, dte = ex
    T, r = dte / 365, cfg["RATE"]
    calls, puts = prov.chain(t, expiry)
    K0 = nearest(calls, S)
    if K0 is None or K0 not in puts:
        out["reason"] = "no at-the-money strike"
        return out
    qc, qp = calls[K0], puts[K0]
    data_ok = all(q["bid"] > 0 and q["ask"] >= q["bid"] for q in (qc, qp))
    mid_c, mid_p = (0.5 * (qc["bid"] + qc["ask"]), 0.5 * (qp["bid"] + qp["ask"])) if data_ok else (qc["last"], qp["last"])
    ivs = [x for x in (implied_vol(mid_c, S, K0, T, r, True), implied_vol(mid_p, S, K0, T, r, False)) if x == x]
    if not ivs:
        out["reason"] = "could not solve implied volatility"
        return out
    iv = sum(ivs) / len(ivs)
    fc, fc_cons = natenberg_forecast(h20, h50, h100, iv, cfg)
    ed = prov.earnings_dates(t)
    exp_date = dt.date.fromisoformat(expiry)
    earn_in = None if ed is None else any(today <= d <= exp_date for d in ed)
    out.update(S=S, expiry=expiry, dte=dte, iv=iv, fc=fc, fc_cons=fc_cons)
    g = out["gates"]
    g["1_data"] = "PASS" if data_ok else "WAIT"
    g["2_event"] = {True: "FAIL", False: "PASS", None: "WAIT"}[earn_in]

    sd = S * iv * math.sqrt(T)
    if fc_cons > iv and fc > iv:                    # options CHEAP -> long strangle
        Kc, Kp = nearest(calls, S + sd), nearest(puts, S - sd)
        c, p = calls[Kc], puts[Kp]
        legs = [(+1, Kc, True, c), (+1, Kp, False, p)]
        cost = c["ask"] + p["ask"]
        fair = cos_price(S, Kc, T, r, fc, True) + cos_price(S, Kp, T, r, fc, False)
        fair_c = cos_price(S, Kc, T, r, fc_cons, True) + cos_price(S, Kp, T, r, fc_cons, False)
        out.update(structure=f"LONG STRANGLE {Kc:g}C/{Kp:g}P", side="long", price=cost, max_loss=cost,
                   edge=fair / cost - 1 if cost > 0 else -1, edge_cons=fair_c / cost - 1 if cost > 0 else -1)
        g["3_vol_edge"] = "PASS"
        g["4_price_edge"] = "PASS" if out["edge_cons"] >= cfg["LONG_MIN_EDGE"] else "FAIL"
    elif fc_cons < iv and fc < iv:                  # options RICH -> short iron butterfly
        Kw_c, Kw_p = nearest(calls, K0 + sd), nearest(puts, K0 - sd)
        sc, sp_, lc, lp = calls[K0], puts[K0], calls[Kw_c], puts[Kw_p]
        legs = [(-1, K0, True, sc), (-1, K0, False, sp_), (+1, Kw_c, True, lc), (+1, Kw_p, False, lp)]
        credit = sc["bid"] + sp_["bid"] - lc["ask"] - lp["ask"]
        max_loss = max(Kw_c - K0, K0 - Kw_p) - credit

        def model_cost(v):
            return (cos_price(S, K0, T, r, v, True) + cos_price(S, K0, T, r, v, False)
                    - cos_price(S, Kw_c, T, r, v, True) - cos_price(S, Kw_p, T, r, v, False))
        ok = credit > 0 and max_loss > 0
        out.update(structure=f"SHORT IRON FLY {Kw_p:g}/{K0:g}/{Kw_c:g}", side="short", price=-credit, max_loss=max_loss,
                   edge=(credit - model_cost(fc)) / max_loss if ok else -1,
                   edge_cons=(credit - model_cost(fc_cons)) / max_loss if ok else -1,
                   stress=(credit - model_cost(1.2 * fc)) / max_loss if ok else -1)
        g["3_vol_edge"] = "PASS"
        g["4_price_edge"] = "PASS" if (out["edge_cons"] >= cfg["SHORT_MIN_EDGE"] and out["stress"] >= cfg["SHORT_STRESS_FLOOR"]) else "FAIL"
    else:
        g["3_vol_edge"] = "FAIL"
        out["reason"] = "no volatility edge once vol mean-reverts"
        return out
    g["5_liquidity"] = "PASS" if all(leg_ok(q, cfg) for *_, q in legs) else "FAIL"
    out["legs"] = [(s, q["sym"], K, c) for s, K, c, q in legs]
    vals = g.values()
    out["verdict"] = "DON'T" if "FAIL" in vals else ("DUNNO" if "WAIT" in vals else "DO")
    return out


def exit_plan(a, today, cfg=CONFIG):
    by = (today + dt.timedelta(days=int(a["dte"] * cfg["TIME_STOP_FRAC"]))).strftime("%b %d")
    if a["side"] == "long":
        p = a["price"]
        return (f"Pay no more than ${p:.2f}. Take profit near ${p*(1+cfg['TAKE_PROFIT']):.2f} (+50%), "
                f"stop near ${p*(1-cfg['STOP_LONG']):.2f} (-35%), exit by {by} if nothing happens.")
    cr = -a["price"]
    return (f"Collect at least ${cr:.2f}. Buy back near ${cr*(1-cfg['TAKE_PROFIT']):.2f} (keep 50%), "
            f"stop if the loss reaches ${0.5*a['max_loss']:.2f}/sh, exit by {by}.")


# ----------------------------------------------------------------------------- ALERTS
class Notifier:
    """ntfy feed + Mac popup. A key makes an alert go out once per day."""

    def __init__(self, cfg):
        self.cfg, self.sent_path = cfg, os.path.join(cfg["DATA_DIR"], "alerts_sent.json")

    def _seen(self, key):
        sent = json.load(open(self.sent_path)) if os.path.exists(self.sent_path) else {}
        today = dt.datetime.now(ET).date().isoformat()
        sent = {k: v for k, v in sent.items() if v == today}
        hit = key in sent
        sent[key] = today
        json.dump(sent, open(self.sent_path, "w"))
        return hit

    def send(self, title, message, key=None, urgent=False):
        if key and self._seen(key):
            return False
        if not self.cfg.get("QUIET"):
            print(f"[ALERT] {title}\n        {message}")
        if self.cfg.get("NOTIFY_MAC") and hasattr(os, "uname") and os.uname().sysname == "Darwin":
            esc = lambda s: s.replace("\\", "\\\\").replace('"', '\\"').replace("'", "")
            os.system(f'osascript -e \'display notification "{esc(message[:200])}" with title "{esc(title)}" '
                      f'sound name "{"Glass" if urgent else "Pop"}"\' >/dev/null 2>&1')
        if self.cfg.get("NTFY_TOPIC"):
            url = f"{self.cfg['NTFY_SERVER'].rstrip('/')}/{self.cfg['NTFY_TOPIC']}"
            hdr = {"Title": title, "Priority": "high" if urgent else "default",
                   "Tags": "rotating_light" if urgent else "clipboard"}
            try:
                import requests
                requests.post(url, data=message.encode(), timeout=10, headers=hdr)
            except ImportError:                     # no requests package: fall back to curl
                import subprocess
                args = ["curl", "-s", "-m", "10", "-d", message, url]
                for k, v in hdr.items():
                    args[1:1] = ["-H", f"{k}: {v}"]
                subprocess.run(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except Exception as e:
                print(f"[ALERT] ntfy send failed: {e}")
        return True


# ----------------------------------------------------------------------------- DO / DON'T BOARD
GATE_WHY = {
    ("1_data", "WAIT"): "quotes stale or market closed",
    ("2_event", "FAIL"): "earnings before expiry (IV crush risk)",
    ("2_event", "WAIT"): "earnings date unknown",
    ("3_vol_edge", "FAIL"): "no volatility edge once vol mean-reverts",
    ("4_price_edge", "FAIL"): "edge too small after paying the spread",
    ("5_liquidity", "FAIL"): "spreads too wide or open interest too low",
}
RULES = [
    ("DO", "Buy volatility (strangle) only when options are cheap vs BOTH forecasts", "Natenberg"),
    ("DO", "Sell volatility only as a defined-risk iron butterfly when options are rich", "Natenberg"),
    ("DO", "Price every leg under our fat-tailed forecast and trade only the gap", "QML Fourier paper"),
    ("DO", "Use a limit order at the alert price or better", "Checklist gate 6"),
    ("DO", "Take profit at +50% or when IV rises to our forecast", "Natenberg / Bittman"),
    ("DO", "Exit after half the time to expiry if nothing has happened", "Bittman"),
    ("DO", "Size so one loss is a small part of your account", "Checklist gate 7"),
    ("DON'T", "Hold long premium through earnings (IV collapses after)", "Natenberg"),
    ("DON'T", "Trade on stale or after-hours quotes", "ETN gate 1"),
    ("DON'T", "Chase a price that moved past the alert", "Checklist gate 6"),
    ("DON'T", "Add to a loser or keep selling more 'overpriced' options", "Natenberg"),
    ("DON'T", "Roll losers; the first loss is the best loss", "Potter / Bittman"),
    ("DON'T", "Trade when forecasts disagree (neutral + fair IV = no trade)", "Natenberg"),
]


def board_rows(rows):
    out = []
    for a in rows:
        why = ["all gates pass"] if a["verdict"] == "DO" else \
            [GATE_WHY.get((k, v), f"{k} {v}") for k, v in a.get("gates", {}).items() if v != "PASS"] or [a.get("reason") or "-"]
        price = a.get("price")
        out.append(dict(status=a["verdict"], ticker=a["ticker"], structure=a.get("structure", "-"),
                        price="-" if price is None else (f"${100*price:,.0f} debit" if price > 0 else f"${-100*price:,.0f} credit"),
                        max_loss="-" if a.get("max_loss") is None else f"${100*a['max_loss']:,.0f}",
                        edge="-" if a.get("edge_cons") is None else f"{a['edge_cons']:+.1%}",
                        iv="-" if a.get("iv") is None else f"{a['iv']*100:.0f}/{a['fc_cons']*100:.0f}",
                        why="; ".join(why)))
    order = {"DO": 0, "DUNNO": 1, "DON'T": 2}
    return sorted(out, key=lambda r: (order[r["status"]], r["ticker"]))


def render_board(rows, when):
    b = board_rows(rows)
    keys = ("status", "ticker", "structure", "price", "max_loss", "edge", "iv", "why")
    hdr = ("STATUS", "TICKER", "STRUCTURE", "PER CONTRACT", "MAX LOSS/CT", "EDGE*", "IV/FCST", "WHY")
    w = [max([len(h)] + [len(r[k]) for r in b]) for h, k in zip(hdr, keys)]
    line = "+" + "+".join("-" * (x + 2) for x in w) + "+"
    fmt = lambda vals: "| " + " | ".join(str(v).ljust(x) for v, x in zip(vals, w)) + " |"
    n_do, n_dunno, n_dont = (sum(r["status"] == s for r in b) for s in ("DO", "DUNNO", "DON'T"))
    txt = [f"ETN BOARD  {when}  (alert only)   DO {n_do} | DUNNO {n_dunno} | DON'T {n_dont}", line, fmt(hdr), line]
    txt += [fmt([r[k] for k in keys]) for r in b]
    txt += [line, "* edge under the conservative (mean-reverting) forecast. IV/FCST = implied vs conservative forecast vol.", ""]
    rw = [max(len(r[i]) for r in RULES) for i in range(3)]
    rl = "+" + "+".join("-" * (x + 2) for x in rw) + "+"
    txt += ["ETN STRATEGY RULES", rl] + ["| " + " | ".join(v.ljust(x) for v, x in zip(r, rw)) + " |" for r in RULES] + [rl]
    return "\n".join(txt)


def save_board(rows, cfg):
    when = dt.datetime.now(ET).strftime("%a %b %d %Y %I:%M %p ET")
    txt = render_board(rows, when)
    d = cfg["DATA_DIR"]
    open(os.path.join(d, "board.txt"), "w").write(txt)
    color = {"DO": "#1b7f3b", "DUNNO": "#b07d00", "DON'T": "#a12a2a"}
    trs = "".join(f"<tr><td style='color:{color[r['status']]};font-weight:700'>{r['status']}</td><td>{r['ticker']}</td>"
                  f"<td>{r['structure']}</td><td>{r['price']}</td><td>{r['max_loss']}</td><td>{r['edge']}</td>"
                  f"<td>{r['iv']}</td><td>{r['why']}</td></tr>" for r in board_rows(rows))
    rules = "".join(f"<tr><td style='color:{color.get(a, '#333')};font-weight:700'>{a}</td><td>{b}</td><td>{c}</td></tr>"
                    for a, b, c in RULES)
    open(os.path.join(d, "board.html"), "w").write(
        f"<!doctype html><meta charset=utf-8><meta http-equiv=refresh content=300><title>ETN Board</title>"
        f"<style>body{{font:14px -apple-system,Helvetica,sans-serif;margin:24px}}table{{border-collapse:collapse;margin:12px 0}}"
        f"td,th{{border:1px solid #ccc;padding:6px 10px;text-align:left}}th{{background:#f2f2f2}}</style>"
        f"<h2>ETN Board</h2><p>{when} · alert only</p><table><tr><th>Status</th><th>Ticker</th><th>Structure</th>"
        f"<th>Per contract</th><th>Max loss/ct</th><th>Edge*</th><th>IV/Fcst</th><th>Why</th></tr>{trs}</table>"
        f"<p>* edge under the conservative forecast</p><h3>ETN strategy rules</h3><table>{rules}</table>")
    return txt


def board_digest(rows, notifier):
    b = board_rows(rows)
    key = "board-" + hashlib.md5(json.dumps(sorted((r["ticker"], r["status"]) for r in b)).encode()).hexdigest()
    do = [f"{r['ticker']} {r['structure']} ({r['edge']})" for r in b if r["status"] == "DO"]
    dunno = [f"{r['ticker']} ({r['why']})" for r in b if r["status"] == "DUNNO"]
    dont = [r["ticker"] for r in b if r["status"] == "DON'T"]
    msg = (f"DO: {'; '.join(do) if do else 'none'}\nDUNNO: {'; '.join(dunno) if dunno else 'none'}\n"
           f"DON'T: {', '.join(dont) if dont else 'none'}")
    return notifier.send(f"ETN board: DO {len(do)} | DUNNO {len(dunno)} | DON'T {len(dont)}", msg, key=key)


# ----------------------------------------------------------------------------- JOURNAL
def journal(cfg, rec):
    """Hash-chained signal log (FinTech proceedings): each line hashes the previous one."""
    p = os.path.join(cfg["DATA_DIR"], "journal.jsonl")
    prev = "0" * 64
    if os.path.exists(p):
        lines = open(p).read().strip().splitlines()
        if lines:
            prev = json.loads(lines[-1])["hash"]
    rec = dict(rec, ts=dt.datetime.now(dt.timezone.utc).isoformat(), prev=prev)
    rec["hash"] = hashlib.sha256(json.dumps(rec, sort_keys=True, default=str).encode()).hexdigest()
    with open(p, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def journal_ok(cfg):
    p, prev = os.path.join(cfg["DATA_DIR"], "journal.jsonl"), "0" * 64
    if not os.path.exists(p):
        return True
    for ln in open(p):
        r = json.loads(ln)
        h = r.pop("hash")
        if r["prev"] != prev or hashlib.sha256(json.dumps(r, sort_keys=True, default=str).encode()).hexdigest() != h:
            return False
        prev = h
    return True


# ----------------------------------------------------------------------------- SCAN
def scan(cfg=CONFIG, prov=None, today=None, log=print):
    os.makedirs(cfg["DATA_DIR"], exist_ok=True)
    prov = prov or YahooProvider()
    today = today or dt.datetime.now(ET).date()
    notifier = Notifier(cfg)
    rows = []
    for t in cfg["UNIVERSE"]:
        try:
            a = analyze(t, prov, today, cfg)
        except Exception as e:
            a = dict(ticker=t, verdict="DON'T", gates={}, reason=f"data error: {str(e)[:60]}")
        rows.append(a)
        journal(cfg, dict(event="SIGNAL", **{k: v for k, v in a.items() if k != "legs"}))
        if a["verdict"] == "DO":
            legs = ", ".join(f"{'BUY' if s > 0 else 'SELL'} {sym}" for s, sym, *_ in a["legs"])
            money = f"${100*a['price']:,.0f} debit" if a["price"] > 0 else f"${-100*a['price']:,.0f} credit"
            msg = (f"{a['structure']} exp {a['expiry']} | {money} per contract, max loss ${100*a['max_loss']:,.0f} | "
                   f"edge {a['edge_cons']:+.0%} | IV {a['iv']*100:.0f} vs forecast {a['fc_cons']*100:.0f}\n"
                   f"Legs: {legs}\nPlan: {exit_plan(a, today, cfg)}\nAlert only - you decide and place it.")
            notifier.send(f"ETN TRADE READY: {a['ticker']}", msg, key=f"ready-{a['ticker']}-{a['structure']}", urgent=True)
    log(save_board(rows, cfg))
    if cfg.get("BOARD_TO_NTFY"):
        board_digest(rows, notifier)
    return rows


def market_open_now(cfg=CONFIG):
    now = dt.datetime.now(ET)
    return now.weekday() < 5 and dt.time(*cfg["MARKET_OPEN"]) <= now.time() <= dt.time(*cfg["MARKET_CLOSE"])


def loop(cfg=CONFIG):
    """For Colab: scan every SCAN_MINUTES while the market is open, idle otherwise."""
    print(f"ETN scanner running: every {cfg['SCAN_MINUTES']} min, weekdays 9:30-4:00 ET. Stop the cell to end.")
    while True:
        if market_open_now(cfg):
            print(f"\n=== scan {dt.datetime.now(ET):%a %b %d %I:%M %p} ET ===")
            try:
                scan(cfg)
            except Exception as e:
                print("scan failed:", e)
        time.sleep(cfg["SCAN_MINUTES"] * 60)


# ----------------------------------------------------------------------------- SELF-TEST
def selftest():
    for K in (90, 100, 110):   # QML paper's test case (S0=100, r=10%, T=1, vol 25%)
        p, b = cos_price(100, K, 1, 0.10, 0.25, call=False), bs(100, K, 1, 0.10, 0.25, call=False)
        assert abs(p - b) / b < 0.06, (K, p, b)
    assert abs(bs(46.5, 50, 1, 0.085, 0.30) - 5.80) < 0.03                      # Black-Scholes tutorial
    assert abs(implied_vol(bs(100, 105, 0.2, 0.04, 0.5), 100, 105, 0.2, 0.04) - 0.5) < 1e-6
    c, p = bs(100, 95, 0.5, 0.04, 0.3, True), bs(100, 95, 0.5, 0.04, 0.3, False)
    assert abs((c - p) - (100 - 95 * math.exp(-0.04 * 0.5))) < 1e-9             # put-call parity
    d = "/tmp/etn_selftest"
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    sent = []
    cfg = dict(CONFIG, DATA_DIR=d, UNIVERSE=["CHEAP", "RICH", "FAIR"], NOTIFY_MAC=False, NTFY_TOPIC="", QUIET=True)
    prov = SyntheticProvider()
    orig = Notifier.send
    Notifier.send = lambda self, title, msg, key=None, urgent=False: (sent.append(title) if not (key and self._seen(key)) else None)
    try:
        rows = {a["ticker"]: a for a in scan(cfg, prov, prov.today, log=lambda *_: None)}
        assert rows["CHEAP"]["verdict"] == "DO" and rows["CHEAP"]["structure"].startswith("LONG STRANGLE"), rows["CHEAP"]
        assert rows["RICH"]["verdict"] == "DO" and rows["RICH"]["structure"].startswith("SHORT IRON FLY"), rows["RICH"]
        assert rows["FAIR"]["verdict"] == "DON'T", rows["FAIR"]
        assert sum("TRADE READY" in s for s in sent) == 2 and any(s.startswith("ETN board") for s in sent), sent
        n = len(sent)
        scan(cfg, prov, prov.today, log=lambda *_: None)                         # same day: no repeats
        assert len(sent) == n, sent
    finally:
        Notifier.send = orig
    assert journal_ok(cfg) and "| DO " in open(os.path.join(d, "board.txt")).read()
    assert "Pay no more than" in exit_plan(rows["CHEAP"], prov.today) and "Collect at least" in exit_plan(rows["RICH"], prov.today)
    print("self-test OK: pricing, IV solver, parity, DO/DUNNO/DON'T logic, alerts (once a day), board, journal")


# ----------------------------------------------------------------------------- COMMANDS
def cli(argv=None):
    load_settings()
    ap = argparse.ArgumentParser(prog="etn", description="ETN options scanner - alert only")
    sub = ap.add_subparsers(dest="cmd")
    s = sub.add_parser("scan", help="scan now (skips when the market is closed unless --force)")
    s.add_argument("--force", action="store_true")
    b = sub.add_parser("board", help="latest DO / DUNNO / DON'T table")
    b.add_argument("--open", action="store_true")
    j = sub.add_parser("journal", help="recent signals")
    j.add_argument("n", nargs="?", type=int, default=20)
    sub.add_parser("notify-test", help="send a test alert to your feed")
    sub.add_parser("settings")
    sub.add_parser("selftest")
    sub.add_parser("loop", help="scan every 15 min in market hours (Colab)")
    a = ap.parse_args(argv)
    cfg = CONFIG
    os.makedirs(cfg["DATA_DIR"], exist_ok=True)
    if a.cmd == "scan":
        if not (a.force or market_open_now(cfg)):
            print(f"{dt.datetime.now(ET):%a %I:%M %p} ET - market closed, no scan (use --force to scan anyway)")
            return
        print(f"=== ETN scan {dt.datetime.now(ET):%a %b %d %I:%M %p} ET ===")
        scan(cfg)
    elif a.cmd == "board":
        p = os.path.join(cfg["DATA_DIR"], "board.txt")
        print(open(p).read() if os.path.exists(p) else "No board yet - run: etn scan --force")
        if a.open:
            os.system(f"open '{os.path.join(cfg['DATA_DIR'], 'board.html')}'")
    elif a.cmd == "journal":
        p = os.path.join(cfg["DATA_DIR"], "journal.jsonl")
        for ln in (open(p).read().splitlines()[-a.n:] if os.path.exists(p) else []):
            r = json.loads(ln)
            print(f"{r['ts'][:16]}  {r.get('verdict',''):6} {r.get('ticker',''):6} {r.get('structure', r.get('reason', ''))}")
        print("journal chain intact" if journal_ok(cfg) else "WARNING: journal chain broken")
    elif a.cmd == "notify-test":
        Notifier(cfg).send("ETN bot test", "Alerts are working. Trades that meet the ETN criteria will arrive here.", urgent=True)
    elif a.cmd == "settings":
        print(json.dumps(cfg, indent=1))
    elif a.cmd == "selftest":
        selftest()
    elif a.cmd == "loop":
        loop(cfg)
    else:
        ap.print_help()


if __name__ == "__main__":
    cli()

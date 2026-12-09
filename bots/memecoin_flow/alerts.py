"""Telegram alert: chart + message with the score, thesis and one-tap links to every research tool."""
from __future__ import annotations

import html
import io
import os

import requests

from .analysis import money

TG = "https://api.telegram.org/bot{token}/{method}"


def research_links(m: dict) -> list[tuple[str, list[tuple[str, str]]]]:
    mint, pair = m["mint"], m["pair"]
    x_search = f"https://x.com/search?q={mint}&f=live"
    groups = [
        ("Chart & flow", [
            ("DexScreener", f"https://dexscreener.com/solana/{pair}"),
            ("DEXTools", f"https://www.dextools.io/app/en/solana/pair-explorer/{pair}"),
            ("Birdeye", f"https://birdeye.so/token/{mint}?chain=solana"),
            ("GeckoTerminal", f"https://www.geckoterminal.com/solana/pools/{pair}"),
            ("Defined", f"https://www.defined.fi/sol/{pair}"),
        ]),
        ("Safety", [
            ("RugCheck", f"https://rugcheck.xyz/tokens/{mint}"),
            ("InsightX map", "https://app.insightx.network"),
            ("Solscan holders", f"https://solscan.io/token/{mint}#holders"),
        ]),
        ("Who's calling it", [
            ("X search (CA)", x_search),
            ("Sorsa score", "https://sorsa.io"),
            ("LunarCrush", "https://lunarcrush.com"),
        ]),
        ("Trade it yourself", [
            ("Axiom", f"https://axiom.trade/meme/{pair}"),
            ("Photon", f"https://photon-sol.tinyastro.io/en/lp/{pair}"),
            ("FOMO", "https://fomo.family"),
        ]),
    ]
    if m.get("twitter"):
        tw = m["twitter"]
        url = tw if str(tw).startswith("http") else f"https://x.com/{str(tw).lstrip('@')}"
        groups[2][1].insert(0, ("Project X", url))
    if m.get("website"):
        groups[2][1].append(("Website", m["website"]))
    return groups


def build_message(m: dict, s: dict, sc: int, parts: dict, tier_name: str, th: dict, risk_rule: str) -> str:
    e = html.escape
    lines = [
        f"⚡ <b>LAUNCH SCALP · ${e(m['symbol'])}</b>  ({e(m['name'])})",
        f"Score <b>{sc}/100</b> · {e(tier_name)}",
        "",
        f"<b>Price</b> ${m['price_usd']:.8f} | <b>MC/FDV</b> {money(m['fdv'])} | <b>Liq</b> {money(m['liq'])}",
        f"<b>Vol</b> 5m {money(m['vol_m5'])} · 1h {money(m['vol_h1'])} · 6h {money(m['vol_h6'])}",
        f"<b>Change</b> 5m {m['pc_m5']:+.0f}% · 1h {m['pc_h1']:+.0f}% · 6h {m['pc_h6']:+.0f}% | <b>Age</b> {m['age_h']:.1f}h",
        f"<b>Score parts</b> momentum {parts['momentum']} · flow {parts['flow']} · breadth {parts['breadth']} · "
        f"safety {parts['safety']} · presence {parts['presence']}",
        "",
        "<b>Thesis: why it's on the radar</b>",
        *[f"• {e(x)}" for x in th["why"]],
        "",
        "<b>Risks</b>",
        *[f"• {e(x)}" for x in th["risks"]],
        "",
        f"<b>Plan</b>: {e(th['invalidation'])}",
        "",
        "<b>Before you buy (manual checks)</b>",
        "1. InsightX/Bubblemaps: no big cluster of linked wallets",
        "2. X search by CA: who called it first? Small real accounts beat paid KOL waves",
        "3. Sorsa: is the project's X account followed by real crypto accounts?",
        "4. Attention · virality · memeability: would people keep making memes of it?",
        "",
        f"<code>{e(m['mint'])}</code>",
        "",
    ]
    for title, links in research_links(m):
        lines.append(f"<b>{e(title)}</b>: " + " | ".join(f'<a href="{e(u, quote=True)}">{e(n)}</a>' for n, u in links))
    lines += ["", f"<i>{e(risk_rule)} Alert only, not financial advice.</i>"]
    return "\n".join(lines)


def make_chart(rows: list[list[float]], m: dict, minutes: int) -> bytes | None:
    """Candles + volume PNG from GeckoTerminal OHLCV rows. Returns None if not enough data."""
    if len(rows) < 6:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from datetime import datetime, timezone
    except ImportError:
        return None
    ts = [datetime.fromtimestamp(r[0], tz=timezone.utc) for r in rows]
    o, h, l, c, v = ([r[i] for r in rows] for i in range(1, 6))
    fig, (ax, axv) = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]}, facecolor="#0e1117")
    width = minutes / 1440 * 0.7
    for i in range(len(rows)):
        up = c[i] >= o[i]
        col = "#26a69a" if up else "#ef5350"
        ax.vlines(ts[i], l[i], h[i], color=col, linewidth=0.8)
        ax.bar(ts[i], abs(c[i] - o[i]) or (h[i] - l[i]) * 0.02, width, bottom=min(o[i], c[i]), color=col)
        axv.bar(ts[i], v[i], width, color=col, alpha=0.7)
    # 20-period EMA for trend context
    k, ema, out = 2 / 21, c[0], []
    for x in c:
        ema = x * k + ema * (1 - k)
        out.append(ema)
    ax.plot(ts, out, color="#f5c542", linewidth=1.1, label="EMA 20")
    ax.axhline(c[-1], color="#9aa0a6", linestyle="--", linewidth=0.7)
    for a in (ax, axv):
        a.set_facecolor("#0e1117")
        a.tick_params(colors="#c9d1d9", labelsize=8)
        for sp in a.spines.values():
            sp.set_color("#30363d")
        a.grid(color="#21262d", linewidth=0.5)
    ax.set_title(f"${m['symbol']} · {minutes}m candles · {m['dex']}", color="#e6edf3", fontsize=11)
    ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9", fontsize=8, loc="upper left")
    axv.set_ylabel("vol", color="#c9d1d9", fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()


def build_status(rep: dict, cfg: dict, next_scan: float | None) -> str:
    """The every-15-minutes heartbeat: sent whether or not a coin passed."""
    from datetime import datetime
    from zoneinfo import ZoneInfo
    ct = ZoneInfo("America/Chicago")
    when = datetime.fromtimestamp(rep["time"], ct).strftime("%-I:%M %p CT")
    e = html.escape
    n = rep.get("window_alerts", len(rep["alerts"]))
    scans = rep.get("window_scans", 1)
    head = (f"✅ <b>{n} coin{'s' if n != 1 else ''} passed: alert{'s' if n != 1 else ''} sent above</b>"
            if n else f"⏸ <b>No coin passed every check in the last {scans} scan{'s' if scans != 1 else ''}</b>")
    lines = [f"⚡ <b>Launch Scalp status · {when}</b>", head,
             f"Watching {rep.get('watchlist', 0)} launches from the last {cfg['discovery'].get('watch_minutes', 0)} min",
             f"Latest scan: {rep['with_pairs']} coins ({rep.get('lanes', {}).get('Launch', 0)} on the pump.fun curve, "
             f"{rep.get('lanes', {}).get('Just Migrated', 0)} migrated) · market pass {rep['market_pass']} · "
             f"safety pass {rep['safety_pass']} · alert score ≥ {cfg['scoring']['min_alert_score']}"]
    if rep.get("near"):
        lines += ["", "<b>Closest right now</b>"]
        for x in rep["near"][:4]:
            link = f"https://dexscreener.com/solana/{x['pair']}"
            lines.append(f'• <a href="{e(link, quote=True)}">${e(x["symbol"])}</a> MC {money(x["fdv"])} · '
                         f'liq {money(x["liq"])} · 1h {x["pc_h1"]:+.0f}%\n   ↳ {e(x["why"])}')
    lf = rep.get("live_feed")
    if lf:
        lines.append(f"Live feed (PumpPortal): {'connected' if lf['connected'] else 'reconnecting'} · "
                     f"{lf['launches']} launches seen")
    if rep.get("api_errors"):
        lines.append(f"\n⚠️ {len(rep['api_errors'])} data source error(s) this scan; results may be partial.")
    if next_scan:
        lines.append(f"\nScanning every {cfg['run'].get('interval_minutes', 15)} min · next status "
                     f"{datetime.fromtimestamp(next_scan, ct).strftime('%-I:%M %p CT')}")
    return "\n".join(lines)


class Telegram:
    def __init__(self, token: str | None = None, chat_id: str | None = None):
        self.token = token or os.getenv("MEMECOIN_FLOW_BOT_TOKEN")
        self.chat_id = chat_id or os.getenv("MEMECOIN_FLOW_CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")

    @property
    def ready(self) -> bool:
        return bool(self.token and self.chat_id)

    def _post(self, method: str, data: dict, files: dict | None = None) -> bool:
        r = requests.post(TG.format(token=self.token, method=method), data=data, files=files, timeout=30)
        if r.status_code != 200:
            print(f"Telegram {method} failed: {r.status_code} {r.text[:200]}")
        return r.status_code == 200

    def send(self, text: str, chart: bytes | None = None, caption: str = "") -> bool:
        if chart:
            self._post("sendPhoto", {"chat_id": self.chat_id, "caption": caption[:1000], "parse_mode": "HTML"},
                       files={"photo": ("chart.png", chart, "image/png")})
        # Telegram caps messages at 4096 characters
        return self._post("sendMessage", {"chat_id": self.chat_id, "text": text[:4090], "parse_mode": "HTML",
                                          "disable_web_page_preview": "true"})

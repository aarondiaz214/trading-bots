"""Gates, scoring, tiers and the written thesis.

Pipeline per coin:  market metrics -> market gates -> RugCheck safety gates -> 0-100 score -> thesis.
Sources of each rule:
  * Liquidity / FDV / age / 1h volume tiers ........ Solana Meme Trading Blueprint (DexScreener filters)
  * Graduated-only, min volume, fee/volume floors ... Jairus video (Final Stretch / Migrated filters)
  * Mint/freeze revoked, LP locked, creator < 5% ..... Blueprint liquidity checklist
  * Top-holder concentration + linked insiders ....... InsightX / Bubblemaps idea, via RugCheck data
  * Unique buyers ("makers") ......................... Blueprint + GeckoTerminal buyers/sellers
"""
from __future__ import annotations

import time


def f(x, default=0.0) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# ------------------------------------------------------------------ market data
def market_metrics(pair: dict, now: float | None = None) -> dict:
    now = now or time.time()
    vol = pair.get("volume") or {}
    tx = pair.get("txns") or {}
    pc = pair.get("priceChange") or {}
    liq = f((pair.get("liquidity") or {}).get("usd"))
    fdv = f(pair.get("fdv")) or f(pair.get("marketCap"))
    created = f(pair.get("pairCreatedAt")) / 1000.0
    h1 = tx.get("h1") or {}
    m5 = tx.get("m5") or {}
    buys_h1, sells_h1 = int(f(h1.get("buys"))), int(f(h1.get("sells")))
    info = pair.get("info") or {}
    socials = info.get("socials") or []
    websites = info.get("websites") or []

    def social(kind: str):
        for s in socials:
            plat = (s.get("platform") or s.get("type") or "").lower()
            if plat == kind or (kind == "twitter" and plat == "x"):
                return s.get("url") or s.get("handle")
        return None

    return {
        "symbol": (pair.get("baseToken") or {}).get("symbol") or "?",
        "name": (pair.get("baseToken") or {}).get("name") or "?",
        "mint": (pair.get("baseToken") or {}).get("address"),
        "pair": pair.get("pairAddress"),
        "dex": pair.get("dexId"),
        "price_usd": f(pair.get("priceUsd")),
        "liq": liq,
        "fdv": fdv,
        "fdv_liq": (fdv / liq) if liq else 999.0,
        "age_h": (now - created) / 3600.0 if created else 9999.0,
        "vol_m5": f(vol.get("m5")),
        "vol_h1": f(vol.get("h1")),
        "vol_h6": f(vol.get("h6")),
        "vol_h24": f(vol.get("h24")),
        "buys_h1": buys_h1,
        "sells_h1": sells_h1,
        "txns_h1": buys_h1 + sells_h1,
        "bs_ratio_h1": buys_h1 / max(sells_h1, 1),
        "buys_m5": int(f(m5.get("buys"))),
        "sells_m5": int(f(m5.get("sells"))),
        "pc_m5": f(pc.get("m5")),
        "pc_h1": f(pc.get("h1")),
        "pc_h6": f(pc.get("h6")),
        "website": (websites[0].get("url") if websites else None),
        "twitter": social("twitter"),
        "telegram": social("telegram"),
        "boosts": int(f((pair.get("boosts") or {}).get("active"))),
        "buyers_h1": None,   # filled from GeckoTerminal when available
        "sellers_h1": None,
        "lane": "Launch" if pair.get("dexId") == "pumpfun" else "Just Migrated",
    }


def market_gate(m: dict, g: dict) -> list[str]:
    """Return the list of failed market rules (empty list = pass)."""
    fails = []
    if m["age_h"] * 60 < g["min_age_minutes"]:
        fails.append(f"too new ({m['age_h']*60:.0f}m)")
    if m["age_h"] > g["max_age_hours"]:
        fails.append(f"too old ({m['age_h']:.0f}h)")
    if m["liq"] < g["min_liquidity_usd"]:
        fails.append(f"liquidity ${m['liq']:,.0f}")
    if m["fdv"] < g["min_fdv_usd"]:
        fails.append(f"FDV ${m['fdv']:,.0f} too low")
    if m["fdv"] > g["max_fdv_usd"]:
        fails.append(f"FDV ${m['fdv']:,.0f} too high")
    if m["fdv_liq"] > g["max_fdv_to_liquidity"]:
        fails.append(f"FDV/liquidity {m['fdv_liq']:.1f}x")
    if m["vol_h1"] < g["min_volume_h1_usd"]:
        fails.append(f"1h volume ${m['vol_h1']:,.0f}")
    if m["vol_h6"] < g["min_volume_h6_usd"]:
        fails.append(f"6h volume ${m['vol_h6']:,.0f}")
    if m["txns_h1"] < g["min_txns_h1"]:
        fails.append(f"1h txns {m['txns_h1']}")
    if m["bs_ratio_h1"] < g["min_buy_sell_ratio_h1"]:
        fails.append(f"buy/sell {m['bs_ratio_h1']:.2f}")
    if m["pc_h1"] < g["min_price_change_h1_pct"]:
        fails.append(f"dumping {m['pc_h1']:.0f}% 1h")
    if g.get("block_m5_sellers_over_buyers") and m["sells_m5"] > m["buys_m5"]:
        fails.append(f"sellers outnumber buyers last 5m ({m['sells_m5']} vs {m['buys_m5']})")
    if m["pc_m5"] < g.get("min_price_change_m5_pct", -100):
        fails.append(f"dumping {m['pc_m5']:.0f}% in 5m")
    return fails


def norm_name(x) -> str:
    """Lower-case letters/digits only, so 'IBEX', '$ibex' and 'I.B.E.X' all match."""
    return "".join(ch for ch in str(x or "").lower() if ch.isalnum())


def buyers_gate(m: dict, g: dict) -> list[str]:
    if m["buyers_h1"] is not None and m["buyers_h1"] < g["min_unique_buyers_h1"]:
        return [f"unique buyers 1h {m['buyers_h1']}"]
    return []


# ------------------------------------------------------------------ safety (RugCheck)
def parse_rugcheck(rep: dict | None) -> dict:
    if not rep:
        return {"ok": False, "missing": True}
    token = rep.get("token") or {}
    risks = rep.get("risks") or []
    markets = rep.get("markets") or []

    pool_addrs: set[str] = set()
    lp_pcts = []
    for mk in markets:
        for k, v in mk.items():
            if isinstance(v, str) and len(v) >= 32:
                pool_addrs.add(v)
        lp = mk.get("lp") or {}
        for v in lp.values():
            if isinstance(v, str) and len(v) >= 32:
                pool_addrs.add(v)
        if lp.get("lpLockedPct") is not None:
            lp_pcts.append(f(lp.get("lpLockedPct")))
    lp_locked = max(lp_pcts) if lp_pcts else (f(rep.get("lpLockedPct"), None) if rep.get("lpLockedPct") is not None else None)

    holders = [
        h for h in (rep.get("topHolders") or [])
        if h.get("address") not in pool_addrs and h.get("owner") not in pool_addrs
    ]
    pcts = sorted((f(h.get("pct")) for h in holders), reverse=True)
    supply = f(token.get("supply"))
    creator_bal = f(rep.get("creatorBalance"))
    creator_pct = (creator_bal / supply * 100) if supply and creator_bal and creator_bal <= supply else 0.0

    mint_auth = rep.get("mintAuthority", token.get("mintAuthority"))
    freeze_auth = rep.get("freezeAuthority", token.get("freezeAuthority"))
    return {
        "ok": True,
        "missing": False,
        "rugged": bool(rep.get("rugged")),
        "mint_revoked": not mint_auth,
        "freeze_revoked": not freeze_auth,
        "lp_locked_pct": lp_locked,
        "top10_pct": sum(pcts[:10]),
        "max_holder_pct": pcts[0] if pcts else 0.0,
        "creator_pct": creator_pct,
        "graph_insiders": int(f(rep.get("graphInsidersDetected"))),
        "flagged_insiders": sum(1 for h in holders if h.get("insider")),
        "score_norm": f(rep.get("score_normalised"), None) if rep.get("score_normalised") is not None else None,
        "danger": [r.get("name") for r in risks if str(r.get("level", "")).lower() == "danger"],
        "warn": [r.get("name") for r in risks if str(r.get("level", "")).lower() == "warn"],
        "holders_total": rep.get("totalHolders"),
        "risk_names": [str(r.get("name", "")) for r in risks],
    }


def safety_gate(s: dict, g: dict) -> list[str]:
    if s.get("missing"):
        return ["no RugCheck report"]
    fails = []
    if s["rugged"]:
        fails.append("RugCheck marks it RUGGED")
    if g["require_mint_revoked"] and not s["mint_revoked"]:
        fails.append("mint authority still active")
    if g["require_freeze_revoked"] and not s["freeze_revoked"]:
        fails.append("freeze authority still active")
    if s["lp_locked_pct"] is None or s["lp_locked_pct"] < g["min_lp_locked_pct"]:
        fails.append(f"LP locked {s['lp_locked_pct'] if s['lp_locked_pct'] is not None else 'unknown'}%")
    if s["top10_pct"] > g["max_top10_holders_pct"]:
        fails.append(f"top 10 hold {s['top10_pct']:.1f}%")
    if s["max_holder_pct"] > g["max_single_holder_pct"]:
        fails.append(f"one wallet holds {s['max_holder_pct']:.1f}%")
    if s["creator_pct"] > g["max_creator_pct"]:
        fails.append(f"creator holds {s['creator_pct']:.1f}%")
    if s["score_norm"] is not None and s["score_norm"] > g["max_rugcheck_score_normalised"]:
        fails.append(f"RugCheck risk score {s['score_norm']:.0f}")
    if s["graph_insiders"] > g["max_graph_insiders"]:
        fails.append(f"{s['graph_insiders']} linked insider wallets")
    if g["block_on_danger_risks"] and s["danger"]:
        fails.append("danger flags: " + ", ".join(s["danger"]))
    blocked = {n.lower() for n in g.get("block_risk_names", [])}
    hits = [n for n in s.get("risk_names", []) if n.lower() in blocked]
    if hits:
        fails.append("RugCheck: " + ", ".join(hits))
    if s.get("holders_total") is not None and s["holders_total"] < g.get("min_total_holders", 0):
        fails.append(f"only {s['holders_total']} holders")
    return fails


# ------------------------------------------------------------------ score + tier
def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def score(m: dict, s: dict, cfg: dict) -> tuple[int, dict]:
    """0-100. Momentum 25, Flow 25, Breadth 20, Safety 20, Presence 10."""
    para = cfg["scoring"]["parabolic_h1_pct"]
    # Momentum: rising but not already vertical
    mom = 0.6 * clamp(m["pc_h1"] / 100) + 0.4 * clamp((m["pc_m5"] + 5) / 20)
    if m["pc_h1"] > para:
        mom *= 0.4
    # Flow: turnover vs liquidity and acceleration vs the 6h average
    turnover = m["vol_h1"] / max(m["liq"], 1)
    accel = m["vol_h1"] / max(m["vol_h6"] / 6, 1)
    flow = 0.6 * clamp(turnover / 3) + 0.4 * clamp((accel - 0.8) / 1.7)
    # Breadth: many distinct buyers, buyers outnumber sellers
    sc_cfg = cfg["scoring"]
    buyers = m["buyers_h1"] if m["buyers_h1"] is not None else m["buys_h1"] / 3
    breadth = (0.45 * clamp(buyers / sc_cfg.get("breadth_full_buyers_h1", 300))
               + 0.35 * clamp((m["bs_ratio_h1"] - 0.8) / 0.8)
               + 0.2 * clamp(m["txns_h1"] / sc_cfg.get("breadth_full_txns_h1", 1500)))
    # Safety: low concentration, no insiders, low RugCheck risk
    sn = s["score_norm"] if s["score_norm"] is not None else 50
    safety = (0.35 * clamp(1 - s["top10_pct"] / 30) + 0.25 * clamp(1 - sn / 70)
              + 0.25 * clamp(1 - s["graph_insiders"] / 10) + 0.15 * clamp(1 - len(s["warn"]) / 4))
    # Presence: real socials (paid boosts count a little, they can also be scam marketing)
    pres = 0.35 * bool(m["twitter"]) + 0.3 * bool(m["website"]) + 0.2 * bool(m["telegram"]) + 0.15 * bool(m["boosts"] or m.get("ds_profile"))
    parts = {"momentum": 25 * mom, "flow": 25 * flow, "breadth": 20 * breadth, "safety": 20 * safety, "presence": 10 * pres}
    return round(sum(parts.values())), {k: round(v, 1) for k, v in parts.items()}


def tier(m: dict) -> str:
    """Early Bird lane first; the Blueprint's DexScreener tiers once a coin is bigger."""
    if m.get("lane") == "Launch":
        return "Launch Scalp · $2K-$7K, on the pump.fun curve"
    if m["fdv"] < 100e3 or m["age_h"] < 1:
        return "Early Bird · Just Migrated"
    age = m["age_h"]
    if m["liq"] >= 1e6 and m["fdv"] >= 20e6 and age >= 720 and m["vol_h24"] >= 10e6:
        return "Large cap"
    if m["liq"] >= 1e5 and m["fdv"] >= 1e6 and 48 <= age <= 720 and m["vol_h24"] >= 1.5e6:
        return "Mid cap"
    if m["liq"] >= 15e3 and m["fdv"] >= 1e5 and age <= 72 and m["vol_h1"] >= 1e5 and m["vol_h24"] >= 1e6:
        return "Degen"
    if m["liq"] >= 10e3 and m["fdv"] >= 1e5 and age <= 48 and m["vol_h1"] >= 2e4:
        return "Super Degen"
    return "Early (below Blueprint tiers)"


# ------------------------------------------------------------------ thesis
def money(x: float) -> str:
    if x >= 1e6:
        return f"${x/1e6:.2f}M"
    if x >= 1e3:
        return f"${x/1e3:.1f}K"
    return f"${x:,.0f}"


def thesis(m: dict, s: dict, cfg: dict) -> dict:
    why = [
        (f"Still on the pump.fun curve at {money(m['fdv'])} market cap, {m['age_h']*60:.0f} min old, "
         if m.get("lane") == "Launch" else
         f"Migrated to {m['dex']} {m['age_h']*60:.0f} min ago at {money(m['fdv'])} market cap, ")
        + f"trading {money(m['vol_h1'])} in the last hour ({m['vol_h1']/max(m['liq'],1):.1f}x its liquidity).",
        f"{m['buys_h1']} buys vs {m['sells_h1']} sells in 1h"
        + (f" from {m['buyers_h1']} different wallets" if m["buyers_h1"] is not None else "")
        + f"; price {m['pc_h1']:+.0f}% 1h, {m['pc_m5']:+.0f}% last 5m.",
        f"Safety layer passed: mint and freeze revoked, LP {s['lp_locked_pct']:.0f}% locked/burned, "
        f"top 10 wallets hold {s['top10_pct']:.1f}%, creator {s['creator_pct']:.1f}%, "
        f"{s['graph_insiders']} linked insider wallets.",
    ]
    risks = []
    if m["pc_h1"] > cfg["scoring"]["parabolic_h1_pct"]:
        risks.append(f"Already up {m['pc_h1']:.0f}% this hour: chasing risk, early buyers may sell into you.")
    if m["sells_m5"] > m["buys_m5"]:
        risks.append("Sellers outnumber buyers in the last 5 minutes.")
    if m["fdv_liq"] > 8:
        risks.append(f"FDV is {m['fdv_liq']:.1f}x liquidity: thin pool, big slippage on exit.")
    if not (m["twitter"] or m["website"]):
        risks.append("No X account or website listed.")
    if m["boosts"]:
        risks.append(f"{m['boosts']} paid DexScreener boosts active: promotion, not proof.")
    for w in s["warn"][:4]:
        risks.append(f"RugCheck warning: {w}.")
    if m.get("dev_buy_pct") is not None:
        why.append(f"Live feed: dev bought {m['dev_buy_pct']:.1f}% of supply at launch; this creator has launched "
                   f"{m.get('creator_launches', 1)} coin(s) since the bot started watching.")
    if m.get("launch_block_buys") is not None:
        why.append(f"On-chain launch check: {m['launch_block_buys']} buys in the creation block, "
                   f"{m['first_5s_buys']} in the first 5 seconds.")
    if s["creator_pct"] == 0:
        risks.append("Creator wallet holds 0%: the dev already sold (or never bought).")
    if s["flagged_insiders"]:
        risks.append(f"{s['flagged_insiders']} top holders flagged as insiders.")
    if m.get("lane") == "Launch":
        risks.append("Minutes-old coin: most launches go to zero. This is a scalp, not a hold.")
    if not risks:
        risks.append("No automatic red flags, which does not mean safe. Every memecoin can go to zero.")
    sp = cfg.get("scalp")
    if sp:
        p0 = m["price_usd"]
        invalid = (f"Scalp plan from the alert price ${p0:.8f}: sell half at +{sp['take_profit_1_pct']}% "
                   f"(${p0*(1+sp['take_profit_1_pct']/100):.8f}), the rest at +{sp['take_profit_2_pct']}% "
                   f"(${p0*(1+sp['take_profit_2_pct']/100):.8f}); stop at -{sp['stop_loss_pct']}% "
                   f"(${p0*(1-sp['stop_loss_pct']/100):.8f}); out after {sp['time_stop_minutes']} min no matter what. "
                   f"By the time you see this the price has moved: skip it if it's already up more than "
                   f"{sp['max_chase_pct']}% from the alert price.")
    else:
        invalid = (f"Walk away if liquidity falls below {money(m['liq']*0.75)} (-25%), price loses 30% from "
                   f"${m['price_usd']:.8f}, or sells overtake buys on the 1h.")
    return {"why": why, "risks": risks, "invalidation": invalid}

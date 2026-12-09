"""Free data sources for the Memecoin Flow Scanner. No API keys needed.

- GeckoTerminal  : discovery (newest PumpSwap pools, trending pools), unique buyers/sellers, candles
- DexScreener    : discovery (latest paid profiles / boosts) and the market data every gate uses
- RugCheck       : the safety layer (mint/freeze authority, LP lock, holders, insiders, risk flags)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import requests

GT = "https://api.geckoterminal.com/api/v2"
DS = "https://api.dexscreener.com"
RC = "https://api.rugcheck.xyz/v1"
HEADERS = {"User-Agent": "memecoin-flow-scanner/1.0", "Accept": "application/json"}


class Http:
    """GET JSON with retries and polite backoff on 429 / 5xx."""

    def __init__(self, timeout: int = 20, min_gap: float = 0.25):
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.timeout = timeout
        self.min_gap = min_gap
        self._last = 0.0
        self.calls = 0
        self.errors: list[str] = []

    def get_json(self, url: str, params: dict | None = None, retries: int = 3):
        for attempt in range(retries):
            wait = self.min_gap - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            self.calls += 1
            try:
                r = self.s.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as e:
                self.errors.append(f"{url}: {e}")
                time.sleep(1.5 * (attempt + 1))
                continue
            if r.status_code == 200:
                try:
                    return r.json()
                except ValueError:
                    self.errors.append(f"{url}: bad JSON")
                    return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(3 * (attempt + 1))
                continue
            self.errors.append(f"{url}: HTTP {r.status_code}")
            return None
        return None


def _post_json(self, url: str, body: dict, retries: int = 3):
    for attempt in range(retries):
        wait = self.min_gap - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.time()
        self.calls += 1
        try:
            r = self.s.post(url, json=body, timeout=self.timeout)
        except requests.RequestException as e:
            self.errors.append(f"{url}: {e}")
            time.sleep(1.5 * (attempt + 1))
            continue
        if r.status_code == 200:
            try:
                return r.json()
            except ValueError:
                return None
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(3 * (attempt + 1))
            continue
        self.errors.append(f"{url}: HTTP {r.status_code}")
        return None
    return None


Http.post_json = _post_json


class FixtureHttp(Http):
    """Offline mode for tests: answers from a JSON file of {url_key: payload}."""

    def __init__(self, fixture_file: str | Path):
        super().__init__()
        self.data = json.loads(Path(fixture_file).read_text())

    def get_json(self, url: str, params: dict | None = None, retries: int = 3):
        self.calls += 1
        for key, payload in self.data.items():
            if url.endswith(key) or key in url:
                return payload
        return None

    def post_json(self, url: str, body: dict, retries: int = 3):
        self.calls += 1
        params = body.get("params") or []
        return self.data.get(f"rpc:{body.get('method')}:{params[0] if params else ''}")


# ---------------------------------------------------------------- GeckoTerminal
def _gt_pool_record(item: dict) -> dict | None:
    attrs = item.get("attributes") or {}
    rel = item.get("relationships") or {}
    base_id = (((rel.get("base_token") or {}).get("data") or {}).get("id")) or ""
    dex_id = (((rel.get("dex") or {}).get("data") or {}).get("id")) or ""
    if not base_id.startswith("solana_"):
        return None
    tx_h1 = ((attrs.get("transactions") or {}).get("h1")) or {}
    return {
        "mint": base_id.split("_", 1)[1],
        "pool": attrs.get("address"),
        "gt_dex": dex_id,
        "buyers_h1": tx_h1.get("buyers"),
        "sellers_h1": tx_h1.get("sellers"),
        "reserve_usd": _num(attrs.get("reserve_in_usd")),
        "fdv_usd": _num(attrs.get("fdv_usd")),
    }


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def gt_dex_pools(http: Http, dex: str, pages: int) -> list[dict]:
    out = []
    for p in range(1, pages + 1):
        # default order = most transactions in 24h (the public API rejects a "newest first" sort)
        js = http.get_json(f"{GT}/networks/solana/dexes/{dex}/pools", {"page": p})
        for item in (js or {}).get("data") or []:
            rec = _gt_pool_record(item)
            if rec:
                out.append(rec)
    return out


def gt_new_pools(http: Http, pages: int, dexes: list[str]) -> list[dict]:
    """Newest Solana pools (all DEXes), kept only for the given dex ids, e.g. brand-new pump.fun launches."""
    out = []
    for p in range(1, pages + 1):
        js = http.get_json(f"{GT}/networks/solana/new_pools", {"page": p})
        for item in (js or {}).get("data") or []:
            rec = _gt_pool_record(item)
            if rec and (not dexes or rec["gt_dex"] in dexes):
                out.append(rec)
    return out


def gt_pools_multi(http: Http, pools: list[str]) -> dict[str, dict]:
    """Current reserve (curve liquidity) and unique buyers for up to 30 pools per request."""
    out: dict[str, dict] = {}
    for i in range(0, len(pools), 30):
        js = http.get_json(f"{GT}/networks/solana/pools/multi/{','.join(pools[i:i + 30])}")
        for item in (js or {}).get("data") or []:
            rec = _gt_pool_record(item)
            if rec and rec.get("pool"):
                out[rec["pool"]] = rec
    return out


def gt_trending(http: Http, pages: int) -> list[dict]:
    out = []
    for p in range(1, pages + 1):
        js = http.get_json(f"{GT}/networks/solana/trending_pools", {"page": p})
        for item in (js or {}).get("data") or []:
            rec = _gt_pool_record(item)
            if rec:
                out.append(rec)
    return out


def gt_pool(http: Http, pool: str) -> dict | None:
    js = http.get_json(f"{GT}/networks/solana/pools/{pool}")
    data = (js or {}).get("data")
    return _gt_pool_record(data) if data else None


def gt_ohlcv(http: Http, pool: str, minutes: int = 5, limit: int = 96) -> list[list[float]]:
    js = http.get_json(
        f"{GT}/networks/solana/pools/{pool}/ohlcv/minute",
        {"aggregate": minutes, "limit": limit},
    )
    rows = ((((js or {}).get("data") or {}).get("attributes") or {}).get("ohlcv_list")) or []
    return sorted(rows, key=lambda r: r[0])  # [ts, open, high, low, close, volume]


# ---------------------------------------------------------------- DexScreener
def ds_latest_mints(http: Http, use_profiles: bool, use_boosts: bool) -> dict[str, set]:
    """Solana mints with a fresh paid DexScreener profile or boost -> {mint: {'profile','boost'}}."""
    found: dict[str, set] = {}
    feeds = []
    if use_profiles:
        feeds.append(("profile", f"{DS}/token-profiles/latest/v1"))
    if use_boosts:
        feeds.append(("boost", f"{DS}/token-boosts/latest/v1"))
    for tag, url in feeds:
        js = http.get_json(url)
        items = js if isinstance(js, list) else (js or {}).get("data") or []
        for it in items:
            if it.get("chainId") == "solana" and it.get("tokenAddress"):
                found.setdefault(it["tokenAddress"], set()).add(tag)
    return found


def ds_best_pairs(http: Http, mints: list[str], allowed_dex: list[str]) -> dict[str, dict]:
    """Best (deepest-liquidity) allowed pair per mint, via /tokens/v1 in batches of 30."""
    best: dict[str, dict] = {}
    for i in range(0, len(mints), 30):
        chunk = mints[i : i + 30]
        js = http.get_json(f"{DS}/tokens/v1/solana/{','.join(chunk)}")
        pairs = js if isinstance(js, list) else (js or {}).get("pairs") or []
        for p in pairs:
            mint = ((p.get("baseToken") or {}).get("address")) or ""
            if mint not in chunk or p.get("dexId") not in allowed_dex:
                continue
            liq = ((p.get("liquidity") or {}).get("usd")) or 0
            if mint not in best or liq > (((best[mint].get("liquidity") or {}).get("usd")) or 0):
                best[mint] = p
    return best


def ds_search(http: Http, q: str) -> list[dict]:
    """DexScreener pair search by name/symbol (used to spot copycat tokens)."""
    from urllib.parse import quote
    js = http.get_json(f"{DS}/latest/dex/search?q={quote(q)}")
    return (js or {}).get("pairs") or []


# ---------------------------------------------------------------- Solana RPC (free, public)
def launch_activity(http: Http, rpc_url: str, mint: str, max_pages: int = 2) -> dict | None:
    """Who traded in the coin's first moments, from the public Solana RPC (the same on-chain data that
    Trojan/Aliens/GMGN show as bundles and snipers). Signatures come newest-first, so for a young coin the
    last one is the creation transaction. Returns None if the coin has more history than we page through."""
    sigs, before = [], None
    for _ in range(max_pages):
        opts = {"limit": 1000}
        if before:
            opts["before"] = before
        js = http.post_json(rpc_url, {"jsonrpc": "2.0", "id": 1, "method": "getSignaturesForAddress",
                                      "params": [mint, opts]})
        page = (js or {}).get("result")
        if not page:
            break
        sigs += page
        if len(page) < 1000:
            break
        before = page[-1]["signature"]
    else:
        return None  # older than we can see cheaply
    ok = [s for s in sigs if not s.get("err")]
    if not ok:
        return None
    create = ok[-1]
    slot0, t0 = create.get("slot"), create.get("blockTime")
    rest = ok[:-1]
    return {
        "launch_block_buys": sum(1 for s in rest if s.get("slot") == slot0),
        "first_5s_buys": sum(1 for s in rest if t0 and s.get("blockTime") and s["blockTime"] - t0 <= 5),
        "total_txs": len(ok),
    }


# ---------------------------------------------------------------- RugCheck
_RC_CACHE: dict[str, tuple[float, dict]] = {}


def rc_report(http: Http, mint: str, cache_minutes: float = 0) -> dict | None:
    """RugCheck report, cached in memory between 2-minute scans to stay polite to the free API."""
    hit = _RC_CACHE.get(mint)
    if hit and cache_minutes and time.time() - hit[0] < cache_minutes * 60:
        return hit[1]
    rep = http.get_json(f"{RC}/tokens/{mint}/report")
    if rep:
        _RC_CACHE[mint] = (time.time(), rep)
    return rep

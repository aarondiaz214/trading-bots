"""Live pump.fun launch feed from PumpPortal's free data websocket (no API key, no sign-up).

Streams every pump.fun token creation and graduation the moment it lands on-chain. Runs in a background
thread for the whole ~5.6 h GitHub run, so the scanner:
  * sees every launch within seconds instead of polling GeckoTerminal's new-pools page,
  * knows each coin's creator wallet and the dev's first buy (how much supply the dev took at launch),
  * counts how many coins each creator launched while the bot has been watching (serial launchers),
  * knows which earlier coin first used a name/ticker (copycats), before DexScreener even lists the copy.

Free streams used: subscribeNewToken, subscribeMigration. Per-trade streams are metered (paid) and not used.
PumpPortal asks for ONE websocket connection per client; this module keeps exactly one and reconnects politely.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import defaultdict

URL = "wss://pumpportal.fun/api/data"
TOTAL_SUPPLY = 1_000_000_000  # every pump.fun coin


def _norm(x) -> str:
    return "".join(ch for ch in str(x or "").lower() if ch.isalnum())


class LaunchFeed:
    """Thread-safe store of launches seen on the stream. `handle()` is pure and unit-tested."""

    def __init__(self, keep_hours: float = 6.0):
        self.lock = threading.Lock()
        self.keep = keep_hours * 3600
        self.launches: dict[str, dict] = {}                  # mint -> launch info
        self.by_creator: dict[str, list[float]] = defaultdict(list)
        self.first_by_name: dict[str, dict] = {}             # normalized name/ticker -> first launch
        self.migrated: set[str] = set()
        self.connected = False
        self.messages = 0
        self.connects = 0
        self.last_error = ""
        self.started = time.time()

    # ------------------------------------------------------------------ message handling
    def handle(self, msg: dict, now: float | None = None) -> None:
        now = now or time.time()
        tx = msg.get("txType")
        mint = msg.get("mint")
        if not mint:
            return
        with self.lock:
            self.messages += 1
            if tx == "create":
                creator = msg.get("traderPublicKey") or ""
                initial = float(msg.get("initialBuy") or 0)          # tokens the dev bought at launch
                info = {
                    "t": now, "creator": creator, "name": msg.get("name") or "", "symbol": msg.get("symbol") or "",
                    "dev_buy_pct": initial / TOTAL_SUPPLY * 100, "dev_buy_sol": float(msg.get("solAmount") or 0),
                    "mcap_sol": float(msg.get("marketCapSol") or 0), "pool": msg.get("pool") or "pump",
                }
                self.launches[mint] = info
                if creator:
                    self.by_creator[creator].append(now)
                for key in {_norm(info["name"]), _norm(info["symbol"])}:
                    if len(key) >= 2 and key not in self.first_by_name:
                        self.first_by_name[key] = {"mint": mint, "symbol": info["symbol"], "t": now}
            elif tx == "migrate":
                self.migrated.add(mint)
            self._prune(now)

    def _prune(self, now: float) -> None:
        if self.messages % 500:
            return
        cut = now - self.keep
        for m in [m for m, v in self.launches.items() if v["t"] < cut]:
            del self.launches[m]
        for c in list(self.by_creator):
            self.by_creator[c] = [t for t in self.by_creator[c] if t >= cut]
            if not self.by_creator[c]:
                del self.by_creator[c]
        for k in [k for k, v in self.first_by_name.items() if v["t"] < cut]:
            del self.first_by_name[k]

    # ------------------------------------------------------------------ queries used by the scanner
    def recent_mints(self, since_seconds: float, now: float | None = None) -> dict[str, float]:
        now = now or time.time()
        with self.lock:
            return {m: v["t"] for m, v in self.launches.items() if now - v["t"] <= since_seconds}

    def info(self, mint: str) -> dict | None:
        with self.lock:
            v = self.launches.get(mint)
            if not v:
                return None
            out = dict(v)
            out["creator_launches"] = len(self.by_creator.get(v["creator"], [])) if v["creator"] else 0
            return out

    def first_with_name(self, mint: str, name: str, symbol: str) -> dict | None:
        """The earliest OTHER coin the stream saw with this name or ticker, if any."""
        with self.lock:
            for key in (_norm(symbol), _norm(name)):
                first = self.first_by_name.get(key)
                if len(key) >= 2 and first and first["mint"] != mint:
                    return first
        return None

    def status(self) -> dict:
        with self.lock:
            return {"connected": self.connected, "launches": len(self.launches), "messages": self.messages,
                    "connects": self.connects, "minutes": round((time.time() - self.started) / 60),
                    "last_error": self.last_error}

    # ------------------------------------------------------------------ websocket loop
    async def _run(self) -> None:
        import websockets  # installed on GitHub Actions via requirements.txt
        backoff = 5
        while True:
            try:
                async with websockets.connect(URL, ping_interval=20, ping_timeout=20, max_size=2**20) as ws:
                    with self.lock:
                        self.connected, self.connects = True, self.connects + 1
                    await ws.send(json.dumps({"method": "subscribeNewToken"}))
                    await ws.send(json.dumps({"method": "subscribeMigration"}))
                    backoff = 5
                    async for raw in ws:
                        try:
                            msg = json.loads(raw)
                        except ValueError:
                            continue
                        if isinstance(msg, dict):
                            self.handle(msg)
            except Exception as e:  # network drop, ban, server restart
                with self.lock:
                    self.connected, self.last_error = False, repr(e)[:200]
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 300)  # stay polite: one connection, slow reconnects

    def start(self) -> "LaunchFeed":
        try:
            import websockets  # noqa: F401
        except ImportError:
            self.last_error = "websockets library not installed; live feed off"
            return self
        threading.Thread(target=lambda: asyncio.run(self._run()), name="pumpportal-feed", daemon=True).start()
        return self


FEED: LaunchFeed | None = None  # set by scanner.loop() when the live feed is enabled

"""Offline tests: fake API responses for 5 coins, one of which should alert.

Run from the repo root:  python -m unittest memecoin_flow.tests.test_offline -v
Regenerate the CLI demo fixture:  python -m memecoin_flow.tests.test_offline make
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from memecoin_flow import scanner, sources, stream
from memecoin_flow.alerts import Telegram, make_chart
from memecoin_flow.analysis import market_metrics

FIX = Path(__file__).parent / "fixtures" / "sample.json"
NOW = 1_796_000_000.0
SOL = "So11111111111111111111111111111111111111112"


def addr(tag: str) -> str:
    return (tag + "x" * 44)[:44]


COINS = {
    #  name     dex        age_h  liq     fdv      vol_h1  vol_h6  buys sells pc_h1  rug-profile
    "GOOD":    ("pumpfun",  0.05, 3500,   5500,   12000,  12000,  250, 120,  80, "clean"),   # just launched
    "MINTY":   ("pumpfun",  0.1,  3200,   5000,    9000,   9000,  200, 120,  40, "mint"),
    "THIN":    ("pumpfun",  0.02,  600,   1500,    2000,   2000,   40,  30,  10, "clean"),
    "CLUSTER": ("pumpfun",  0.1,  3400,   6000,   12000,  12000,  250, 150,  60, "whale"),
    "TOOBIG":  ("pumpswap", 6.0, 200000, 5000000, 400000, 900000, 900, 700,  20, "clean"),
    "COPY":    ("pumpfun",  0.05, 3500,   5500,   12000,  12000,  250, 120,  80, "clean"),   # older COPY exists
    "DUMPY":   ("pumpfun",  0.05, 3500,   5500,   12000,  12000,  250, 120,  80, "clean"),   # 5m sellers > buyers
}


def pair_obj(sym, dex, age_h, liq, fdv, v1, v6, buys, sells, pc1, now):
    return {
        "chainId": "solana", "dexId": dex, "pairAddress": addr("POOL" + sym),
        "baseToken": {"address": addr("MINT" + sym), "name": sym.title() + " Coin", "symbol": sym},
        "quoteToken": {"address": SOL, "symbol": "SOL"},
        "priceUsd": str(fdv / 1e9), "fdv": fdv, "marketCap": fdv,
        **({} if dex == "pumpfun" else {"liquidity": {"usd": liq}}), "pairCreatedAt": int((now - age_h * 3600) * 1000),
        "volume": {"m5": v1 / 10, "h1": v1, "h6": v6, "h24": v6 * 1.3},
        "txns": {"m5": {"buys": buys // 10, "sells": sells // 12}, "h1": {"buys": buys, "sells": sells}},
        "priceChange": {"m5": 4, "h1": pc1, "h6": pc1 * 1.5},
        "info": {"websites": [{"url": "https://example.org"}],
                 "socials": [{"platform": "twitter", "handle": sym.lower() + "coin"},
                             {"platform": "telegram", "handle": sym.lower()}]},
    }


def rug_obj(sym, profile):
    pool, vault = addr("POOL" + sym), addr("VAULT" + sym)
    holders = [{"address": vault, "owner": pool, "pct": 20.0, "insider": False}]
    pcts = [3, 2.5, 2, 1.8, 1.6, 1.4, 1.2, 1.1, 1.0, 0.9, 0.8]
    if profile == "whale":
        pcts = [25] + pcts
    holders += [{"address": addr(f"H{i}{sym}"), "owner": addr(f"O{i}{sym}"), "pct": p, "insider": False}
                for i, p in enumerate(pcts)]
    return {
        "mint": addr("MINT" + sym),
        "token": {"supply": 1_000_000_000_000_000, "mintAuthority": addr("AUTH") if profile == "mint" else None,
                  "freezeAuthority": None},
        "mintAuthority": addr("AUTH") if profile == "mint" else None, "freezeAuthority": None,
        "creatorBalance": 0, "rugged": False, "score_normalised": 12, "graphInsidersDetected": 2,
        "risks": [{"name": "Low amount of LP Providers", "level": "warn", "score": 400}],
        "topHolders": holders,
        "markets": [{"pubkey": pool, "liquidityAAccount": vault, "lp": {"lpLockedPct": 100.0}}],
        "totalHolders": 1800,
    }


def build_fixture(now: float) -> dict:
    gt_items, pairs, data = [], [], {}
    for sym, (dex, age, liq, fdv, v1, v6, b, s, pc1, prof) in COINS.items():
        pairs.append(pair_obj(sym, dex, age, liq, fdv, v1, v6, b, s, pc1, now))
        gt_items.append({"attributes": {"address": addr("POOL" + sym), "reserve_in_usd": str(liq), "fdv_usd": str(fdv),
                                        "transactions": {"h1": {"buyers": 420 if sym == "GOOD" else 150,
                                                                "sellers": 200}}},
                         "relationships": {"base_token": {"data": {"id": "solana_" + addr("MINT" + sym)}},
                                           "dex": {"data": {"id": "pump-fun" if dex == "pumpfun" else dex}}}})
        data[f"rugcheck.xyz/v1/tokens/{addr('MINT' + sym)}/report"] = rug_obj(sym, prof)
    # candles first: their URL also contains the pool path
    t0 = int(now) - 96 * 300
    data[f"pools/{addr('POOLGOOD')}/ohlcv/minute"] = {"data": {"attributes": {"ohlcv_list": [
        [t0 + i * 300, p := 0.0004 * (1 + 0.6 * i / 96 + 0.05 * math.sin(i / 4)), p * 1.03, p * 0.97, p * 1.01, 2000 + 40 * i]
        for i in range(96)]}}}
    for pr in pairs:
        if pr["baseToken"]["symbol"] == "DUMPY":
            pr["txns"]["m5"] = {"buys": 5, "sells": 18}
    data["search?q=COPY"] = {"pairs": [{"chainId": "solana", "baseToken": {"address": addr("ORIGCOPY"), "symbol": "COPY",
                                        "name": "Copy Original"}, "pairCreatedAt": int((now - 86400) * 1000), "marketCap": 2500000}]}
    data["latest/dex/search"] = {"pairs": []}
    data["pools/multi/"] = {"data": gt_items}
    data["new_pools"] = {"data": gt_items}
    data["dexes/pump-fun/pools"] = {"data": gt_items}
    data["trending_pools"] = {"data": []}
    data["token-profiles/latest/v1"] = [{"chainId": "solana", "tokenAddress": addr("MINTGOOD")}]
    data["token-boosts/latest/v1"] = []
    data["/tokens/v1/solana/"] = pairs
    return data


class FlowScannerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        fx = Path(self.tmp.name) / "fx.json"
        fx.write_text(json.dumps(build_fixture(NOW)))
        self.http = sources.FixtureHttp(fx)
        self.cfg = json.loads((Path(scanner.__file__).parent / "config.json").read_text())
        # keep the real state folder untouched
        self.p1 = mock.patch.object(scanner, "STATE", Path(self.tmp.name) / "seen.json")
        self.p2 = mock.patch.object(scanner, "LAST_RUN", Path(self.tmp.name) / "last.json")
        self.p3 = mock.patch.object(scanner, "ALERTED_NAMES", Path(self.tmp.name) / "names.json")
        self.p1.start(); self.p2.start(); self.p3.start()

    def tearDown(self):
        self.p1.stop(); self.p2.stop(); self.p3.stop(); self.tmp.cleanup()

    def test_launch_scalp(self):
        rep = scanner.run(self.cfg, self.http, Telegram(token="", chat_id=""), dry=True, now=NOW)
        self.assertEqual([a["symbol"] for a in rep["alerts"]], ["GOOD"])
        self.assertIn("Launch Scalp", rep["alerts"][0]["tier"])      # liquidity came from GeckoTerminal's curve reserve
        self.assertEqual(rep["lanes"].get("Launch"), 6)
        self.assertTrue(any("copycat of older $COPY" in r for r in rep["rejects"]["COPY"]))
        self.assertTrue(any("sellers outnumber buyers last 5m" in r for r in rep["rejects"]["DUMPY"]))
        self.assertIn("mint authority still active", rep["rejects"]["MINTY"])
        self.assertTrue(any("liquidity" in r for r in rep["rejects"]["THIN"]))
        self.assertTrue(any("one wallet holds" in r for r in rep["rejects"]["CLUSTER"]))
        self.assertTrue(any("too high" in r for r in rep["rejects"]["TOOBIG"]))

    def test_scalp_plan_in_alert(self):
        from memecoin_flow.analysis import parse_rugcheck, thesis
        m = market_metrics(build_fixture(NOW)["/tokens/v1/solana/"][0], NOW)
        plan = thesis(m, parse_rugcheck(rug_obj("GOOD", "clean")), self.cfg)["invalidation"]
        self.assertIn("sell half at +30%", plan)
        self.assertIn("stop at -30%", plan)
        self.assertIn("out after 10 min", plan)

    def test_copycat_of_our_own_alert_and_rugcheck_flag(self):
        from memecoin_flow.analysis import parse_rugcheck, safety_gate
        m = market_metrics(build_fixture(NOW)["/tokens/v1/solana/"][0], NOW)
        names = {"good": {"mint": "someOtherMint", "symbol": "GOOD", "t": NOW - 3600}}
        self.assertIn("already alerted", scanner.copycat_reason(self.http, m, self.cfg, names, NOW))
        rep = rug_obj("GOOD", "clean"); rep["risks"].append({"name": "Copycat token", "level": "warn"})
        self.assertIn("RugCheck: Copycat token", safety_gate(parse_rugcheck(rep), self.cfg["safety_gates"]))

    def _feed_with(self, *msgs):
        feed = stream.LaunchFeed()
        for i, (mint, creator, name, sym, initial) in enumerate(msgs):
            feed.handle({"txType": "create", "mint": mint, "traderPublicKey": creator, "name": name, "symbol": sym,
                         "initialBuy": initial, "solAmount": 1.0, "marketCapSol": 30}, now=NOW - 600 + i)
        return feed

    def test_live_feed_blocks_serial_launcher_and_big_dev_buy(self):
        good, cl = addr("MINTGOOD"), addr("MINTCLUSTER")
        feed = self._feed_with(*[(addr(f"OLD{i}"), "devA", f"x{i}", f"X{i}", 1e7) for i in range(4)],
                               (good, "devA", "Good Coin", "GOOD", 1e7),          # 5th coin from devA
                               (cl, "devB", "Cluster Coin", "CLUSTER", 2.5e8))    # dev took 25%
        with mock.patch.object(stream, "FEED", feed):
            rep = scanner.run(self.cfg, self.http, Telegram(token="", chat_id=""), dry=True, now=NOW)
        self.assertEqual(rep["alerts"], [])
        self.assertIn("serial launcher", rep["rejects"]["GOOD"][0])
        self.assertIn("dev bought 25.0% of supply", rep["rejects"]["CLUSTER"][0])
        self.assertIn(addr("OLD0"), scanner.WATCH)                           # live launches join the watchlist

    def test_live_feed_copycat_and_clean_pass(self):
        good = addr("MINTGOOD")
        feed = self._feed_with((addr("FIRSTGOOD"), "devZ", "good", "GOOD", 1e7), (good, "devA", "Good Coin", "GOOD", 2e7))
        with mock.patch.object(stream, "FEED", feed):
            rep = scanner.run(self.cfg, self.http, Telegram(token="", chat_id=""), dry=True, now=NOW)
        self.assertIn("launched earlier with the same name (live feed)", rep["rejects"]["GOOD"][0])
        feed2 = self._feed_with((good, "devA", "Good Coin", "GOOD", 2e7))
        with mock.patch.object(stream, "FEED", feed2):
            rep2 = scanner.run(self.cfg, self.http, Telegram(token="", chat_id=""), dry=True, now=NOW)
        self.assertEqual([a["symbol"] for a in rep2["alerts"]], ["GOOD"])     # 2% dev buy, 1 launch: passes
        self.assertTrue(rep2["live_feed"]["launches"] == 1)

    def _sigs(self, slot0, t0, same_block, first5, later):
        rows = [{"signature": f"s{i}", "slot": slot0 + 20, "blockTime": t0 + 60, "err": None} for i in range(later)]
        rows += [{"signature": f"f{i}", "slot": slot0 + 3, "blockTime": t0 + 2, "err": None} for i in range(first5)]
        rows += [{"signature": f"b{i}", "slot": slot0, "blockTime": t0, "err": None} for i in range(same_block)]
        rows += [{"signature": "create", "slot": slot0, "blockTime": t0, "err": None}]
        return {"result": rows}

    def test_chain_check_blocks_bundled_launch(self):
        key = f"rpc:getSignaturesForAddress:{addr('MINTGOOD')}"
        self.http.data[key] = self._sigs(1000, int(NOW) - 900, same_block=4, first5=1, later=50)
        rep = scanner.run(self.cfg, self.http, Telegram(token="", chat_id=""), dry=True, now=NOW)
        self.assertEqual(rep["alerts"], [])
        self.assertIn("bundled launch: 4 buys in the same block", rep["rejects"]["GOOD"][0])
        self.http.data[key] = self._sigs(1000, int(NOW) - 900, same_block=0, first5=35, later=50)
        rep = scanner.run(self.cfg, self.http, Telegram(token="", chat_id=""), dry=True, now=NOW)
        self.assertIn("sniped: 35 buys in the first 5 seconds", rep["rejects"]["GOOD"][0])
        self.http.data[key] = self._sigs(1000, int(NOW) - 900, same_block=1, first5=3, later=50)
        rep = scanner.run(self.cfg, self.http, Telegram(token="", chat_id=""), dry=True, now=NOW)
        self.assertEqual([a["symbol"] for a in rep["alerts"]], ["GOOD"])   # light sniping is normal: passes

    def test_pool_vault_is_not_counted_as_a_whale(self):
        from memecoin_flow.analysis import parse_rugcheck
        s = parse_rugcheck(rug_obj("GOOD", "clean"))
        self.assertLess(s["top10_pct"], 20)                # the 20% pool vault is excluded
        self.assertEqual(s["lp_locked_pct"], 100.0)

    def test_cooldown_blocks_repeat_alert(self):
        tg = Telegram(token="", chat_id="")
        first = scanner.run(self.cfg, self.http, tg, dry=False, now=NOW)   # saves state (patched path)
        second = scanner.run(self.cfg, self.http, tg, dry=False, now=NOW + 600)
        self.assertEqual(len(first["alerts"]), 1)
        self.assertEqual(len(second["alerts"]), 0)

    def test_chart_renders(self):
        rows = self.http.get_json(f"x/pools/{addr('POOLGOOD')}/ohlcv/minute")["data"]["attributes"]["ohlcv_list"]
        m = market_metrics(build_fixture(NOW)["/tokens/v1/solana/"][0], NOW)
        png = make_chart(rows, m, 5)
        self.assertTrue(png and png[:4] == b"\x89PNG")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "make":
        FIX.parent.mkdir(parents=True, exist_ok=True)
        FIX.write_text(json.dumps(build_fixture(time.time()), indent=1))
        print(f"wrote {FIX}")
    else:
        unittest.main()

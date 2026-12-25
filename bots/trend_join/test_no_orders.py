"""Proves Trend Join v2 cannot create, change or cancel an order. No network, no keys needed.
Run:  python bots/trend_join/test_no_orders.py"""
import os
import pathlib
import re
import sys
import tempfile
import unittest
from unittest import mock

os.environ["BOT_STATE_DIR"] = tempfile.mkdtemp()
os.environ["ALPACA_API_KEY"] = os.environ["ALPACA_SECRET_KEY"] = "fake"
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import trend_join as T  # noqa: E402


class NoOrders(unittest.TestCase):
    def setUp(self):
        self.net = mock.patch.object(T.requests, "request").start()
        self.net.side_effect = AssertionError("network was reached")
        self.ap = T.Alpaca()
        self.addCleanup(mock.patch.stopall)

    def test_every_write_is_blocked_before_the_network(self):
        for call in (lambda: self.ap.submit(symbol="AAPL", qty="1", side="buy"),
                     lambda: self.ap.replace("x", stop_price="1"), self.ap.cancel_all,
                     *(lambda m=m: self.ap._req(m, "/v2/orders") for m in ("POST", "post", "PUT", "PATCH", "DELETE"))):
            with self.assertRaises(T.OrdersDisabled):
                call()
        self.net.assert_not_called()

    def test_place_and_close_send_nothing(self):
        p = dict(setup="A", trigger=100.0, limit=100.1, stop=99.0, target=104.0, risk=1.0, rr=4.0, atr=2.0, vwap=99.5)
        trade, why = T.place(self.ap, dict(sym="AAPL"), p, 100000, 1000)
        self.assertIsNone(trade)
        self.assertIn("BLOCKED", why)
        with mock.patch.object(self.ap, "orders", return_value=[]), mock.patch.object(self.ap, "quote", return_value=(10, 10.1)), \
                mock.patch.object(self.ap, "positions", return_value={"AAPL": dict(qty="1", current_price="10")}), \
                mock.patch.object(T.time, "sleep"):
            with self.assertRaises(T.OrdersDisabled):
                T.close_symbol(self.ap, "AAPL")
            self.assertIn("by hand", T.job_flatten(self.ap, []))
        self.net.assert_not_called()

    def test_setup_becomes_a_note_not_an_order(self):
        p = dict(setup="A", trigger=100.0, limit=100.1, stop=99.0, target=104.0, risk=1.0, rr=4.0, atr=2.0, vwap=99.5)
        w = dict(sym="AAPL", rs63=.1, gap=3.0, pre_high=99.0, news="test")
        slot = T.hm(T.RULES["setups"]["A_opening_range_breakout"]["cycle_et"])
        now = T.now_et()
        gate = (True, [], dict(spy=1.0, sma=1.0, vwap=1.0, vix=15.0, vix_chg=0.0))
        trades = []
        with mock.patch.object(T, "load", side_effect=lambda n, d: dict(date=now.date().isoformat(), stocks=[w]) if n == "watchlist.json" else d), \
                mock.patch.object(T, "market_gate", return_value=gate), mock.patch.object(T, "risk_brake", return_value=(None, 1e5, 1e3)), \
                mock.patch.object(T, "yf_intraday", return_value={"AAPL": 1}), mock.patch.object(T, "yf_daily", return_value={"AAPL": 1}), \
                mock.patch.object(T, "rvol_ok", return_value=(True, 3.0)), mock.patch.object(T, "plan_setup", return_value=(p, None)):
            msgs = T.job_cycle(self.ap, now.date(), slot, now, trades, {})
        self.assertEqual(trades, [])
        self.assertIn("NO ORDER WAS SENT", msgs[-1])
        self.net.assert_not_called()

    def test_workflow_has_no_schedule_or_loop(self):
        y = (pathlib.Path(__file__).parents[2] / ".github/workflows/trend-join.yml").read_text()
        self.assertIsNone(re.search(r"^\s*(schedule|push|- cron):?", y, re.M))
        self.assertNotIn("--loop", y)


if __name__ == "__main__":
    unittest.main(verbosity=2)

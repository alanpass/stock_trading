# -*- coding: utf-8 -*-
"""離線驗證：波段換股天數依交易日曆計算，漏跑 signal 不會讓換股延後。

執行：python test_swing_calendar.py（不連網、不動 output/swing）
"""
from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path
from unittest import mock

import pandas as pd

import market_calendar as mc
import swing_engine as se


class FakeDate(date):
    """把今天固定成 2026-12-28。"""

    @classmethod
    def today(cls):
        """固定的今天。"""
        return cls(2026, 12, 28)


def _signal(last_rebalance: str, stored: int) -> tuple[dict, str]:
    """用假行情跑一次 signal，回傳新狀態與 nav.csv 內容。"""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        pos = {"1111": {"shares": 10, "cost_total": 500.0, "name": "舊股", "entry_date": "2026-10-28", "avg": 50.0, "last": 40.0}}
        se.save_state({"capital": 1000, "cash": 600.0, "positions": pos, "pending": [], "days_since_rebalance": stored,
                       "last_rebalance": last_rebalance, "last_signal_date": "2026-12-24", "nav": 1000}, out)
        pick = {"symbol": "2222", "name": "新股", "industry": "24", "close": 20.0, "rev_yoy3": 50.0, "r20": 1.0, "atr_pct": 2.0}
        with mock.patch.object(se, "date", FakeDate), mock.patch.object(se, "FugleClient"), \
                mock.patch.object(se, "_update_positions", return_value=pd.Timestamp("2026-12-28")), \
                mock.patch.object(se, "pick_targets", return_value=([pick], pd.Timestamp("2026-12-28"), {})):
            assert se.signal(out=out) == 0
        return json.loads((out / "state.json").read_text(encoding="utf-8")), (out / "nav.csv").read_text(encoding="utf-8-sig")


def main() -> None:
    """執行所有檢查。"""
    closed = {"2026-12-25": "行憲紀念日", "2027-01-01": "開國紀念日", "2027-02-01": "農曆春節前最後交易日", "2027-02-02": "市場無交易"}
    with mock.patch.object(mc, "get_twse_closed_dates", side_effect=lambda base, year=None, force=False: mc._with_known(closed, year)):
        assert se.trading_days_since(None, date(2026, 12, 24)) is None
        assert se.trading_days_since("2026-12-24", date(2026, 12, 24)) == 0
        assert se.trading_days_since("2026-10-27", date(2026, 12, 24)) == 42
        assert se.trading_days_since("2026-10-27", date(2026, 12, 25)) == 42, "休市日不計"
        assert mc.is_twse_trading_day("2027-02-01") and not mc.is_twse_trading_day("2027-02-02")

        st, nav = _signal("2026-10-27", stored=33)      # 存檔計數落後，仍要換股
        assert st["last_rebalance"] == "2026-12-28" and st["days_since_rebalance"] == 0
        assert [(o["side"], o["symbol"]) for o in st["pending"]] == [("sell", "1111"), ("buy", "2222")]
        assert nav.splitlines()[-1].endswith("即時")

        st, _ = _signal("2026-12-10", stored=99)        # 存檔計數超前，未到期不換股
        assert st["days_since_rebalance"] == 11 and not st["pending"]
    print("OK：換股天數依交易日曆計算")


if __name__ == "__main__":
    main()

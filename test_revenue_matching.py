# -*- coding: utf-8 -*-
"""離線驗證：月營收／財報只用公司代號欄精確配對，配錯或年增率不合理會被標記。

執行：python test_revenue_matching.py
"""
from __future__ import annotations

import pandas as pd

from quality_checks import check_revenue_snapshots
from research_agent import ResearchAgent

CUR, PREV, LAST, YOY = "營業收入-當月營收", "營業收入-上月營收", "營業收入-去年當月營收", "營業收入-去年同月增減(%)"
TWSE = pd.DataFrame([{"公司代號": "3443", "公司名稱": "創意", CUR: "8601174", PREV: "8433103", LAST: "3936093", YOY: "118.52059897974972"}])
TPEX = pd.DataFrame([{"公司代號": "5302", "公司名稱": "太欣", CUR: "4010", PREV: "3443", LAST: "1662", YOY: "141.27557160048136"}])
# TPEx 財報用英文代號欄；6877 的業外收支剛好是 6182
TPEX_INCOME = pd.DataFrame([{"SecuritiesCompanyCode": "6182", "營業外收入及支出": "24752.00"},
                            {"SecuritiesCompanyCode": "6877", "營業外收入及支出": "6182.00"}])


def _snapshot(symbol: str, row: dict, **extra) -> dict:
    """組出一筆財務快照的研究包。"""
    return {"financial_snapshots": [{"symbol": symbol, "raw_revenue": row, "latest_month_revenue": float(row[CUR]),
                                     "revenue_yoy": float(row[YOY]), **extra}]}


def main() -> None:
    """執行所有檢查。"""
    pick = ResearchAgent._pick_symbol_row
    assert pick(TWSE, "3443")["公司名稱"].tolist() == ["創意"]
    assert pick(TPEX, "3443").empty, "上月營收等於代號時不可配到太欣"
    assert pick(TPEX_INCOME, "6182")["SecuritiesCompanyCode"].tolist() == ["6182"]
    rows = ResearchAgent._select_symbol_revenue(ResearchAgent.__new__(ResearchAgent), "3443", TWSE, TPEX)["rows"]
    assert [r["公司名稱"] for r in rows] == ["創意"]

    good, wrong = TWSE.iloc[0].to_dict(), TPEX.iloc[0].to_dict()
    assert check_revenue_snapshots(_snapshot("3443", good))["ok"]
    errors = " ".join(check_revenue_snapshots(_snapshot("3443", wrong))["errors"])
    assert "配到別家公司" in errors and "等於股票代號" in errors
    assert "不符" in " ".join(check_revenue_snapshots(_snapshot("3443", good, revenue_yoy=141.28))["errors"])
    # 幅度極大但算得回來：只警告，不擋寄信
    big = check_revenue_snapshots(_snapshot("3661", {"公司代號": "3661", CUR: "600", PREV: "500", LAST: "100", YOY: "500"}))
    assert big["ok"] and big["warnings"]
    print("OK：月營收配對與檢查全部通過")


if __name__ == "__main__":
    main()

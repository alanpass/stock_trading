# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

台股研究與紙上交易平台：Streamlit 網站、每日 Claude 研究流程、紙上交易引擎。不下真實單，不給個人化投資建議。程式、註解、文件與 commit 訊息都用繁體中文。

## 常用指令

```bash
python -m streamlit run stock_dashboard.py      # 本機網站（或 RUN_DASHBOARD_LOCAL.cmd）；頁面用 ?section=finance|rotation|strategy|trend|future|subscribe
python pipeline_status.py                       # 所有每日流程的健康狀態（JSON）
python sync_to_github.py                        # 預覽要同步到 GitHub main 的檔案
python sync_to_github.py --push -m "說明"        # 推送 = 重新部署正式網站
python watchlist_store.py --pull                # 從 Supabase 拉回自選股，覆蓋 user_watchlist.json
python swing_engine.py status|signal|execute    # 波段紙上交易；signal 可加 --dry-run
```

測試是獨立腳本，不是 pytest，一次跑一支：`python test_finance_pipeline.py`。離線可跑的有 `test_finance_pipeline`、`test_cnyes_news_crawler`、`test_cnyes_nightly_save`、`test_cnyes_v7_acceptance`、`test_earnings_summary_agent`。`test_email_agent` 需要 `.env`；`test_mcp_server.py <YYYY-MM-DD>` 需要該日的 `output/claude_jobs/afterclose_<date>/package.json`。沒有 linter；改完至少 `python -m py_compile <檔案>`。

## 架構

**Python 負責抓資料、計算、寄信、發布；Claude 負責閱讀、查證、撰寫。網站不呼叫任何 LLM。** 完整說明見 `CLAUDE_AGENT_ARCHITECTURE.md`。

每日研究流程都是同一個模式：

1. Windows 工作排程器執行 `scheduled_job_runner.py morning|afterclose|finance|earnings`，建立研究包 `output/claude_jobs/<流程>_<日期>/package.json` 與 `brief.md`。
2. Claude 排程任務（`~/.claude/scheduled-tasks/tw-*/SKILL.md`，不在 repo 內）觸發 `.claude/skills/<流程>/SKILL.md`，用 MCP server `tw-stock-research`（`mcp_server/tw_stock_server.py`）查證並寫結果 JSON。
3. `quality_checks.py` 檢查（MCP `validate_*`），再由 `run_*.py --finalize`、`finance_digest.py apply`、`earnings_memo.py apply`、`stock_notes.py upsert` 寄信或發布。這些入口會再檢查一次，有 errors 就拒絕（exit 6）。`--dry-run` 只產生預覽。
4. 公開資料經 GitHub API 發布到 `finance-data` 分支（`publish_research_data.py`、`github_publish.py`），網站讀那裡的 JSON。

網站：`stock_dashboard.py`（約 8,700 行的單一主程式）加上 `*_ui.py`、`section_ui.py`、`mobile_app.py`（768px 以下的手機版）等模組。Streamlit Cloud 入口是 `streamlit_app.py`，它先把 Secrets 放進環境變數再 import 主程式。帳號用 `auth_service.py`（`AUTH_USERS_JSON` 加 Supabase）。網站要保留的狀態（自選股、帳號申請）存在 Supabase，經 `watchlist_store.py`、`account_provisioning.py` 讀寫。

紙上交易：`swing_engine.py`（現行策略寫在 `STRATEGY`，說明見 `output/strategy_final.md`）、`universe_backtest.py`、`daytrade_engine.py`（暫停中）。任何策略要下紙上單前先過 `.claude/skills/strategy-gate`。

`output/`、`data/`、`models/`、`.env`、`.streamlit/secrets.toml` 不在 Git 裡。

## 金融外掛（claude-for-financial-services）

`.claude/settings.json` 在這個專案只啟用 `equity-research` 和 `financial-analysis`，其他 17 個外掛（投資銀行、私募、基金行政、KYC、LSEG、S&P 等）停用，避免和專案 Skill 搶觸發詞。外掛是方法框架，不是資料來源：

| 用途 | 外掛 Skill | 專案內的資料 |
| --- | --- | --- |
| 個股論點、追蹤論點是否成立 | `equity-research:thesis-tracker` | `research_previous_notes`、`stock_notes.py` 的既有筆記 |
| 催化劑日曆（法說會、營收公告、除權息） | `equity-research:catalyst-calendar` | `research_earnings_events`、`market_calendar.py` |
| 族群或題材概況 | `equity-research:sector-overview` | `industry_rotation.py`、`research_theme_evidence` |
| 選股想法 | `equity-research:idea-generation` | 全市場回測用 `universe_backtest.py`，上線前過 `strategy-gate` |
| 同業比較、估值、Excel 模型 | `financial-analysis:comps-analysis`、`dcf-model`、`xlsx-author` | `research_company_financial`、`get_price_history` |

- 台股資料一律用 `tw-stock-research` MCP 與專案腳本。外掛附帶的 FactSet、Daloopa、Morningstar、S&P、LSEG、PitchBook 等 MCP 需要付費帳號，本專案沒有授權；`box` 和 `mtnewswire` 目前連不上。
- 外掛的研究報告格式包含買賣評等與目標價。本專案的網站、Email 與筆記不給投資建議，所以借用它的分析結構時要拿掉評等、目標價與「買進／賣出」用語，並照常通過 `quality_checks.py`。
- 排程任務直接讀 `.claude/skills/<流程>/SKILL.md`，不受外掛影響；不要把外掛 Skill 接進會寄信的排程流程，除非先改好對應的 `validate_*` 檢查。

## 容易出錯的地方

- **部署：** `sync_to_github.py` 經由 `..\stock_trading_git` 這個 clone 推送；本機 repo 是 `master`，沒有 remote。它只複製 Git 追蹤的檔案，新檔沒 `git add` 會被靜默漏掉。推送前若本機測試動過自選股，先跑 `watchlist_store.py --pull`。
- **網站新模組：** 網站會 import 的 helper 模組要加進 `stock_dashboard.py` 裡 `_refresh_helper_modules` 的 `names`，否則 Streamlit Cloud 會沿用舊模組而報錯。推送後到正式站 `https://tpe-stock-dashboard.streamlit.app/~/+/?section=...` 檢查有沒有 `stException`。
- **快取：** `st.cache_data` 不計入底線開頭的參數，時段參數不要加 `_`。API 錯誤要往外拋，不要在快取函式內捕捉，否則空值會被快取。
- **Fugle 額度：** 每分鐘 55 次，由所有使用者共用；改刷新頻率前先核算呼叫數。
- **CSS：** 不要用 `:has()`（Plotly 畫圖會卡數秒），不要直接對 `<svg>` 做動畫。
- **手機版側欄：** Streamlit 把側欄狀態記在 localStorage（`stSidebarCollapsed-<url>`），兩種狀態都要測。
- **Cloud 硬碟：** 網站寫到磁碟的檔案每次部署都會消失，狀態一律存 Supabase。

## 規則

- 會寄信的步驟（`--finalize`）失敗時不要自動重跑，避免重寄。
- 交易引擎的規則變更、重開暫停中的排程，要先取得使用者同意；不碰 XQ 或任何券商的下單、啟動策略。
- 驗證過才推送到 `main`，因為推送就是上正式站。

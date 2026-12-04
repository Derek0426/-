# Quantitative Portfolio Intelligence Engine

## 串接團隊的 Streamlit

從團隊 repo 根目錄執行下列指令。已提交的 `data/model_output.json` 可供前端離線讀取。只有重新計算時才需要安裝量化套件。

```bash
python -m pip install -r requirements.txt -r quant_engine/requirements-test.txt
python -m quant_engine.team_export
python -m core.contract data/model_output.json
python -m pytest quant_engine/tests -q
streamlit run app.py
```

匯出器使用隊伍定義的五種風險資產與現金。五條合成日線分開模擬，Ridge 預測 21 個交易日的報酬，再乘以 252/21 供前端以年化小數比較。風險估計使用 Ledoit-Wolf 共變異數。現金按無風險利率、零波動處理。最大夏普組合排除現金，23 組效用配置和 40 個效率前緣目標點則允許現金，單檔上限均為 35%。

樣本外比較使用 2021 年最後兩個收盤分別決策與成交，扣除進場成本 5 bps 後持有至 2024 年底。淨值以月底取樣，配合 Streamlit 的 12 期年化公式。60/40 與等權組合作為獨立基準。所有市場數字均來自 Synthetic Demo Data。

更新結果後在側欄按「重新載入資料」。匯出前會檢查帳戶與壓力情境的資產代號。匯出過程只寫入模型 JSON。獨立 FastAPI 的五資產 Demo 仍可按下列方式啟動。

這是一個可獨立啟動、也能掛載到隊友 FastAPI 後端的量化引擎。隨附 5 條模擬資產日線、880 個週一至週五觀測值，使用固定種子 731904。所有 Demo、報酬、預測誤差和風險數字均來自 **Synthetic Demo Data**。服務只讀取本機行情，不需要 AWS、LLM 或行情金鑰。

## Windows 快速啟動

在專案根目錄執行 `Run-Quant-Demo.cmd`。預設先重算保守、平衡、積極三組報告，再啟動綁定 `127.0.0.1:8765` 的服務。停止服務可按 Ctrl+C。若該連接埠已被占用，可執行 `.quant-venv\Scripts\python -m quant_engine serve --port 8766`。

| 指令 | 結果 |
|---|---|
| `.\Run-Quant-Demo.cmd demo` | 重建 `results/quant/report.html`、績效 CSV、三份完整 JSON、OpenAPI |
| `.\Run-Quant-Demo.cmd serve` | 直接啟動本機 API |
| `.\.quant-venv\Scripts\python -m pytest quant_engine/tests -q` | 數學、資料時序、求解及 HTTP 端到端驗證 |
| `.\.quant-venv\Scripts\python -m quant_engine.data` | 依固定種子重建內附 CSV |

已驗證的環境為 Windows x64、Python 3.12。啟動器會建立獨立的 `.quant-venv`。Windows 離線套件包附有 `tools/quant-wheelhouse` 和完整版本鎖，乾淨 venv 可直接從本機套件安裝。若只複製了原始碼，首次安裝需要可連 PyPI，使用 `python -m pip install -r quant_engine/requirements-test.txt`。運行和查看 HTML 報告均可離線。

## 隊友與 Agent 串接

整合既有 FastAPI 時，匯入 `from quant_engine.api import router` 後呼叫 `app.include_router(router)`。Router 已包含 `/api`，也自行處理領域錯誤。獨立服務的契約在 `GET /openapi.json`，離線副本在 `results/quant/openapi.json`。JSON 所有報酬、權重、風險及換手都以小數表示。例：0.10 表示 10%。日期採 UTC 日期，期限以資料交易日數計。

| 路由 | 用途與主要欄位 |
|---|---|
| GET /api/quant/assets | 可用資產、資料來源、SHA-256、日期區間、缺值處理及異常日 |
| GET /api/quant/signals | 各資產因子原值、橫截面分數、指定持有期報酬估計及歷史預測誤差。支援重複使用 `assets` 與 `enabled_groups` 查詢參數 |
| POST /api/portfolio/optimize | 傳入限制和當前權重；取得權重、信號、模型與求解狀態、風險、歸因和等權基準差異。加 `include_frontier: true` 回傳效率前緣 |
| POST /api/portfolio/risk | 傳入 `weights` 及選用的 `assets`、`as_of`、`current_weights`，取得配置風險、壓力情境、換手 |
| POST /api/portfolio/backtest | 四法在相同規格下回測，回傳 IS/OOS、逐日淨值與回撤、調倉日期與權重、成本敏感度 |
| GET /api/portfolio/demo | 傳入 `profile=conservative|balanced|aggressive`，一次取得配置、前緣、風險和四法回測 |

可直接在 PowerShell 貼上這一段，串起「列資產 → 配置 → 風險」。相同輸入、資料指紋和版本會重現相同結果，求解器浮點尾數可能因環境略異。

```powershell
$base = 'http://127.0.0.1:8765/api'
$market = Invoke-RestMethod "$base/quant/assets"
$request = @{
    assets = $market.assets
    profile = 'balanced'
    method = 'mean_variance'
    forecast_model = 'ridge'
    horizon_sessions = 21
    current_weights = @{ CASH = 1 }
    max_weight = 0.40
    min_cash = 0.10
    fee_bps = 5
    include_frontier = $true
}
$allocation = Invoke-RestMethod "$base/portfolio/optimize" -Method Post -ContentType 'application/json' -Body ($request | ConvertTo-Json -Depth 5)
$riskInput = @{ assets = $market.assets; weights = $allocation.weights; as_of = $allocation.as_of }
$risk = Invoke-RestMethod "$base/portfolio/risk" -Method Post -ContentType 'application/json' -Body ($riskInput | ConvertTo-Json -Depth 5)
$allocation.weights
$risk.risk.scenarios
```

對接 Agent 時，先檢查 HTTP 狀態、`data_label`、`as_of`、`solver.status`，再讀 `weights`、`assumptions` 和 `attribution`。權重理由可引用 `assets.<symbol>.expected_return`、`attribution.at_asset_cap`、`benchmark.active_weights`；風險引用 `risk.risk_contribution`、`risk.scenarios`；不確定性引用 `assets.<symbol>.oof_rmse` 與 `model_validation`。呈現未來報酬時應標為模型估計。報告中的歷史績效從 `backtest.strategies.<method>.out_of_sample.metrics` 取得。若回傳 HTTP 422，轉述 `detail` 並請呼叫端修正輸入。未定義比率或缺乏已成熟驗證窗時回傳 JSON null。

| 設定 | 最低現金 | 單一資產上限 | 年化波動上限 | 報酬偏好 λ |
|---|---:|---:|---:|---:|
| conservative | 25% | 35% | 8% | 0.12 |
| balanced | 10% | 40% | 12% | 0.35 |
| aggressive | 2% | 55% | 18% | 0.80 |

配置方法為 `equal_weight`、`min_variance`、`risk_parity`、`mean_variance`。可覆寫 `risk_preference`、`turnover_penalty`、`turnover_limit`、`target_vol`、`risk_budgets` 等參數。資產清單只列風險資產，配置則含 `CASH`。權重未指定的項目視為 0，提供的整張權重表必須合計 1。未提供當前權重時從全現金開始。風險預算須包含所有選用風險資產且嚴格為正，系統會正規化。

## 模型與限制

- **資料**。CSV 首欄為 `date`，其他欄位是唯一的 `SYN_*` 識別碼。先轉 UTC 日、排序、驗證價格為有限正數。單檔最多沿用前兩個觀測列的舊價格，裁去各資產尚未同時有價的開頭，之後有更長缺值即拒絕。缺少整列日期不會憑空補出交易日。日報酬絕對值超過 25% 會列入品質資訊，保留原值。要測另一份**已確認為合成**的 CSV，可在啟動服務前設定 `QUANT_SYNTHETIC_CSV`。識別碼前綴無法驗證資料出處，請勿匯入實際客戶或受限制資料。更換檔案後重啟服務以刷新快取。
- **因子**。動能為 20/60/120 日價格比減一，波動為 20/60 日樣本標準差乘 √252。反轉取 5 日報酬相對其 60 日歷史平均的負 z 分數。趨勢取價位對 60 日均線的偏離。風險調整動能等於 60 日動能除以 60 日期間波動。同一日期跨資產排名映射至 [−1,1]，同分取平均排名，波動較低得分較高。組內、組間分別等權。單資產的比較分數為 0。
- **報酬估計**。`forecast_model=ridge` 使用選用因子、60 日偏度及下行二階動差，跨資產合併後以 StandardScaler 與固定 α=25 的 Ridge 訓練。同一天所有資產都屬於同一時間切分。信號日 t 的標籤是 P[t+1+h]/P[t+1]−1。僅採用標籤結束日嚴格早於評估日的資料，且至少需 60 個成熟訓練日期。每次只用當下訓練資料正規化。至多 8 組已實現且持有期報酬不重疊的歷史預測用於 MAE、RMSE 與逐資產 RMSE。RMSE 是歷史誤差尺度。`forecast_model=factor_score` 可獨立執行，將分數乘以 0.25 和同資產持有期波動，為未校準的示範性預測。兩種模型皆支援關閉任一因子群。
- **協方差與配置**。最近最多 126 日、至少 60 日的簡單報酬估計 Ledoit–Wolf 收縮協方差，對稱化並設定特徵值下限，同時輸出條件數。持有期使用 hΣ，年化風險使用 252Σ。四法先在硬限制下取最大可行風險資產總曝險，再分配該部位，因此單一資產上限、換手或波動上限可迫使現金高於下限。沒有可行解或求解未收斂會回傳 422。這項政策讓不同配置方法可比較，也避免最小變異數的全現金平凡解。
- **目標函數**。均值變異數最小化 ½wᵀ(hΣ)w − λμᵀw + τ‖w−w前‖₁。L1 以輔助變數處理，包含現金。`fee_bps` 估算實際換手費用，`turnover_penalty` 控制配置偏好，兩者可獨立設定。最小變異數最小化 wᵀΣw。風險平價先解 ½xᵀΣx − Σᵢ bᵢlog(xᵢ)，再將正規化權重投影至可行集合。有約束時實現風險占比可偏離目標，回傳差額供解釋。等權也採用離均分最近的可行解。效率前緣從最小變異到最高可行預期報酬取 9 個報酬門檻，各自最小化變異並合併重合點。
- **風險**。波動、Sharpe、Sortino 以 252 日年化，無風險及現金報酬設為 0。CAGR 依實際期數換算。回撤含期初淨值 1。歷史 VaR 是單日損失 95% 分位數，CVaR 是分位數以上樣本的平均。HHI 包含現金，Euler 風險占比為 wᵢ(Σw)ᵢ/(wᵀΣw)。單次配置的歷史風險指標採近 126 日每日維持當前權重的假設，歷史策略績效另依逐日漂移與實際調倉計算。
- **壓力測試**。一般情境使用收縮協方差。高波動情境將標準差乘 1.75。相關性情境將標準差乘 1.25，相關矩陣改為 0.35R + 0.65·11ᵀ。損失採單日零均值常態分布的 95% expected shortfall，並以 Euler 法分解各資產貢獻。這些是模型情境損失，不代表最壞損失或已實現損失。
- **回測**。先保留訊號及訓練暖機期，再切開發期與時間較晚的 OOS。兩區均做 expanding-window，預設 21 日調倉。收盤 t 決策、t+1 收盤成交，舊部位賺到 t+1，新部位自 t+2 第一個日報酬起生效。單向換手為含現金的 ½Σ|Δw|，手續費按成交日漂移後的舊權重計算並從 NAV 扣除。如果成交時漂移使換手超限，該筆標為跳過。OOS 延續持倉，分段圖表重設淨值基準為 1。總換手為該區合計，成本敏感度保持相同成交路徑，重算零成本、指定費率、10 及 25 bps 的 CAGR。未建模買賣價差、衝擊、流動性或利息。

## 驗證與備份

測試包括雙資產解析解、風險預算、效率前緣、現金與換手限制、手算成交費、替換未來價格後歷史預測與回測不變，以及六個 HTTP 端點。HTTP 測試優先用本機 TCP，若系統拒絕 loopback，改將 HTTP/1.1 位元組送入同一套 Uvicorn 協定和 FastAPI 路由。這種模式可驗證序列化和 HTTP 錯誤，但無法驗證主機防火牆或連接埠。離線報告及 JSON 保存每個調倉、每個交易日及分段績效，供隊友獨立複核。

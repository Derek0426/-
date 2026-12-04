# CLAUDE.md — 給 Claude Code 的交接說明

## 你在幫誰、做什麼

- 使用者是 Derek（台大生工系大三），負責本專案的**前端與視覺化**。他有交易與量化背景，但**不會自己寫程式或 debug**，完全依賴你。
- **一律用繁體中文回覆**。指令要你自己執行，不要叫他手動打；改完要自己跑過確認，再告訴他結果。
- 場合：2026/12/4「臺大 × 華南 金融科技黑客松」，賽道三 Open Finance × AI。開發 13:30–17:00，17:00 前提交，17:30 起 Live Demo。**時間比完美重要。**

## 產品一句話

「全財富配置助理」：用開放金融整合使用者在各機構的資產與負債，用真實財務資料**補強**問卷式風險評估，以**整體財富**做投資組合最佳化，並用 AI 白話解釋與壓力測試。

定位：**華南「好基智」機器人理財的延伸模組**，不是競品。好基智只看得到好基智裡的基金；我們讓配置建議看得見客戶在其他機構的部位（例：別家券商重押台股科技 → 降低同類曝險）。
- 簡報和畫面用語**不批評好基智**，說「延伸」「補上」，不說「比較好」。
- 說「**補強**問卷」，不說「取代問卷」（合規上投顧仍需了解客戶程序）。
- 定位為「提供金融機構使用的服務原型」，實際上線需由具投顧資格機構依自動化投顧規範辦理。

## 團隊分工與檔案所有權（避免 git 衝突）

| 角色 | 只改這些檔案 |
|---|---|
| Derek（前端） | `app.py`、`.streamlit/` |
| 量化模型同學 | `data/model_output.json`（可另放自己的模型程式，例如 `model/`） |
| 企劃同學 | `data/user_profile.json`、`data/scenarios.json` |
| AWS／AI 同學 | `core/explain.py`、`.env`（不 commit） |

**不要修改別人負責的檔案**，除非 Derek 明確要求。要改共用檔（`core/`、`CONTRACT.md`）先問。

## 架構

```
app.py                  Streamlit 一頁式畫面（Plotly 圖表）
core/contract.py        檢查 model_output.json 格式：python -m core.contract data/model_output.json
core/finance_profile.py 財務資料 → 風險分數(0–100)、λ、可投資金額、緊急預備金
core/explain.py         白話解釋：規則版（永遠可用）＋ Bedrock（python -m core.explain 測試）
core/portfolio_math.py  投組數學（假資料、計算「目前配置」的報酬/波動）
mock_data.py            產生假資料，也是格式範例
CONTRACT.md             三方 JSON 格式規格（改格式前先讀）
data/*.json             前端唯一的資料來源
```

執行：`pip install -r requirements.txt` → `streamlit run app.py`

畫面順序：①整體財務狀況 → ②風險評估＋**風險滑桿** → ③效率前緣 → ④建議調整＋AI 解釋 → ⑤壓力測試 → 附錄：樣本外檢驗。

## 已經決定、不要改的設計

- **先保留 6 個月緊急預備金**（`EMERGENCY_MONTHS`）再做最佳化，否則失業情境會出問題。
- **風險滑桿不在前端重跑最佳化**：模型輸出 λ=1.0～12.0（每 0.5 一筆）的 `utility_portfolios`，前端挑最接近的。分數→λ：`λ = 10 − 8 × score/100`。
- **AI 解釋只在按按鈕時呼叫**，失敗自動退回規則版文字，Demo 不能開天窗。逾時 25 秒。
- 每檔權重上限 35%；不放空；最大夏普組合不放現金。
- 所有報酬／波動／夏普旁邊都要標「依歷史資料估計」。最大夏普是樣本內數字，不能當未來預期。
- 字要大、中文字型清單在 `FONT`；圖表用 `theme=None`、`width="stretch"`（Streamlit 新版 API）。
- 顏色固定：目前配置＝灰 `#9c9c9c`、建議＝藍 `#257de0`、最大夏普＝橘 `#f47230`。

## AWS（主辦方提供的臨時帳號）

- AWS Workshop Studio 活動帳號，區域 us-west-2，約 12/4 21:00 關閉。**程式碼只放 GitHub，不要只存在 AWS。**
- 只用 **Amazon Bedrock**。不要開 EC2、SageMaker endpoint 或其他服務。
- App 內 AI 解釋用 **Claude Sonnet**（要快）；寫程式時 Claude Code 可走 Bedrock 用 Fable。
- `.env` 需要：`BEDROCK_MODEL_ID`、`AWS_REGION=us-west-2`、`AWS_ACCESS_KEY_ID`、`AWS_SECRET_ACCESS_KEY`、`AWS_SESSION_TOKEN`（Workshop Studio →「Get AWS CLI credentials」，臨時金鑰，過期要重拿）。
- 模型 ID 若找不到，`core/explain.py` 會自動再試加 `us.` 前綴的版本。

## Git 規則（Derek 不熟 git，你負責執行）

1. 開工前先 `git pull`。
2. 只 `git add` 自己負責的檔案，不要 `git add .` 一次全加。
3. commit 訊息用中文寫清楚改了什麼。
4. `git push` 後，**用 `git status` 確認 "up to date with origin"**，並給 Derek repo 網址讓他在網頁上確認。**沒確認過就不要說「已推上去」。**
5. **絕對不要 commit `.env`** 或任何金鑰。push 前先看 `git status` 確認清單。
6. 遇到衝突（conflict）先停下來，向 Derek 說明是哪個檔案、跟誰的修改衝突，不要自己決定刪誰的。

## 當天時程與規則

- 13:30–14:00：模型同學 push 真實 `model_output.json`（`meta.is_mock` 設 `false`），先跑 `python -m core.contract` 檢查，再接上畫面。
- 14:00–15:45：補功能。
- **15:45 之後只修 bug、不加功能。**
- 16:30：錄備用 Demo 影片。17:00 前提交。

改 `app.py` 之後一定要實際跑 `streamlit run app.py`，確認沒有紅色錯誤框，再回報。

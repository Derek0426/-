# 全財富配置助理（臺大 × 華南 金融科技黑客松｜賽道三 Open Finance × AI）

整合使用者在各機構的資產與負債，用真實財務資料估計風險承受度，以「整體財富」做投資組合最佳化，並用 AI 白話解釋與壓力測試。

## 快速開始

```bash
pip install -r requirements.txt
cp .env.example .env         # 填入 Bedrock 模型 ID 與 AWS 金鑰（沒填也能跑，AI 解釋會用規則版）
python mock_data.py          # 產生假資料（已附在 data/，可略過）
streamlit run app.py         # 瀏覽器開 http://localhost:8501
```

## 分工與檔案

| 誰 | 負責的檔案 | 說明 |
|---|---|---|
| 量化模型 | `data/model_output.json` | 格式見 `CONTRACT.md` 第 1 節；寫完跑 `python -m core.contract data/model_output.json` 檢查 |
| 前端視覺化 | `app.py` | Streamlit + Plotly，一頁往下捲 |
| AWS／後端／AI | `.env`、`core/explain.py` | 前端已可直接呼叫 Bedrock：在 `.env` 填 `BEDROCK_MODEL_ID` 與 AWS 金鑰，跑 `python -m core.explain` 測試 |
| 企劃 | `data/user_profile.json`、`data/scenarios.json` | 虛構使用者與壓力情境，格式見 `CONTRACT.md` 第 2、3 節 |

```
app.py                  前端主程式
mock_data.py            產生假資料（也是格式範例）
CONTRACT.md             三方資料格式規格
core/contract.py        模型輸出格式檢查
core/finance_profile.py 財務資料 → 風險分數、可投資金額、緊急預備金
core/explain.py         白話解釋（規則版＋呼叫後端 AI）
core/portfolio_math.py  投組數學（假資料與「目前配置」統計用）
data/                   三個 JSON
```

## 注意

- API key 只放 `.env`（已在 `.gitignore`），不要寫進程式碼、不要 commit。
- 畫面上所有報酬、波動、夏普都是「依歷史資料估計」，不代表未來績效。
- 本作品定位為**提供金融機構使用的服務原型**；實際上線需由具投顧資格的機構，依自動化投資顧問相關規範辦理。

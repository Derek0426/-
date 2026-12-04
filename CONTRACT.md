# 資料格式規格（前端 ↔ 模型 ↔ 後端）

前端只讀 `data/` 裡的三個 JSON。**誰的程式怎麼寫都可以，只要輸出符合這份格式，畫面就會自動接上。**
範例檔就是現在 repo 裡的 `data/*.json`（`python mock_data.py` 產生的假資料），照著改最快。

寫完先自我檢查：

```bash
python -m core.contract data/model_output.json
```

看到「✅ 格式正確」就可以丟進 `data/`，前端按側邊欄「重新載入資料」即可。

---

## 共同規則

- **數字一律用小數**：8% 寫 `0.08`，不要寫 `8`。
- **報酬、波動都是年化**。月資料換算：報酬 ×12、波動 ×√12。
- **資產一律用 `id` 對應**（例如 `"TW_TECH"`），`name` 只給畫面顯示用。
- **權重**：不放空（≥ 0），加總 = 1，每檔 ≤ `meta.max_weight`。

---

## 1. `data/model_output.json`（模型同學負責）

```jsonc
{
  "meta": {
    "is_mock": false,               // 真實結果請設 false（true 時畫面會顯示「假資料」警示）
    "data_start": "2015-01",        // 歷史資料起訖 → 畫面上「依 X–Y 歷史資料估計」
    "data_end": "2024-12",
    "frequency": "monthly",
    "risk_free_rate": 0.015,        // 算夏普用
    "max_weight": 0.35,             // 每檔權重上限
    "model": "Mean-Variance"
  },

  "assets": [                       // 順序很重要：correlation 的行列要照這個順序
    { "id": "TW_TECH", "name": "台股科技", "category": "股票", "exp_return": 0.11, "volatility": 0.26 },
    { "id": "GL_BOND", "name": "全球投資級債", "category": "債券", "exp_return": 0.035, "volatility": 0.06 }
  ],

  "correlation": [[1.0, -0.05], [-0.05, 1.0]],   // N×N，對稱、對角線 = 1

  "frontier": [                     // 效率前緣上的點，建議 30–50 點
    { "ret": 0.040, "vol": 0.043 },
    { "ret": 0.095, "vol": 0.183 }
  ],

  "max_sharpe": {                   // 最大夏普組合
    "weights": { "TW_TECH": 0.0, "GL_BOND": 0.35 },
    "ret": 0.063, "vol": 0.082, "sharpe": 0.585
  },

  "utility_portfolios": [           // 最佳效用組合 max  w'μ − (λ/2)·w'Σw
    { "risk_aversion": 1.0, "weights": { ... }, "ret": 0.095, "vol": 0.183, "sharpe": 0.44 },
    { "risk_aversion": 1.5, "weights": { ... }, "ret": ..., "vol": ..., "sharpe": ... }
    // …λ 從 1.0 到 12.0，每 0.5 一筆（共 23 筆）→ 風險滑桿用
  ],

  "out_of_sample": {                // 選填；有就會顯示「樣本外檢驗」
    "train_period": "2015-01 ~ 2021-12",
    "test_period":  "2022-01 ~ 2024-12",
    "dates": ["2021-12", "2022-01", "..."],             // 第一筆是起點
    "series": {                                          // 淨值，起點 = 1.0，長度與 dates 相同
      "最大夏普組合（前段資料算權重）": [1.0, 1.01, ...],
      "60/40 股債": [1.0, 0.99, ...],
      "平均分配": [1.0, 0.98, ...]
    },
    "in_sample_sharpe": 1.78                             // 最大夏普在「訓練期」的夏普，用來對照
  }
}
```

### 為什麼 utility 要給一整排 λ？

前端的風險滑桿是「挑最接近的 λ」，不在前端重跑最佳化，這樣 Demo 時拉滑桿不會卡、也不會因為最佳化失敗當機。
前端的對應：使用者風險分數 0–100 → `λ = 10 − 8 × 分數 / 100`（0 分 λ=10、100 分 λ=2）。

### 注意事項（評審會問）

- 最大夏普組合建議**不放現金**（現金報酬 ≈ 無風險利率，放進去會扭曲結果）。
- `exp_return` 用歷史平均很不穩；時間夠的話可以考慮縮減估計（shrinkage）或 Black-Litterman 先驗，但格式不變。
- 「以整體財富做最佳化」：使用者在別家已持有的部位，前端會換算成「目前權重」並畫在效率前緣上；模型輸出的建議權重代表**整體可投資資產**的目標配置。

---

## 2. `data/user_profile.json`（企劃同學負責，虛構人物）

```jsonc
{
  "name": "王小明（虛構人物）",
  "age": 32,
  "occupation": "科技業工程師",
  "monthly_income": 85000,
  "monthly_expenses": 50000,
  "income_stability": "穩定",        // 穩定／普通／不穩定
  "dependents": 1,
  "accounts": [
    { "institution": "華南銀行", "product": "活期存款", "kind": "asset", "balance": 380000, "asset_id": "CASH" },
    { "institution": "A 證券", "product": "台股個股（半導體、IC 設計）", "kind": "asset", "balance": 1650000, "asset_id": "TW_TECH" },
    { "institution": "C 人壽", "product": "儲蓄險（保單價值）", "kind": "asset", "balance": 260000, "asset_id": null },
    { "institution": "D 銀行", "product": "信用貸款", "kind": "liability", "balance": 450000, "monthly_payment": 9800 }
  ]
}
```

- `asset_id` 必須是 `model_output.json` 裡的某個 `id`；`null` 代表不可投資（保單、勞退等），只算進淨資產。
- 負債的 `monthly_payment` 會算進「每月必要支出」→ 影響緊急預備金與失業情境。
- 其他機構建議用「A 證券、B 銀行」這種虛構名稱。

---

## 3. `data/scenarios.json`（企劃同學可改）

```jsonc
[
  { "id": "crash", "name": "股災（類 2008 金融海嘯）", "job_loss_months": 0,
    "asset_shocks": { "TW_TECH": -0.50, "TW_EQ": -0.45, "US_EQ": -0.40, "GL_BOND": 0.05, "GOLD": 0.10, "CASH": 0.0 } },
  { "id": "jobloss", "name": "失業 6 個月", "job_loss_months": 6, "asset_shocks": {} }
]
```

- `asset_shocks`：各資產瞬間漲跌幅；沒寫的資產視為 0。
- `job_loss_months`：這段期間收入歸零，生活費＋還款照付；先用緊急預備金，不夠就要在低點賣投資。

---

## 4. AI 解釋

**預設做法（推薦）：前端直接呼叫 Bedrock**，不用另外架後端。在 `.env` 填 `BEDROCK_MODEL_ID`、`AWS_REGION` 和三個 AWS 金鑰即可，prompt 寫在 `core/explain.py` 的 `SYSTEM_PROMPT`。測試：`python -m core.explain`。

**備用做法：** 如果後端同學另外架 API，在 `.env` 設 `BACKEND_URL=https://xxx`（且不填 `BEDROCK_MODEL_ID`），前端會呼叫：

```
POST {BACKEND_URL}/explain
Content-Type: application/json

{ "context": { ...見下... } }
```

`context` 內容（前端已整理好，直接塞進 prompt 即可）：

```jsonc
{
  "user": { "name": "王小明（虛構人物）", "age": 32, "occupation": "科技業工程師" },
  "risk_label": "穩健型", "risk_score": 71,
  "emergency_reserve": 358800, "investable": 2471200,
  "portfolio_label": "建議",
  "current_weights":     { "台股科技": 0.6677, "...": 0 },
  "recommended_weights": { "台股科技": 0.11, "...": 0 },
  "biggest_cuts": [["台股科技", -0.56]], "biggest_adds": [["全球投資級債", 0.29]],
  "current_stats": { "ret": 0.096, "vol": 0.206, "sharpe": 0.39 },
  "recommended_stats": { "ret": 0.069, "vol": 0.094, "sharpe": 0.57 },
  "corr_tw_tech_tw_eq": 0.92,
  "note": "所有預期報酬與波動皆依歷史資料估計，不代表未來績效。"
}
```

回傳：

```json
{ "text": "用 Markdown 寫的白話解釋，3–5 段，繁體中文" }
```

- 25 秒內沒回應、或回傳錯誤，前端會自動改用內建的規則版解釋（Demo 不會開天窗）。
- Prompt 建議：要求 LLM **只能用 context 裡的數字**、不得承諾報酬、要提到「依歷史資料估計」。

"""
產生「假資料」JSON，讓前端在模型還沒接上之前就能完整跑起來。

用法：
    python mock_data.py
會寫出：
    data/model_output.json   ← 明天由模型同學的真實結果覆蓋（格式見 CONTRACT.md）
    data/user_profile.json   ← 虛構使用者的跨機構資產負債（企劃同學可改）
    data/scenarios.json      ← 壓力測試情境（企劃同學可改）
"""
import json
from pathlib import Path

import numpy as np

from core.portfolio_math import cov_from, efficient_frontier, max_sharpe, max_utility, port_stats

OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

RF = 0.015
CAP = 0.35

ASSETS = [
    # id,        名稱,          類別,   年化期望報酬, 年化波動
    ("TW_TECH", "台股科技",     "股票", 0.110, 0.26),
    ("TW_EQ",   "台股大盤",     "股票", 0.085, 0.18),
    ("US_EQ",   "美股大盤",     "股票", 0.090, 0.16),
    ("GL_BOND", "全球投資級債", "債券", 0.035, 0.06),
    ("GOLD",    "黃金",         "商品", 0.055, 0.15),
    ("CASH",    "現金／定存",   "現金", 0.015, 0.003),
]
CORR = np.array([
    # TW_TECH TW_EQ US_EQ GL_BOND GOLD  CASH
    [1.00,   0.92,  0.62, -0.05,  0.05, 0.00],
    [0.92,   1.00,  0.65, -0.02,  0.05, 0.00],
    [0.62,   0.65,  1.00,  0.05,  0.05, 0.00],
    [-0.05, -0.02,  0.05,  1.00,  0.30, 0.10],
    [0.05,   0.05,  0.05,  0.30,  1.00, 0.00],
    [0.00,   0.00,  0.00,  0.10,  0.00, 1.00],
])


def wdict(ids, w):
    return {i: round(float(x), 4) for i, x in zip(ids, w)}


def build_model_output():
    ids = [a[0] for a in ASSETS]
    mu = np.array([a[3] for a in ASSETS])
    vol = np.array([a[4] for a in ASSETS])
    cov = cov_from(vol, CORR)

    # 最大夏普組合不放現金（現金報酬≈無風險利率，放進去只會扭曲結果）
    risky = [i for i, a in enumerate(ASSETS) if a[0] != "CASH"]
    w_ms = np.zeros(len(ids))
    w_ms[risky] = max_sharpe(mu[risky], cov[np.ix_(risky, risky)], RF, CAP)
    ms = {"weights": wdict(ids, w_ms), **{k: round(v, 4) for k, v in port_stats(w_ms, mu, cov, RF).items()}}

    util = []
    for lam in np.arange(1.0, 12.01, 0.5):
        w = max_utility(mu, cov, lam, CAP)
        util.append({"risk_aversion": float(lam), "weights": wdict(ids, w),
                     **{k: round(v, 4) for k, v in port_stats(w, mu, cov, RF).items()}})

    frontier = [{"ret": round(p["ret"], 4), "vol": round(p["vol"], 4)} for p in efficient_frontier(mu, cov, CAP, 40)]

    # ---- 樣本外對照（假資料：用模擬報酬示範流程）----
    rng = np.random.default_rng(7)
    months = 120
    monthly = rng.multivariate_normal(mu / 12, cov / 12, size=months)
    split = 84  # 前 7 年估計、後 3 年驗證
    train = monthly[:split]
    mu_tr = train.mean(0) * 12
    cov_tr = np.cov(train.T) * 12
    w_tr = max_sharpe(mu_tr, cov_tr, RF, CAP)
    test = monthly[split:]
    idx = {k: i for i, k in enumerate(ids)}
    w_6040 = np.zeros(len(ids)); w_6040[idx["TW_EQ"]] = 0.3; w_6040[idx["US_EQ"]] = 0.3; w_6040[idx["GL_BOND"]] = 0.4
    w_eq = np.full(len(ids), 1 / len(ids))
    dates = [f"{2022 + (m // 12)}-{(m % 12) + 1:02d}" for m in range(months - split)]

    def nav(w):
        return [1.0] + list(np.round(np.cumprod(1 + test @ w), 4))

    oos = {
        "train_period": "2015-01 ~ 2021-12",
        "test_period": "2022-01 ~ 2024-12",
        "dates": ["2021-12"] + dates,
        "series": {
            "最大夏普組合（前段資料算權重）": nav(w_tr),
            "60/40 股債": nav(w_6040),
            "平均分配": nav(w_eq),
        },
        "in_sample_sharpe": round(float((w_tr @ mu_tr - RF) / np.sqrt(w_tr @ cov_tr @ w_tr)), 3),
    }

    return {
        "meta": {
            "is_mock": True,
            "data_start": "2015-01",
            "data_end": "2024-12",
            "frequency": "monthly",
            "risk_free_rate": RF,
            "max_weight": CAP,
            "model": "Mean-Variance（假資料）",
        },
        "assets": [{"id": a[0], "name": a[1], "category": a[2], "exp_return": a[3], "volatility": a[4]} for a in ASSETS],
        "correlation": CORR.round(3).tolist(),
        "frontier": frontier,
        "max_sharpe": ms,
        "utility_portfolios": util,
        "out_of_sample": oos,
    }


USER = {
    "name": "王小明（虛構人物）",
    "age": 32,
    "occupation": "科技業工程師",
    "monthly_income": 85000,
    "monthly_expenses": 50000,
    "income_stability": "穩定",          # 穩定／普通／不穩定
    "dependents": 1,          # 每月孝親
    "accounts": [
        {"institution": "華南銀行", "product": "活期存款",          "kind": "asset",     "balance": 380000,  "asset_id": "CASH"},
        {"institution": "華南銀行", "product": "定期存款",          "kind": "asset",     "balance": 200000,  "asset_id": "CASH"},
        {"institution": "A 證券",   "product": "台股個股（半導體、IC 設計）", "kind": "asset", "balance": 1650000, "asset_id": "TW_TECH"},
        {"institution": "A 證券",   "product": "台股大盤 ETF",      "kind": "asset",     "balance": 280000,  "asset_id": "TW_EQ"},
        {"institution": "B 證券",   "product": "複委託美股 ETF",    "kind": "asset",     "balance": 320000,  "asset_id": "US_EQ"},
        {"institution": "C 人壽",   "product": "儲蓄險（保單價值）", "kind": "asset",    "balance": 260000,  "asset_id": None},
        {"institution": "D 銀行",   "product": "信用貸款",          "kind": "liability", "balance": 450000,  "monthly_payment": 9800},
        {"institution": "E 銀行",   "product": "信用卡未繳",        "kind": "liability", "balance": 38000},
    ],
}

SCENARIOS = [
    {"id": "crash", "name": "股災（類 2008 金融海嘯）", "job_loss_months": 0,
     "asset_shocks": {"TW_TECH": -0.50, "TW_EQ": -0.45, "US_EQ": -0.40, "GL_BOND": 0.05, "GOLD": 0.10, "CASH": 0.0}},
    {"id": "tech", "name": "科技股大修正", "job_loss_months": 0,
     "asset_shocks": {"TW_TECH": -0.35, "TW_EQ": -0.20, "US_EQ": -0.15, "GL_BOND": 0.02, "GOLD": 0.0, "CASH": 0.0}},
    {"id": "rates", "name": "急升息（股債雙殺）", "job_loss_months": 0,
     "asset_shocks": {"TW_TECH": -0.25, "TW_EQ": -0.15, "US_EQ": -0.15, "GL_BOND": -0.10, "GOLD": -0.05, "CASH": 0.0}},
    {"id": "jobloss", "name": "失業 6 個月", "job_loss_months": 6,
     "asset_shocks": {}},
    {"id": "combo", "name": "股災 ＋ 失業 6 個月", "job_loss_months": 6,
     "asset_shocks": {"TW_TECH": -0.50, "TW_EQ": -0.45, "US_EQ": -0.40, "GL_BOND": 0.05, "GOLD": 0.10, "CASH": 0.0}},
]


if __name__ == "__main__":
    for name, make in [("model_output.json", build_model_output),
                       ("user_profile.json", lambda: USER), ("scenarios.json", lambda: SCENARIOS)]:
        path = OUT / name
        if path.exists():
            print("keeping", name)
            continue
        payload = json.dumps(make(), ensure_ascii=False, indent=2)
        with path.open("x", encoding="utf-8") as stream:
            stream.write(payload)
        print("wrote", name)


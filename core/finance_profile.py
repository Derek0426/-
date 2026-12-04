"""
用「真實財務資料」估計風險承受度（補強問卷），並計算使用者目前的整體配置。
規則都是透明、可解釋的加總分數，評審問起來講得清楚。
"""
from __future__ import annotations

EMERGENCY_MONTHS = 6          # 先保留幾個月的緊急預備金，不拿去投資
RETIRE_AGE = 65


def _interp(x, xs, ys):
    """分段線性內插（xs 遞增）。"""
    if x <= xs[0]:
        return ys[0]
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1]


def summarize(user: dict) -> dict:
    accts = user["accounts"]
    assets = [a for a in accts if a["kind"] == "asset"]
    liabs = [a for a in accts if a["kind"] == "liability"]
    total_assets = sum(a["balance"] for a in assets)
    total_liabs = sum(a["balance"] for a in liabs)
    debt_pay = sum(a.get("monthly_payment", 0) or 0 for a in liabs)
    liquid = sum(a["balance"] for a in assets if a.get("asset_id") == "CASH")
    monthly_out = user["monthly_expenses"] + debt_pay
    reserve = min(liquid, EMERGENCY_MONTHS * monthly_out)

    # 可投資資產：有對應 asset_id 的帳戶，扣掉緊急預備金
    by_asset: dict[str, float] = {}
    for a in assets:
        if a.get("asset_id"):
            by_asset[a["asset_id"]] = by_asset.get(a["asset_id"], 0) + a["balance"]
    by_asset["CASH"] = by_asset.get("CASH", 0) - reserve
    investable = sum(by_asset.values())

    return {
        "total_assets": total_assets,
        "total_liabs": total_liabs,
        "net_worth": total_assets - total_liabs,
        "debt_payments": debt_pay,
        "monthly_out": monthly_out,
        "liquid": liquid,
        "reserve": reserve,
        "investable": investable,
        "holdings": by_asset,                       # 各資產類別金額（不含預備金）
        "non_investable": total_assets - investable - reserve,
    }


def risk_score(user: dict, s: dict) -> dict:
    """回傳 0–100 分、四個因子分數、類型與對應的風險趨避係數 λ。"""
    emergency_months = s["liquid"] / s["monthly_out"] if s["monthly_out"] else 0
    debt_ratio = s["debt_payments"] / user["monthly_income"] if user["monthly_income"] else 1
    horizon = max(RETIRE_AGE - user["age"], 0)
    stab = {"穩定": 25, "普通": 15, "不穩定": 5}.get(user.get("income_stability", "普通"), 15)
    stab = max(stab - 5 * user.get("dependents", 0), 0)

    factors = [
        {"name": "緊急預備金", "detail": f"可撐 {emergency_months:.1f} 個月",
         "score": _interp(emergency_months, [0, 3, 6, 12, 24], [0, 5, 10, 18, 25])},
        {"name": "負債負擔", "detail": f"月還款佔收入 {debt_ratio:.0%}",
         "score": _interp(debt_ratio, [0, 0.1, 0.3, 0.5], [25, 18, 8, 0])},
        {"name": "投資年限", "detail": f"距退休 {horizon} 年",
         "score": min(25, horizon / 45 * 25)},
        {"name": "收入穩定度", "detail": f"{user.get('income_stability', '普通')}，扶養 {user.get('dependents', 0)} 人",
         "score": stab},
    ]
    total = sum(f["score"] for f in factors)
    return {"score": total, "factors": factors, "label": label_for(total), "risk_aversion": lam_from_score(total)}


def lam_from_score(score: float) -> float:
    """0 分 → λ=10（很保守）；100 分 → λ=2（很積極）。"""
    return 10 - 8 * score / 100


def label_for(score: float) -> str:
    return "積極型" if score >= 75 else ("穩健型" if score >= 45 else "保守型")

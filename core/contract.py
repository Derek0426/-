"""
檢查模型輸出 JSON 是否符合 CONTRACT.md。
模型同學可以直接跑：  python -m core.contract data/model_output.json
"""
from __future__ import annotations

import json
import sys

REQUIRED_TOP = ["meta", "assets", "correlation", "frontier", "max_sharpe", "utility_portfolios"]


def validate(d: dict) -> tuple[list[str], list[str]]:
    errors, warns = [], []
    for k in REQUIRED_TOP:
        if k not in d:
            errors.append(f"缺少欄位 `{k}`")
    if errors:
        return errors, warns

    ids = [a.get("id") for a in d["assets"]]
    n = len(ids)
    if len(set(ids)) != n:
        errors.append("assets 的 id 有重複")
    for a in d["assets"]:
        for k in ("id", "name", "exp_return", "volatility"):
            if k not in a:
                errors.append(f"asset {a.get('id')} 缺少 `{k}`")
        if a.get("exp_return", 0) > 1 or a.get("volatility", 0) > 2:
            warns.append(f"asset {a.get('id')} 的數字看起來像百分比（應為小數，例如 0.08 代表 8%）")

    C = d["correlation"]
    if len(C) != n or any(len(r) != n for r in C):
        errors.append(f"correlation 必須是 {n}×{n}，順序與 assets 相同")
    else:
        for i in range(n):
            if abs(C[i][i] - 1) > 1e-6:
                errors.append(f"correlation 對角線第 {i} 格不是 1")
            for j in range(n):
                if abs(C[i][j] - C[j][i]) > 1e-6:
                    errors.append("correlation 不對稱")
                    break

    cap = d["meta"].get("max_weight", 1.0)

    def check_port(p, label):
        w = p.get("weights", {})
        extra = set(w) - set(ids)
        if extra:
            errors.append(f"{label} 的 weights 有不存在的 id：{sorted(extra)}")
        s = sum(w.values())
        if abs(s - 1) > 0.01:
            errors.append(f"{label} 權重加總 = {s:.3f}（應為 1）")
        if any(v < -1e-6 for v in w.values()):
            errors.append(f"{label} 有負權重（我們假設不放空）")
        if any(v > cap + 0.005 for v in w.values()):
            warns.append(f"{label} 有權重超過上限 {cap:.0%}")
        for k in ("ret", "vol"):
            if k not in p:
                errors.append(f"{label} 缺少 `{k}`")

    check_port(d["max_sharpe"], "max_sharpe")
    if not d["utility_portfolios"]:
        errors.append("utility_portfolios 是空的")
    for p in d["utility_portfolios"]:
        if "risk_aversion" not in p:
            errors.append("utility_portfolios 每一筆都要有 `risk_aversion`")
        check_port(p, f"utility λ={p.get('risk_aversion')}")
    if len(d["utility_portfolios"]) < 5:
        warns.append("utility_portfolios 少於 5 筆，風險滑桿會很跳")
    if len(d["frontier"]) < 10:
        warns.append("frontier 點數少於 10，曲線會不平滑")
    return errors, warns


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/model_output.json"
    with open(path, encoding="utf-8") as f:
        e, w = validate(json.load(f))
    for x in e:
        print("❌", x)
    for x in w:
        print("⚠️ ", x)
    print("✅ 格式正確" if not e else f"共 {len(e)} 個錯誤")
    sys.exit(1 if e else 0)

"""
配置原因的白話解釋。

1. template_explanation()：純規則產生，永遠可用、不會當機（Demo 保底）。
2. ai_explanation()：依序嘗試
     a) .env 有 BEDROCK_MODEL_ID → 直接用 boto3 呼叫 AWS Bedrock（推薦，最少環節）
     b) .env 有 BACKEND_URL      → 打後端同學的 API（格式見 CONTRACT.md 第 4 節）
   全部失敗就回傳 None，前端會自動退回模板版本。
"""
from __future__ import annotations

import json
import os

import requests

SYSTEM_PROMPT = """你是銀行理財原型系統裡的解說員，對象是沒有金融背景的一般民眾。
規則：
- 只能使用 context 裡提供的數字，不可自行編造任何數字或商品名稱。
- 不可承諾報酬，不可說「保證」「一定」。所有報酬、波動都要說明是「依歷史資料估計」。
- 用繁體中文，口吻親切、白話，避免術語；非用不可的術語（如波動、相關性）要順便解釋。
- 用 Markdown，3 到 5 段，每段開頭用粗體小標，例如 **為什麼要調？**。總長度 250 字以內。
- 最後一句提醒：此為示範原型，不構成投資建議。"""


def build_context(user, risk, names, cur_w, rec_w, cur_stats, rec_stats, corr_lookup, summary, rec_label):
    diffs = sorted(((rec_w.get(k, 0) - cur_w.get(k, 0), k) for k in names), key=lambda x: x[0])
    return {
        "user": {"name": user["name"], "age": user["age"], "occupation": user["occupation"]},
        "risk_label": risk["label"],
        "risk_score": round(risk["score"]),
        "emergency_reserve": summary["reserve"],
        "investable": summary["investable"],
        "portfolio_label": rec_label,
        "current_weights": {names[k]: round(v, 4) for k, v in cur_w.items()},
        "recommended_weights": {names[k]: round(v, 4) for k, v in rec_w.items()},
        "biggest_cuts": [(names[k], round(d, 4)) for d, k in diffs if d < -0.02][:3],
        "biggest_adds": [(names[k], round(d, 4)) for d, k in reversed(diffs) if d > 0.02][:3],
        "current_stats": cur_stats,
        "recommended_stats": rec_stats,
        "corr_tw_tech_tw_eq": corr_lookup("TW_TECH", "TW_EQ"),
        "note": "所有預期報酬與波動皆依歷史資料估計，不代表未來績效。",
    }


def _pct(x):
    return f"{x * 100:.0f}%"


def template_explanation(ctx: dict) -> str:
    cur = ctx["current_weights"]
    tw = cur.get("台股科技", 0) + cur.get("台股大盤", 0)
    lines = []
    if tw > 0.4:
        c = ctx.get("corr_tw_tech_tw_eq")
        corr_txt = f"（歷史相關係數約 {c:.2f}，幾乎同漲同跌）" if c is not None else ""
        lines.append(f"**為什麼要調？** 把你在各家機構的帳戶加總起來，台股相關資產佔可投資資產的 **{_pct(tw)}**。"
                     f"台股科技和台股大盤高度連動{corr_txt}，等於把雞蛋放在同一個籃子。")
    cuts = "、".join(f"{n} {_pct(-d)}" for n, d in ctx["biggest_cuts"])
    adds = "、".join(f"{n} {_pct(d)}" for n, d in ctx["biggest_adds"])
    if cuts or adds:
        lines.append(f"**怎麼調？** 建議減少 {cuts or '—'}，增加 {adds or '—'}。"
                     f"新增的資產和台股的連動低，跌的時候不會一起跌。")
    c, r = ctx["current_stats"], ctx["recommended_stats"]
    lines.append(f"**調完會怎樣？** 依歷史資料估計，預期年報酬 {_pct(c['ret'])} → {_pct(r['ret'])}，"
                 f"年化波動 {_pct(c['vol'])} → {_pct(r['vol'])}。"
                 f"簡單說：用少一點的報酬，換大幅降低的上下震盪。")
    lines.append(f"**為什麼是這個比例？** 系統以問卷為基礎，再用你的實際財務狀況（預備金、負債、投資年限、收入穩定度）"
                 f"交叉判斷你是 **{ctx['risk_label']}**（{ctx['risk_score']} 分），"
                 f"並已先保留 NT$ {ctx['emergency_reserve'] / 1e4:.0f} 萬緊急預備金不投入市場。")
    return "\n\n".join(lines)


def ai_configured() -> bool:
    return bool(os.getenv("BEDROCK_MODEL_ID") or os.getenv("BACKEND_URL"))


def ai_source() -> str:
    if os.getenv("BEDROCK_MODEL_ID"):
        return f"Bedrock（{os.getenv('BEDROCK_MODEL_ID')}）"
    if os.getenv("BACKEND_URL"):
        return "後端 API"
    return ""


def _bedrock(ctx: dict, timeout: float) -> str | None:
    import boto3
    from botocore.config import Config

    model = os.getenv("BEDROCK_MODEL_ID")
    region = os.getenv("AWS_REGION", "us-west-2")
    client = boto3.client("bedrock-runtime", region_name=region,
                          config=Config(connect_timeout=5, read_timeout=timeout, retries={"max_attempts": 1}))
    user_msg = "請根據以下資料，向使用者解釋為什麼建議這樣調整配置：\n\n" + json.dumps(ctx, ensure_ascii=False, indent=2)
    # 有些模型要用「跨區域推論」ID（前面加 us.），兩種都試
    candidates = [model] + ([f"us.{model}"] if not model.startswith(("us.", "arn:")) else [])
    last_err = None
    for mid in candidates:
        try:
            resp = client.converse(
                modelId=mid,
                system=[{"text": SYSTEM_PROMPT}],
                messages=[{"role": "user", "content": [{"text": user_msg}]}],
                inferenceConfig={"maxTokens": 800, "temperature": 0.3},
            )
            return resp["output"]["message"]["content"][0]["text"]
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise last_err


def _backend(ctx: dict, timeout: float) -> str | None:
    url = os.getenv("BACKEND_URL")
    r = requests.post(url.rstrip("/") + "/explain", json={"context": ctx}, timeout=timeout)
    r.raise_for_status()
    return r.json().get("text") or None


def ai_explanation(ctx: dict, timeout: float = 25) -> tuple[str | None, str | None]:
    """回傳 (文字, 錯誤訊息)。成功時錯誤訊息為 None。"""
    try:
        if os.getenv("BEDROCK_MODEL_ID"):
            return _bedrock(ctx, timeout), None
        if os.getenv("BACKEND_URL"):
            return _backend(ctx, timeout), None
        return None, "未設定 BEDROCK_MODEL_ID 或 BACKEND_URL"
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


if __name__ == "__main__":
    # 快速測試 Bedrock 連線：  python -m core.explain
    from dotenv import load_dotenv

    load_dotenv()
    demo = {"risk_label": "穩健型", "risk_score": 71,
            "current_weights": {"台股科技": 0.67, "美股大盤": 0.13},
            "recommended_weights": {"台股科技": 0.11, "美股大盤": 0.35, "全球投資級債": 0.29},
            "current_stats": {"ret": 0.096, "vol": 0.206}, "recommended_stats": {"ret": 0.069, "vol": 0.094},
            "note": "依歷史資料估計"}
    print("使用：", ai_source() or "（未設定）")
    text, err = ai_explanation(demo)
    print(text if text else f"❌ 失敗：{err}")

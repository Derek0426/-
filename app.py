"""
全財富配置助理（黑客松原型）— Streamlit 前端
執行：  streamlit run app.py

資料來源（全部在 data/ 資料夾）：
  model_output.json  ← 模型同學輸出（格式見 CONTRACT.md）
  user_profile.json  ← 虛構使用者跨機構資產負債
  scenarios.json     ← 壓力測試情境
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from core.contract import validate
from core.explain import ai_configured, ai_explanation, ai_source, build_context, template_explanation
from core.finance_profile import EMERGENCY_MONTHS, label_for, lam_from_score, risk_score, summarize
from core.portfolio_math import cov_from, port_stats

load_dotenv()

# ───────────────────────── 可調整的設定 ─────────────────────────
APP_TITLE = "全財富配置助理"            # ← 企劃同學決定產品名稱後改這裡
APP_SUBTITLE = "整合你在每一家機構的資產與負債，用真實財務狀況算出最適配置"
DATA = Path(__file__).parent / "data"

FONT = "Noto Sans TC, Noto Sans CJK TC, PingFang TC, Microsoft JhengHei, Heiti TC, sans-serif"
C_CURRENT = "#9c9c9c"   # 目前配置（灰）
C_REC = "#257de0"       # 建議配置（藍）
C_SHARPE = "#f47230"    # 最大夏普（橘）
C_TEXT2 = "#666666"
ASSET_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
C_NONINV = "#c8c8c8"

LOGO = Path(__file__).parent / "assets" / "icon.png"
st.set_page_config(page_title=APP_TITLE, page_icon=str(LOGO) if LOGO.exists() else "📊", layout="wide", initial_sidebar_state="collapsed")
LOGO_FULL = Path(__file__).parent / "logo_full.png"
if LOGO_FULL.exists() and LOGO.exists():
    st.logo(str(LOGO_FULL), icon_image=str(LOGO), size="large")   # 左上角 logo

# 字放大、中文字型（投影幕上要看得清楚）
st.markdown(f"""
<style>
  h1, h2, h3, p, li, label, td, th, [data-testid="stMarkdownContainer"] {{ font-family: {FONT}; }}
  [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ font-size: 1.2rem; line-height: 1.7; }}
  h1 {{ font-size: 2.6rem !important; }}
  h2 {{ font-size: 2.0rem !important; margin-top: 1.2rem; }}
  [data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{ font-size: 2.1rem !important; font-weight: 600; }}
  [data-testid="stMetricLabel"] p {{ font-size: 1.1rem !important; }}
  [data-testid="stCaptionContainer"] p {{ font-size: 1.0rem; }}
  .est-tag {{ display:inline-block; padding:2px 10px; border-radius:6px; background:#fff4e5;
              color:#8a4b00; font-size:0.95rem; margin-left:8px; vertical-align:middle; }}
  [data-testid="stTable"] td, [data-testid="stTable"] th {{ font-size: 1.05rem !important; }}
  .block-container {{ padding-top: 2rem; max-width: 1400px; }}
</style>
""", unsafe_allow_html=True)

PLOT_CFG = {"displayModeBar": False}


def style(fig: go.Figure, height=480, legend=True) -> go.Figure:
    fig.update_layout(
        font=dict(family=FONT, size=17, color="#191919"),
        height=height, template="plotly_white",
        margin=dict(l=10, r=10, t=40, b=10),
        hoverlabel=dict(font_size=16, font_family=FONT),
        showlegend=legend,
        legend=dict(font=dict(size=16), orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig.update_xaxes(gridcolor="#eeeeee", zeroline=False)
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def wan(x: float, digits=0) -> str:
    """金額轉成「NT$ 123 萬」。"""
    return f"NT$ {x / 1e4:,.{digits}f} 萬"


def pct(x: float, digits=1) -> str:
    return f"{x * 100:.{digits}f}%"


def est_tag(meta) -> str:
    return f'<span class="est-tag">依 {meta["data_start"]}–{meta["data_end"]} 歷史資料估計</span>'


# ───────────────────────── 載入資料 ─────────────────────────
@st.cache_data
def load(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


try:
    model = load("model_output.json")
    user = load("user_profile.json")
    scenarios = load("scenarios.json")
except FileNotFoundError as e:
    st.error(f"找不到資料檔：{e.filename}。請先執行 `python mock_data.py` 產生假資料。")
    st.stop()

errs, warns = validate(model)
if errs:
    st.error("模型輸出格式有誤，請對照 CONTRACT.md：\n\n" + "\n".join(f"- {x}" for x in errs))
    st.stop()

meta = model["meta"]
assets = model["assets"]
ids = [a["id"] for a in assets]
names = {a["id"]: a["name"] for a in assets}
color_of = {a["id"]: ASSET_COLORS[i % len(ASSET_COLORS)] for i, a in enumerate(assets)}
mu = np.array([a["exp_return"] for a in assets])
vols = np.array([a["volatility"] for a in assets])
corr = np.array(model["correlation"])
cov = cov_from(vols, corr)
rf = meta.get("risk_free_rate", 0.0)
cap = meta.get("max_weight", 1.0)


def corr_lookup(a, b):
    return float(corr[ids.index(a), ids.index(b)]) if a in ids and b in ids else None


def vec(wd: dict) -> np.ndarray:
    return np.array([wd.get(i, 0.0) for i in ids])


summary = summarize(user)
risk = risk_score(user, summary)

unmapped = [k for k in summary["holdings"] if k not in ids]
cur_w = {i: summary["holdings"].get(i, 0) / summary["investable"] for i in ids}
cur_stats = port_stats(vec(cur_w), mu, cov, rf)

# 側邊欄：資料狀態（Demo 時收起來）
with st.sidebar:
    st.subheader("資料狀態")
    st.write("模型輸出：", "🧪 假資料" if meta.get("is_mock") else "✅ 模型真實結果")
    st.write("AI 解釋：", f"✅ {ai_source()}" if ai_configured() else "— 未設定（使用規則版）")
    for w in warns:
        st.warning(w)
    if unmapped:
        st.warning(f"使用者持有的 {unmapped} 不在模型資產清單中，已排除。")
    if st.session_state.get("ai_last_error"):
        st.error(f"上次 AI 呼叫失敗：{st.session_state['ai_last_error']}")
    if st.button("重新載入資料"):
        st.cache_data.clear()
        st.rerun()

# ───────────────────────── 標題 ─────────────────────────
st.title(APP_TITLE)
st.markdown(f"#### {APP_SUBTITLE}")
if meta.get("is_mock"):
    st.warning("目前畫面使用**示範假資料**，數字僅供版面測試。", icon="🧪")

# ═════════════════════ 1. 使用者總覽 ═════════════════════
st.header("① 你的整體財務狀況")
st.caption(f"{user['name']}｜{user['age']} 歲｜{user['occupation']}｜資料經使用者授權，透過開放金融串接各機構（示範為虛構資料）")

m = st.columns(4)
m[0].metric("總資產", wan(summary["total_assets"]))
m[1].metric("總負債", wan(summary["total_liabs"]))
m[2].metric("淨資產", wan(summary["net_worth"]))
m[3].metric("可投資金額", wan(summary["investable"]), help=f"已扣除 {EMERGENCY_MONTHS} 個月緊急預備金與保單等不可投資資產")

left, right = st.columns([3, 2])
with left:
    st.subheader("資產分布在哪些機構")
    acc = [a for a in user["accounts"] if a["kind"] == "asset"]
    labels, parents, values, colors, texts = [], [], [], [], []
    for inst in dict.fromkeys(a["institution"] for a in acc):
        labels.append(inst); parents.append(""); values.append(sum(a["balance"] for a in acc if a["institution"] == inst))
        colors.append("#ffffff"); texts.append("")
    for a in acc:
        labels.append(f"{a['institution']}｜{a['product']}"); parents.append(a["institution"]); values.append(a["balance"])
        colors.append(color_of.get(a.get("asset_id"), C_NONINV))
        texts.append(f"{a['product']}<br>{wan(a['balance'])}")
    fig = go.Figure(go.Treemap(labels=labels, parents=parents, values=values, branchvalues="total",
                               text=texts, texttemplate="%{text}", textfont=dict(size=17),
                               marker=dict(colors=colors, line=dict(color="#ffffff", width=2)),
                               hovertemplate="%{label}<br>%{value:,.0f} 元<extra></extra>"))
    fig.update_layout(uniformtext=dict(minsize=12, mode="hide"))
    st.plotly_chart(style(fig, 420, legend=False), width="stretch", config=PLOT_CFG, theme=None)
with right:
    st.subheader("目前可投資資產的類別")
    hold = {k: v for k, v in summary["holdings"].items() if v > 0 and k in ids}
    fig = go.Figure(go.Pie(labels=[names[k] for k in hold], values=list(hold.values()), hole=0.55,
                           marker=dict(colors=[color_of[k] for k in hold], line=dict(color="#fff", width=2)),
                           textinfo="label+percent", textfont=dict(size=17), sort=False,
                           hovertemplate="%{label}<br>%{value:,.0f} 元（%{percent}）<extra></extra>"))
    st.plotly_chart(style(fig, 420, legend=False), width="stretch", config=PLOT_CFG, theme=None)

tw_share = cur_w.get("TW_TECH", 0) + cur_w.get("TW_EQ", 0)
if tw_share > 0.4:
    st.error(f"**集中度警示**：分散在不同機構看不出來，但加總後台股相關資產佔可投資金額 **{pct(tw_share, 0)}**。", icon="⚠️")

with st.expander("負債明細"):
    liab = pd.DataFrame([{"機構": a["institution"], "項目": a["product"], "餘額": f"{a['balance']:,}",
                          "每月還款": f"{a.get('monthly_payment', 0) or 0:,}"} for a in user["accounts"] if a["kind"] == "liability"])
    st.dataframe(liab, hide_index=True, width="stretch")

# ═════════════════════ 風險承受度 + 滑桿 ═════════════════════
st.header("② 用真實財務資料補強風險評估")
c1, c2 = st.columns([2, 3])
with c1:
    st.metric("系統估計", f"{risk['label']}　{risk['score']:.0f} 分")
    st.caption("在既有問卷之外，用跨機構財務資料交叉驗證；四個因子各 25 分，規則透明、可解釋")
with c2:
    f = risk["factors"]
    fig = go.Figure(go.Bar(y=[x["name"] for x in f][::-1], x=[x["score"] for x in f][::-1], orientation="h",
                           marker=dict(color=C_REC, cornerradius=4),
                           text=[f"{x['score']:.0f} / 25　{x['detail']}" for x in f][::-1], textposition="outside",
                           textfont=dict(size=16), hovertemplate="%{y}: %{x:.1f} 分<extra></extra>", width=0.55))
    fig.update_xaxes(range=[0, 45], showticklabels=False, showgrid=False)
    st.plotly_chart(style(fig, 260, legend=False), width="stretch", config=PLOT_CFG, theme=None)

default_score = int(round(risk["score"]))
score = st.slider("想更保守或更積極？拖動看看配置怎麼變（預設為系統估計值）", 0, 100, default_score, 1,
                  help="分數越高越積極，對應的風險趨避係數 λ 越低")
lam = lam_from_score(score)
util = model["utility_portfolios"]
rec = min(util, key=lambda p: abs(p["risk_aversion"] - lam))
st.caption(f"目前選擇：**{label_for(score)}（{score} 分）** → 風險趨避係數 λ ≈ {rec['risk_aversion']:.1f}"
           + ("" if score == default_score else f"　｜系統原始估計為 {default_score} 分"))

rec_w = rec["weights"]
rec_stats = {"ret": rec["ret"], "vol": rec["vol"], "sharpe": rec.get("sharpe", (rec["ret"] - rf) / rec["vol"])}
ms = model["max_sharpe"]
ms_stats = {"ret": ms["ret"], "vol": ms["vol"], "sharpe": ms.get("sharpe", (ms["ret"] - rf) / ms["vol"])}

# ═════════════════════ 3. 效率前緣 ═════════════════════
st.header("③ 效率前緣：你現在的位置 vs. 建議組合")
st.markdown(f"每一點代表一種配置；越往左上越好（風險低、報酬高）。{est_tag(meta)}", unsafe_allow_html=True)

fr = pd.DataFrame(model["frontier"]).sort_values("vol")
fig = go.Figure()
fig.add_trace(go.Scatter(x=fr["vol"], y=fr["ret"], mode="lines", name="效率前緣",
                         line=dict(color="#191919", width=2), hovertemplate="波動 %{x:.1%}<br>報酬 %{y:.1%}<extra>效率前緣</extra>"))
fig.add_trace(go.Scatter(x=vols, y=mu, mode="markers+text", name="單一資產", text=[names[i] for i in ids],
                         textposition="middle right", textfont=dict(size=15, color=C_TEXT2),
                         marker=dict(size=10, color=C_TEXT2), hovertemplate="%{text}<br>波動 %{x:.1%}<br>報酬 %{y:.1%}<extra></extra>"))
fig.add_trace(go.Scatter(x=[cur_stats["vol"]], y=[cur_stats["ret"]], mode="markers+text", name="你目前的配置",
                         text=["你目前"], textposition="bottom center", textfont=dict(size=17),
                         marker=dict(size=20, color=C_CURRENT, symbol="x", line=dict(color="#fff", width=2)),
                         hovertemplate="你目前的配置<br>波動 %{x:.1%}<br>報酬 %{y:.1%}<extra></extra>"))
fig.add_trace(go.Scatter(x=[ms_stats["vol"]], y=[ms_stats["ret"]], mode="markers+text", name="最大夏普組合",
                         text=["最大夏普"], textposition="top left", textfont=dict(size=17),
                         marker=dict(size=22, color=C_SHARPE, symbol="star", line=dict(color="#fff", width=2)),
                         hovertemplate="最大夏普組合<br>波動 %{x:.1%}<br>報酬 %{y:.1%}<extra></extra>"))
fig.add_trace(go.Scatter(x=[rec_stats["vol"]], y=[rec_stats["ret"]], mode="markers+text", name="建議組合（最佳效用）",
                         text=["建議"], textposition="top left", textfont=dict(size=18, color=C_REC),
                         marker=dict(size=20, color=C_REC, symbol="diamond", line=dict(color="#fff", width=2)),
                         hovertemplate="建議組合<br>波動 %{x:.1%}<br>報酬 %{y:.1%}<extra></extra>"))
fig.add_annotation(x=rec_stats["vol"], y=rec_stats["ret"], ax=cur_stats["vol"], ay=cur_stats["ret"],
                   xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.5,
                   arrowwidth=2, arrowcolor=C_REC, opacity=0.6, text="")
fig.update_xaxes(title="年化波動（風險）", tickformat=".0%", rangemode="tozero")
fig.update_yaxes(title="年化期望報酬", tickformat=".0%")
st.plotly_chart(style(fig, 560), width="stretch", config=PLOT_CFG, theme=None)

k = st.columns(3)
for col, title, s in [(k[0], "你目前", cur_stats), (k[1], "建議組合", rec_stats), (k[2], "最大夏普（參考）", ms_stats)]:
    with col:
        st.markdown(f"**{title}**")
        a, b, c = st.columns(3)
        a.metric("期望報酬", pct(s["ret"]))
        b.metric("波動", pct(s["vol"]))
        c.metric("夏普", f"{s['sharpe']:.2f}")
st.caption(f"⚠️ 以上數字皆依 {meta['data_start']}–{meta['data_end']} 歷史資料估計。最大夏普組合是「用同一段資料算出來的最佳解」，"
           f"屬於樣本內數字，不能當作未來的預期績效（見最後的樣本外檢驗）。每檔權重上限 {cap:.0%}。")

# ═════════════════════ 4. 建議配置 + AI 解釋 ═════════════════════
st.header("④ 建議怎麼調整")
choice = st.radio("比較對象", ["建議組合（依你的風險承受度）", "最大夏普組合"], horizontal=True, label_visibility="collapsed")
tgt_w = rec_w if choice.startswith("建議") else ms["weights"]
tgt_stats = rec_stats if choice.startswith("建議") else ms_stats
tgt_name = "建議" if choice.startswith("建議") else "最大夏普"
tgt_color = C_REC if choice.startswith("建議") else C_SHARPE

order = ids[::-1]
fig = go.Figure()
fig.add_trace(go.Bar(y=[names[i] for i in order], x=[tgt_w.get(i, 0) for i in order], orientation="h", name=tgt_name,
                     marker=dict(color=tgt_color, cornerradius=4), text=[pct(tgt_w.get(i, 0), 0) for i in order],
                     textposition="outside", textfont=dict(size=16), hovertemplate="%{y} " + tgt_name + " %{x:.1%}<extra></extra>"))
fig.add_trace(go.Bar(y=[names[i] for i in order], x=[cur_w.get(i, 0) for i in order], orientation="h", name="目前",
                     marker=dict(color=C_CURRENT, cornerradius=4), text=[pct(cur_w.get(i, 0), 0) for i in order],
                     textposition="outside", textfont=dict(size=16), hovertemplate="%{y} 目前 %{x:.1%}<extra></extra>"))
fig.add_vline(x=cap, line=dict(color="#999", dash="dot", width=1.5),
              annotation_text=f"單一資產上限 {cap:.0%}", annotation_position="top", annotation_font_size=14)
fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, legend=dict(traceorder="reversed"))
fig.update_xaxes(tickformat=".0%", range=[0, max(max(cur_w.values()), max(tgt_w.values())) * 1.2])

g1, g2 = st.columns([3, 2])
with g1:
    st.plotly_chart(style(fig, 470), width="stretch", config=PLOT_CFG, theme=None)
with g2:
    st.markdown("**金額怎麼移動**")
    inv = summary["investable"]
    moves = pd.DataFrame([{"資產": names[i], "目前": wan(cur_w.get(i, 0) * inv), "調整後": wan(tgt_w.get(i, 0) * inv),
                           "差額": (tgt_w.get(i, 0) - cur_w.get(i, 0)) * inv} for i in ids])
    moves = moves.sort_values("差額")
    moves["差額"] = moves["差額"].map(lambda x: ("＋" if x > 0 else "－" if x < 0 else "") + wan(abs(x)))
    st.table(moves.set_index("資產"))
    st.caption(f"另保留 {wan(summary['reserve'])} 緊急預備金（{EMERGENCY_MONTHS} 個月支出），不投入市場")

ctx = build_context(user, risk, names, cur_w, tgt_w, cur_stats, tgt_stats, corr_lookup, summary, tgt_name)
with st.container(border=True):
    st.markdown("### 💬 為什麼這樣配？")
    key = f"ai_{tgt_name}_{rec['risk_aversion']}"
    if key in st.session_state:
        st.markdown(st.session_state[key])
        st.caption("🤖 由 AI 產生，數字依歷史資料估計，不構成投資建議")
    else:
        st.markdown(template_explanation(ctx))
        if ai_configured() and st.button("🤖 請 AI 用更白話的方式解釋"):
            with st.spinner("AI 思考中…"):
                text, err = ai_explanation(ctx)
            if text:
                st.session_state[key] = text
                st.rerun()
            else:
                st.warning("AI 服務暫時沒有回應，先顯示系統說明。")
                st.session_state["ai_last_error"] = err

# ═════════════════════ 5. 壓力測試 ═════════════════════
st.header("⑤ 壓力測試：如果壞事發生")


def stress(weights: dict, sc: dict) -> dict:
    inv = summary["investable"]
    amt = {i: weights.get(i, 0) * inv for i in ids}
    inv_loss = sum(amt[i] * sc.get("asset_shocks", {}).get(i, 0) for i in ids)
    months = sc.get("job_loss_months", 0)
    cash_need = months * summary["monthly_out"]
    cash_avail = summary["reserve"] + amt.get("CASH", 0)
    forced_sell = max(0.0, cash_need - cash_avail)
    after = summary["net_worth"] + inv_loss - cash_need
    return {"inv_loss": inv_loss, "cash_need": cash_need, "forced_sell": forced_sell,
            "after": after, "drop": after - summary["net_worth"]}


res = [{"情境": sc["name"], "目前": stress(cur_w, sc), "建議": stress(rec_w, sc), "sc": sc} for sc in scenarios]

fig = go.Figure()
fig.add_trace(go.Bar(x=[r["情境"] for r in res], y=[-r["目前"]["drop"] / 1e4 for r in res], name="目前配置",
                     marker=dict(color=C_CURRENT, cornerradius=4), text=[wan(-r["目前"]["drop"]) for r in res],
                     textposition="outside", textfont=dict(size=15), hovertemplate="%{x}<br>目前配置 淨資產減少 %{y:,.0f} 萬元<extra></extra>"))
fig.add_trace(go.Bar(x=[r["情境"] for r in res], y=[-r["建議"]["drop"] / 1e4 for r in res], name="建議配置",
                     marker=dict(color=C_REC, cornerradius=4), text=[wan(-r["建議"]["drop"]) for r in res],
                     textposition="outside", textfont=dict(size=15), hovertemplate="%{x}<br>建議配置 淨資產減少 %{y:,.0f} 萬元<extra></extra>"))
fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
fig.update_yaxes(title="淨資產減少（萬元）", tickformat=",.0f", rangemode="tozero")
st.plotly_chart(style(fig, 470), width="stretch", config=PLOT_CFG, theme=None)

pick = st.selectbox("看單一情境細節", [r["情境"] for r in res], index=len(res) - 1)
r = next(x for x in res if x["情境"] == pick)
d1, d2 = st.columns([3, 2])
with d1:
    nw = summary["net_worth"]
    fig = go.Figure(go.Bar(x=["事件前", "事件後（目前配置）", "事件後（建議配置）"],
                           y=[nw / 1e4, r["目前"]["after"] / 1e4, r["建議"]["after"] / 1e4],
                           marker=dict(color=["#191919", C_CURRENT, C_REC], cornerradius=4),
                           text=[wan(nw), wan(r["目前"]["after"]), wan(r["建議"]["after"])], textposition="outside",
                           textfont=dict(size=17), hovertemplate="%{x}<br>淨資產 %{y:,.0f} 萬元<extra></extra>", width=0.55))
    fig.update_yaxes(title="淨資產（萬元）", tickformat=",.0f", range=[0, nw / 1e4 * 1.18])
    st.plotly_chart(style(fig, 420, legend=False), width="stretch", config=PLOT_CFG, theme=None)
with d2:
    st.metric("淨資產減少（目前配置）", wan(-r["目前"]["drop"]))
    st.metric("淨資產減少（建議配置）", wan(-r["建議"]["drop"]),
              delta=f"少損失 {wan(r['建議']['after'] - r['目前']['after'])}", delta_color="normal")
    if r["sc"].get("job_loss_months"):
        need = r["建議"]["cash_need"]
        st.markdown(f"失業 {r['sc']['job_loss_months']} 個月需要 **{wan(need)}** 生活費＋還款。")
        if r["建議"]["forced_sell"] > 0:
            st.markdown(f"預備金不夠，需在低點賣出 **{wan(r['建議']['forced_sell'])}** 投資部位。")
        else:
            st.success("緊急預備金足以支應，不必在低點賣出投資。")
st.caption("情境衝擊幅度參考歷史事件設定，屬假設性情境，非預測。")

# ═════════════════════ 附錄：樣本外檢驗 ═════════════════════
oos = model.get("out_of_sample")
if oos:
    st.header("附錄：樣本外檢驗（模型誠實度）")
    st.markdown(f"用 **{oos['train_period']}** 的資料算出權重，再看 **{oos['test_period']}**（模型沒看過的期間）的實際表現。")
    series = oos["series"]
    pal = [C_SHARPE, C_REC, "#00b894", "#6a4ce2"]
    fig = go.Figure()
    for i, (nm, nav) in enumerate(series.items()):
        fig.add_trace(go.Scatter(x=oos["dates"], y=nav, mode="lines", name=nm, line=dict(width=2.5, color=pal[i % len(pal)]),
                                 hovertemplate=nm + "<br>%{x}：%{y:.3f}<extra></extra>"))
    fig.add_hline(y=1, line=dict(color="#bbb", width=1))
    fig.update_yaxes(title="淨值（起點 = 1）")
    fig.update_layout(hovermode="x unified")
    st.plotly_chart(style(fig, 440), width="stretch", config=PLOT_CFG, theme=None)

    rows = []
    for nm, nav in series.items():
        nav = np.array(nav, dtype=float)
        rets = nav[1:] / nav[:-1] - 1
        ann_r = (nav[-1] / nav[0]) ** (12 / len(rets)) - 1
        ann_v = rets.std(ddof=1) * np.sqrt(12)
        mdd = (nav / np.maximum.accumulate(nav) - 1).min()
        rows.append({"策略": nm, "年化報酬": pct(ann_r), "年化波動": pct(ann_v),
                     "夏普（樣本外）": f"{(ann_r - rf) / ann_v:.2f}", "最大回撤": pct(mdd)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if "in_sample_sharpe" in oos:
        st.caption(f"最大夏普組合在樣本內的夏普為 {oos['in_sample_sharpe']:.2f}，請對照上表的樣本外夏普：歷史最佳解不保證未來最佳。")

# ═════════════════════ 頁尾 ═════════════════════
st.divider()
st.caption("本作品為提供金融機構使用之服務原型，所有數字依歷史資料估計，不代表未來績效，亦不構成投資建議。"
           "實際上線須由具證券投資顧問資格之機構提供，並依自動化投資顧問服務（Robo-Advisor）相關規範辦理。")

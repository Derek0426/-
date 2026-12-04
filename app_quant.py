"""
全財富配置助理 — 量化引擎版前端（讀 quant_engine 的輸出）
執行：  streamlit run app_quant.py

資料來源：
  data/quant/{conservative,balanced,aggressive}.json  ← python -m quant_engine demo --out data/quant
  data/user_profile.json                               ← 虛構使用者跨機構資產負債
舊版前端 app.py 不受影響，仍讀 data/model_output.json。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.finance_profile import EMERGENCY_MONTHS, risk_score, summarize

# ───────────────────────── 設定 ─────────────────────────
APP_TITLE = "全財富配置助理"
APP_SUBTITLE = "整合你在每一家機構的資產與負債，用真實財務狀況算出最適配置"
DATA = Path(__file__).parent / "data"
QUANT = DATA / "quant"

FONT = "Noto Sans TC, Noto Sans CJK TC, PingFang TC, Microsoft JhengHei, Heiti TC, sans-serif"
C_CURRENT = "#9c9c9c"   # 目前配置（灰）
C_REC = "#257de0"       # 建議配置（藍）
C_BENCH = "#00b894"     # 等權基準（綠）
C_NONINV = "#c8c8c8"

ASSETS = ["SYN_EQUITY", "SYN_BOND", "SYN_GOLD", "SYN_REIT", "SYN_CREDIT", "CASH"]
NAMES = {"SYN_EQUITY": "股票", "SYN_BOND": "公債", "SYN_GOLD": "黃金",
         "SYN_REIT": "不動產 REITs", "SYN_CREDIT": "公司債", "CASH": "現金"}
COLORS = {"SYN_EQUITY": "#257de0", "SYN_BOND": "#00b894", "SYN_GOLD": "#f2a600",
          "SYN_REIT": "#ee7fac", "SYN_CREDIT": "#6a4ce2", "CASH": "#8c8c8c"}

# 使用者在各機構的持有 → 引擎的資產類別（示範用對應）
MAP_USER = {"TW_TECH": "SYN_EQUITY", "TW_EQ": "SYN_EQUITY", "US_EQ": "SYN_EQUITY",
            "GL_BOND": "SYN_BOND", "GOLD": "SYN_GOLD", "CASH": "CASH"}

PROFILES = {"conservative": "保守", "balanced": "平衡", "aggressive": "積極"}
LABEL_TO_PROFILE = {"保守型": "conservative", "穩健型": "balanced", "積極型": "aggressive"}
METHODS = {"mean_variance": "均值變異（本系統建議）", "min_variance": "最小變異",
           "risk_parity": "風險平價", "equal_weight": "平均分配"}

LOGO = Path(__file__).parent / "assets" / "icon.png"
LOGO_FULL = Path(__file__).parent / "logo_full.png"
st.set_page_config(page_title=APP_TITLE, page_icon=str(LOGO) if LOGO.exists() else "📊", layout="wide", initial_sidebar_state="collapsed")
if LOGO_FULL.exists() and LOGO.exists():
    st.logo(str(LOGO_FULL), icon_image=str(LOGO), size="large")   # 左上角 logo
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
  .block-container {{ padding-top: 2rem; max-width: 1400px; }}
</style>
""", unsafe_allow_html=True)
PLOT_CFG = {"displayModeBar": False}


def style(fig: go.Figure, height=480, legend=True) -> go.Figure:
    fig.update_layout(font=dict(family=FONT, size=17, color="#191919"), height=height, template="plotly_white",
                      margin=dict(l=10, r=10, t=40, b=10), hoverlabel=dict(font_size=16, font_family=FONT),
                      showlegend=legend, legend=dict(font=dict(size=16), orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_xaxes(gridcolor="#eeeeee", zeroline=False)
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def wan(x: float, digits=0) -> str:
    return f"NT$ {x / 1e4:,.{digits}f} 萬"


def pct(x: float, digits=1) -> str:
    return f"{x * 100:.{digits}f}%"


def chart(fig, height=470, legend=True):
    st.plotly_chart(style(fig, height, legend), width="stretch", config=PLOT_CFG, theme=None)


# ───────────────────────── 載入資料 ─────────────────────────
@st.cache_data
def load_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


try:
    user = load_json(str(DATA / "user_profile.json"))
    runs = {p: load_json(str(QUANT / f"{p}.json")) for p in PROFILES}
except FileNotFoundError as e:
    st.error(f"找不到資料檔：{e.filename}。請先執行 `python -m quant_engine demo --out data/quant`。")
    st.stop()

summary = summarize(user)
risk = risk_score(user, summary)

# 使用者目前配置（對應到引擎資產類別）
cur_amt = {a: 0.0 for a in ASSETS}
unmapped = []
for k, v in summary["holdings"].items():
    if k in MAP_USER:
        cur_amt[MAP_USER[k]] += v
    else:
        unmapped.append(k)
inv_total = sum(cur_amt.values())
cur_w = {a: cur_amt[a] / inv_total for a in ASSETS}

with st.sidebar:
    st.subheader("資料狀態")
    any_run = runs["balanced"]["allocation"]
    st.write("量化引擎：", any_run["data_label"])
    st.write("資料截至：", any_run["as_of"])
    st.write("求解器：", any_run["solver"]["algorithm"], "／", any_run["solver"]["status"])
    if unmapped:
        st.warning(f"使用者持有的 {unmapped} 沒有對應的資產類別，已排除。")
    if st.button("重新載入資料"):
        st.cache_data.clear()
        st.rerun()

# ───────────────────────── 標題 ─────────────────────────
st.title(APP_TITLE)
st.markdown(f"#### {APP_SUBTITLE}")
st.warning("目前畫面使用量化引擎的**模擬市場資料**（Synthetic Demo Data），數字用來展示方法，不代表真實市場。", icon="🧪")

# ═════════════════════ ① 整體財務狀況 ═════════════════════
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
        colors.append(COLORS.get(MAP_USER.get(a.get("asset_id")), C_NONINV))
        texts.append(f"{a['product']}<br>{wan(a['balance'])}")
    fig = go.Figure(go.Treemap(labels=labels, parents=parents, values=values, branchvalues="total",
                               text=texts, texttemplate="%{text}", textfont=dict(size=17),
                               marker=dict(colors=colors, line=dict(color="#ffffff", width=2)),
                               hovertemplate="%{label}<br>%{value:,.0f} 元<extra></extra>"))
    fig.update_layout(uniformtext=dict(minsize=12, mode="hide"))
    chart(fig, 420, legend=False)
with right:
    st.subheader("目前可投資資產的類別")
    hold = {a: v for a, v in cur_amt.items() if v > 0}
    fig = go.Figure(go.Pie(labels=[NAMES[a] for a in hold], values=list(hold.values()), hole=0.55,
                           marker=dict(colors=[COLORS[a] for a in hold], line=dict(color="#fff", width=2)),
                           textinfo="label+percent", textfont=dict(size=17), sort=False,
                           hovertemplate="%{label}<br>%{value:,.0f} 元（%{percent}）<extra></extra>"))
    chart(fig, 420, legend=False)

if cur_w["SYN_EQUITY"] > 0.6:
    st.error(f"**集中度警示**：分散在不同機構看不出來，但加總後股票類資產佔可投資金額 **{pct(cur_w['SYN_EQUITY'], 0)}**。", icon="⚠️")

with st.expander("各機構持有如何對應到資產類別（示範用）"):
    st.dataframe(pd.DataFrame([{"原本的持有": k, "對應類別": NAMES[v]} for k, v in MAP_USER.items()]),
                 hide_index=True, width="stretch")

# ═════════════════════ ② 風險評估 ═════════════════════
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
    chart(fig, 260, legend=False)

default_profile = LABEL_TO_PROFILE.get(risk["label"], "balanced")
keys = list(PROFILES)
profile = st.radio("想更保守或更積極？切換看看配置怎麼變（預設為系統估計）", keys, index=keys.index(default_profile),
                   format_func=lambda p: PROFILES[p] + ("（系統建議）" if p == default_profile else ""), horizontal=True)

run = runs[profile]
alloc = run["allocation"]
asm = alloc["assumptions"]
st.caption(f"**{PROFILES[profile]}型**的限制：現金至少 {pct(asm['min_cash'], 0)}、單一資產最多 {pct(asm['max_weight'], 0)}、"
           f"年化波動上限 {pct(asm['target_vol'], 0)}、報酬偏好 λ = {asm['risk_preference']}")

# 目前配置的報酬與風險：直接用引擎自己的共變異數（Ledoit-Wolf）計算，跟建議組合同一套標準
risky = [a for a in ASSETS if a != "CASH"]
mu_vec = np.array([alloc["assets"][a]["expected_return"] for a in risky])


@st.cache_data
def engine_risk(weights: tuple) -> dict:
    from quant_engine.alpha import Research
    from quant_engine.risk import risk_report
    from quant_engine.service import market
    prices, _ = market()
    r = Research(prices[risky])
    t = len(r.p) - 1
    cov, diag = r.covariance(t)
    return risk_report(risky, np.array(weights), cov, r.returns.iloc[-diag["daily_observations"]:].to_numpy())


cur_risk = engine_risk(tuple(cur_w[a] for a in ASSETS))
cur_ret = float(np.array([cur_w[a] for a in risky]) @ mu_vec)
cur_vol = cur_risk["annual_volatility"]
rec_w = alloc["weights"]
rec_ret, rec_vol = alloc["expected_horizon_return"], alloc["risk"]["annual_volatility"]
bench = alloc["benchmark"]
horizon = asm["horizon_sessions"]
tag = f'<span class="est-tag">模型估計（資料截至 {alloc["as_of"]}，模擬資料）</span>'

# ═════════════════════ ③ 效率前緣 ═════════════════════
st.header("③ 效率前緣：你現在的位置 vs. 建議組合")
st.markdown(f"每一點代表一種配置；越往左上越好（風險低、報酬高）。縱軸是未來 {horizon} 個交易日（約一個月）的預期報酬。{tag}",
            unsafe_allow_html=True)
fr = sorted(alloc["frontier"], key=lambda p: p["annual_volatility"])
fig = go.Figure()
fig.add_trace(go.Scatter(x=[p["annual_volatility"] for p in fr], y=[p["expected_horizon_return"] for p in fr],
                         mode="lines+markers", name="效率前緣", line=dict(color="#bbbbbb", width=3),
                         marker=dict(size=7, color="#bbbbbb"),
                         hovertemplate="波動 %{x:.1%}<br>預期報酬 %{y:.2%}<extra>效率前緣</extra>"))
for p, lab in PROFILES.items():
    if p == profile:
        continue
    a2 = runs[p]["allocation"]
    fig.add_trace(go.Scatter(x=[a2["risk"]["annual_volatility"]], y=[a2["expected_horizon_return"]], mode="markers+text",
                             name=f"{lab}型", text=[f"{lab}型"], textposition="bottom center",
                             marker=dict(size=13, color="#ffffff", line=dict(color=C_REC, width=2)), showlegend=False,
                             hovertemplate=f"{lab}型<br>波動 %{{x:.1%}}<br>預期報酬 %{{y:.2%}}<extra></extra>"))
fig.add_trace(go.Scatter(x=[bench["annual_volatility"]], y=[bench["expected_horizon_return"]], mode="markers",
                         name="平均分配", marker=dict(size=16, color=C_BENCH, symbol="diamond"),
                         hovertemplate="平均分配<br>波動 %{x:.1%}<br>預期報酬 %{y:.2%}<extra></extra>"))
fig.add_trace(go.Scatter(x=[cur_vol], y=[cur_ret], mode="markers", name="你目前的配置",
                         marker=dict(size=20, color=C_CURRENT, line=dict(color="#555", width=1)),
                         hovertemplate="目前<br>波動 %{x:.1%}<br>預期報酬 %{y:.2%}<extra></extra>"))
fig.add_trace(go.Scatter(x=[rec_vol], y=[rec_ret], mode="markers", name=f"建議（{PROFILES[profile]}型）",
                         marker=dict(size=22, color=C_REC, symbol="star"),
                         hovertemplate="建議<br>波動 %{x:.1%}<br>預期報酬 %{y:.2%}<extra></extra>"))
fig.update_xaxes(title="年化波動（越左越穩）", tickformat=".0%")
fig.update_yaxes(title=f"{horizon} 日預期報酬", tickformat=".1%")
chart(fig, 560)

k = st.columns(3)
k[0].metric(f"{horizon} 日預期報酬", pct(rec_ret, 2), f"{(rec_ret - cur_ret) * 100:+.2f} 個百分點（相較目前）")
k[1].metric("年化波動", pct(rec_vol), f"{(rec_vol - cur_vol) * 100:+.1f} 個百分點（相較目前）", delta_color="inverse")
k[2].metric("集中度（HHI，越低越分散）", f"{alloc['risk']['concentration_hhi']:.2f}")

# ═════════════════════ ④ 建議怎麼調整 ═════════════════════
st.header("④ 建議怎麼調整")
st.markdown(tag, unsafe_allow_html=True)
fig = go.Figure()
fig.add_trace(go.Bar(x=[NAMES[a] for a in ASSETS], y=[cur_w[a] for a in ASSETS], name="目前", marker_color=C_CURRENT,
                     text=[pct(cur_w[a], 0) for a in ASSETS], textposition="outside"))
fig.add_trace(go.Bar(x=[NAMES[a] for a in ASSETS], y=[rec_w.get(a, 0) for a in ASSETS], name="建議", marker_color=C_REC,
                     text=[pct(rec_w.get(a, 0), 0) for a in ASSETS], textposition="outside"))
fig.update_yaxes(tickformat=".0%", range=[0, max(max(cur_w.values()), max(rec_w.values())) * 1.2])
fig.update_layout(barmode="group", bargap=0.25)
chart(fig, 470)

inv = summary["investable"]
moves = sorted(((rec_w.get(a, 0) - cur_w[a], a) for a in ASSETS), key=lambda x: x[0])
c1, c2 = st.columns(2)
with c1:
    st.subheader("減碼")
    for d, a in moves:
        if d < -0.01:
            st.markdown(f"- **{NAMES[a]}**：{pct(cur_w[a], 0)} → {pct(rec_w.get(a, 0), 0)}（約 {wan(-d * inv)}）")
with c2:
    st.subheader("加碼")
    for d, a in reversed(moves):
        if d > 0.01:
            st.markdown(f"- **{NAMES[a]}**：{pct(cur_w[a], 0)} → {pct(rec_w.get(a, 0), 0)}（約 {wan(d * inv)}）")

st.subheader("💬 為什麼這樣配？")
att = alloc["attribution"]
lines = []
if cur_w["SYN_EQUITY"] > 0.5:
    lines.append(f"**為什麼要調？** 把各機構帳戶加總後，股票類資產佔可投資資產 **{pct(cur_w['SYN_EQUITY'], 0)}**，"
                 f"漲跌幾乎綁在同一個方向上。")
caps = "、".join(NAMES[a] for a in att.get("at_asset_cap", []))
if caps:
    lines.append(f"**主要放在哪？** 模型對 **{caps}** 的評分較高，已放到{PROFILES[profile]}型允許的上限 {pct(asm['max_weight'], 0)}。")
if att.get("at_cash_floor"):
    lines.append(f"**現金留多少？** 保留規定的最低現金 {pct(asm['min_cash'], 0)}，其餘全部投入。")
if att.get("largest_risk_source"):
    lines.append(f"**風險從哪來？** 建議組合中最大的風險來源是 **{NAMES[att['largest_risk_source']]}**，"
                 f"佔整體波動的 {pct(alloc['risk']['risk_contribution'][att['largest_risk_source']], 0)}。")
lines.append(f"**為什麼是{PROFILES[profile]}型？** 系統以問卷為基礎，再用你的實際財務狀況（預備金、負債、投資年限、收入穩定度）"
             f"交叉判斷你是 **{risk['label']}**（{risk['score']:.0f} 分），並已先保留 {wan(summary['reserve'])} 緊急預備金不投入市場。")
st.markdown("\n\n".join(lines))
st.caption("所有預期報酬與波動皆為模型估計（模擬資料），不代表未來績效。此為示範原型，不構成投資建議。")

with st.expander("模型給每個資產的訊號分數（-1 到 1，越高越看好）"):
    groups = {"momentum": "動能", "volatility": "低波動", "mean_reversion": "反轉", "trend": "趨勢", "risk_adjusted": "風險調整動能"}
    rows = []
    for a in risky:
        x = alloc["assets"][a]
        row = {"資產": NAMES[a], "綜合分數": round(x["score"], 2)}
        row.update({groups.get(g, g): round(v, 2) for g, v in x["signals"].items()})
        row[f"{horizon} 日預期報酬"] = pct(x["expected_return"], 2)
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ═════════════════════ ⑤ 風險與壓力測試 ═════════════════════
st.header("⑤ 壓力測試：如果市場變差")
sc = alloc["risk"]["scenarios"]
sc_names = {"normal": "一般市況", "high_volatility": "高波動（波動 ×1.75）", "rising_correlation": "資產同漲同跌（相關性升高）"}
c1, c2 = st.columns([3, 2])
with c1:
    st.subheader("單日可能損失（最壞 5% 的日子平均）")
    xs = [sc_names.get(k, k) for k in sc]
    ys = [v["estimated_loss"] * inv for v in sc.values()]
    fig = go.Figure(go.Bar(x=xs, y=ys, marker_color=["#9ec5f0", "#ec4647", "#f47230"][:len(xs)],
                           text=[f"{wan(y, 1)}（{pct(v['estimated_loss'], 2)}）" for y, v in zip(ys, sc.values())],
                           textposition="outside", hovertemplate="%{x}<br>%{y:,.0f} 元<extra></extra>"))
    fig.update_yaxes(title="可能損失（元）", range=[0, max(ys) * 1.3])
    chart(fig, 420, legend=False)
with c2:
    st.subheader("風險來自哪些資產")
    rc = {a: v for a, v in alloc["risk"]["risk_contribution"].items() if v > 0.001}
    fig = go.Figure(go.Pie(labels=[NAMES[a] for a in rc], values=list(rc.values()), hole=0.55,
                           marker=dict(colors=[COLORS[a] for a in rc], line=dict(color="#fff", width=2)),
                           textinfo="label+percent", textfont=dict(size=17), sort=False))
    chart(fig, 420, legend=False)
st.caption(f"依建議配置、可投資金額 {wan(inv)} 計算。{alloc['risk']['scenario_measure']}：這是模型情境下的估計，不是最壞損失。")

# ═════════════════════ 附錄：回測 ═════════════════════
st.header("附錄：回測（模型誠實度）")
bt = run["backtest"]
st.markdown(f"用 **{bt['split_date']} 以前**的資料調整方法（樣本內），之後的資料完全沒看過（樣本外）。"
            f"每 {bt['rebalance_sessions']} 個交易日調整一次，含 {bt['fee_bps']:.0f} bps 手續費。{tag}", unsafe_allow_html=True)
fig = go.Figure()
mcolors = {"mean_variance": C_REC, "min_variance": "#00b894", "risk_parity": "#f2a600", "equal_weight": C_CURRENT}
for mk, ml in METHODS.items():
    curve = bt["strategies"][mk]["out_of_sample"]["curve"]
    fig.add_trace(go.Scatter(x=[p["date"] for p in curve], y=[p["equity"] for p in curve], mode="lines", name=ml,
                             line=dict(color=mcolors[mk], width=4 if mk == "mean_variance" else 2)))
fig.update_yaxes(title="淨值（起點 = 1）")
chart(fig, 440)

rows = []
for mk, ml in METHODS.items():
    s = bt["strategies"][mk]
    i, o = s["in_sample"]["metrics"], s["out_of_sample"]["metrics"]
    rows.append({"方法": ml, "樣本內 年化報酬": pct(i["annual_return"]), "樣本外 年化報酬": pct(o["annual_return"]),
                 "樣本內 夏普": f"{i['sharpe']:.2f}" if i["sharpe"] is not None else "—",
                 "樣本外 夏普": f"{o['sharpe']:.2f}" if o["sharpe"] is not None else "—",
                 "樣本外 最大回撤": pct(o["max_drawdown"])})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("樣本內表現好、樣本外變差是正常現象，代表歷史績效不能直接當成未來預期；我們把兩段都攤開給使用者看。")

st.divider()
st.caption("本作品為提供金融機構使用的服務原型；實際上線需由具投顧資格的機構，依自動化投資顧問相關規範辦理。")

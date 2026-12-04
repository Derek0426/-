"""Gold–Nasdaq demo product page."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.fund_demo import ALLOCATIONS, SEATS, DemoTerms, simulate, synthetic_feed


NAMES = {"BALANCED_5050": "黃金／納指 50／50", "SHARPE_MAX": "V2 Sharpe 優先配置",
         "EQUAL_10": "十席各 10%", "FIVE_EACH_CASH50": "十席各 5%＋50% 現金"}
PALETTE = ("#107565", "#be772b", "#536b9a", "#887490")


@st.cache_resource
def feed():
    return synthetic_feed()


@st.cache_data
def replay(weights, terms, pressure):
    return simulate(feed(), weights, terms, pressure)


st.set_page_config(page_title="黃金納指十策略組合", page_icon="▦", layout="wide")
st.title("黃金 × 納指十策略組合")
st.caption("三年基金產品原型 · 合成報價與訂單 · 共用資金與保證金")
st.page_link("pages/03_自訂投組回測.py", label="返回自訂投組計算器")

candidate = st.selectbox("組合", tuple(ALLOCATIONS), format_func=NAMES.__getitem__)
left, right = st.columns([1, 2])
with left:
    starting = st.number_input("模擬初始資金（USD）", 1_000, 5_000_000, 100_000, step=1_000)
    risk = st.slider("每席單次停損預算（占該席資金 %）", .05, 3., .50, .05)
    volume_enabled = st.checkbox("ADH 成交量濾網", value=True)
with right:
    st.write("每張單從該席資金計算停損預算，再按報價、合約單位和手數步長取整。所有掛單和持倉使用同一份可用保證金。")
    st.caption("展示限額採 UTC 前一交易日結束時的權益計算 5% 日損，總損以初始資金為基準計算 10%。這些是 Demo 參數。")
    st.caption("ADH 量能切換為 OFF 時退出整籃並取消未成交掛單，持倉本身沒有時間出場。關閉濾網後，ADH 可以保留隔夜部位。")

weights = ALLOCATIONS[candidate]
use_custom = st.checkbox("自訂十席資金權重（每格 5 個百分點）")
if use_custom:
    columns = st.columns(5)
    weights = tuple(columns[i % 5].number_input(seat, 0, 100, weight, 5, key=f"fund_{candidate}_{i}")
                    for i, (seat, weight) in enumerate(zip(SEATS, weights)))
if sum(weights) > 100 or any(x % 5 for x in weights):
    st.warning("請以 5 個百分點配置，十席權重合計不得超過 100%。")
    st.stop()

terms = DemoTerms(float(starting), risk, volume_enabled=volume_enabled)
normal = replay(weights, terms, False)
stress = replay(weights, terms, True)

hero = st.columns(4)
hero[0].metric("黃金資金", f"{sum(weights[:5])}%")
hero[1].metric("納指資金", f"{sum(weights[5:])}%")
hero[2].metric("現金", f"{100 - sum(weights)}%")
hero[3].metric("壓力成本下的分鐘最大回撤", f"{stress['max_drawdown']:.2%}")

fig = go.Figure()
for name, result, line in (("原生展示成本", normal, "solid"), ("壓力成本", stress, "dash")):
    daily = result["daily"]
    fig.add_scatter(x=daily.index, y=daily.where(daily > 0), name=name, mode="lines",
                    line={"color":PALETTE[0 if line == "solid" else 1],"dash":line,"width":2.5})
    stopped = result["total_limit_time"]
    if stopped is not None:
        fig.add_scatter(x=[stopped], y=[result["minute"].loc[stopped]], mode="markers",
                        name=f"{name}停止交易", marker={"symbol":"x","size":10,
                                                     "color":PALETTE[0 if line == "solid" else 1]})
fig.update_layout(yaxis_type="log", yaxis_title="權益（USD，Log Y）", hovermode="x unified",
                  height=430, margin={"l":5,"r":10,"t":12,"b":12}, legend={"orientation":"h","y":1.08})
st.plotly_chart(fig, use_container_width=True)
first, last = normal["daily"].index[[0, -1]]
st.caption(f"三年觀察期 {first:%Y-%m-%d} 至 {last:%Y-%m-%d}（UTC） · {normal['sessions']} 個合成交易日，每日 90 個分鐘報價。"
           "觸及總損線即平倉，剩餘日期保留現金。Sharpe 與 Calmar 皆以完整觀察期計算。")

def summary_row(label, result):
    return {"成本":label, "Sharpe":result["sharpe"], "Calmar":result["calmar"],
            "總報酬":result["total_return"], "分鐘最大回撤":result["max_drawdown"],
            "觸及日損的日數":result["counts"]["daily_limit_days"], "觸及總損次數":result["counts"]["total_limit_count"],
            "停單日期":result["total_limit_time"].strftime("%Y-%m-%d") if result["total_limit_time"] is not None else "—"}


st.dataframe(pd.DataFrame([summary_row("原生展示", normal), summary_row("壓力", stress)]), hide_index=True,
             use_container_width=True, column_config={k:st.column_config.NumberColumn(format="percent")
                                                       for k in ("總報酬", "分鐘最大回撤")})

with st.expander("策略權重、下單風險與淨貢獻"):
    st.dataframe(pd.DataFrame([
        {"策略席位":seat, "資金權重":weight / 100, "起始停損預算／單（USD）":starting * weight / 100 * risk / 100 / (2 if i == 0 else 1),
         "原生淨貢獻（USD）":normal["contribution"][seat], "壓力淨貢獻（USD）":stress["contribution"][seat]}
        for i,(seat,weight) in enumerate(zip(SEATS, weights))
    ]), hide_index=True, use_container_width=True,
    column_config={"資金權重":st.column_config.NumberColumn(format="percent")})
    st.caption("ADH 兩腿分用同席預算。淨貢獻含已實現現金流與期末浮動損益。")

with st.expander("模擬執行與限額"):
    reasons = {"small_order":"低於最小下單量", "insufficient_margin":"保證金不足",
               "limit_no_fill":"限價單完全未成交", "partial_fill":"曾部分成交的訂單"}
    st.dataframe(pd.DataFrame([{"事件":label, "原生展示":normal["counts"][key], "壓力":stress["counts"][key]}
                              for key,label in reasons.items()]), hide_index=True, use_container_width=True)
    st.caption(f"壓力情境期末持倉 {len(stress['open_positions'])} 筆，掛單 {len(stress['pending_orders'])} 筆。拒單可能同時發生在送單與成交檢查。")
    st.download_button("下載壓力情境訂單與現金帳本", stress["ledger"].to_csv(index=False).encode("utf-8-sig"),
                       "synthetic_fund_execution.csv", "text/csv")

if st.checkbox("比較四種固定配置"):
    rows = []
    for name, allocation in ALLOCATIONS.items():
        for pressure in (False, True):
            row = summary_row("壓力" if pressure else "原生展示", replay(allocation, terms, pressure))
            rows.append({"組合":NAMES[name], **row})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
                 column_config={k:st.column_config.NumberColumn(format="percent") for k in ("總報酬", "分鐘最大回撤")})

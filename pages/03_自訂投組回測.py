import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.portfolio_lab import DEFAULT_WEIGHTS, PRODUCTS, RF, SOURCE, compare_leverage, synthetic_prices


st.set_page_config(page_title="自訂投組回測", page_icon="📈", layout="wide")
st.title("自訂投組回測")
st.page_link("pages/04_黃金納指十策略組合.py", label="查看黃金 × 納指十策略組合")
st.caption("選擇產品、填入資金權重，比較同一組配置在 1–5 倍槓桿下的三年表現。")
st.info(f"{SOURCE} · 清單使用合成價格、按工作日模擬各類產品。")

selected = st.multiselect("投資產品", list(PRODUCTS), default=list(DEFAULT_WEIGHTS),
                          format_func=PRODUCTS.__getitem__, placeholder="選擇要加入投組的產品")
columns = st.columns(min(3, max(1, len(selected))))
weights = {}
for i, asset in enumerate(selected):
    weights[asset] = columns[i % len(columns)].number_input(
        f"{PRODUCTS[asset]}權重（%）", min_value=0., max_value=100.,
        value=float(100 * DEFAULT_WEIGHTS.get(asset, 0.)),
        step=1., format="%.2f", key=f"weight_{asset}",
    ) / 100

total = 100 * sum(weights.values())
st.caption(f"目前權重合計 {total:.2f}%")

with st.expander("融資與交易成本"):
    left, right = st.columns(2)
    funding = left.number_input("借款年利率（%）", 0., 100., 5., .25, format="%.2f") / 100
    fee = right.number_input("單邊交易費（bps）", 0., 100., 5., 1., format="%.1f")
    st.caption(f"現金及 Sharpe 基準使用年利率 {RF:.1%}。借款成本只收超過自有本金的部分，交易費按實際買賣金額計入。")

if not selected or abs(total - 100) > .0100001:
    st.warning("請至少選一項產品，並讓權重合計為 100%。")
    st.stop()

if abs(total - 100) > 1e-6:
    st.caption("小數四捨五入誤差已按比例調整至 100%。")

try:
    result = compare_leverage(synthetic_prices(), weights, funding_rate=funding, fee_bps=fee)
except ValueError as error:
    st.error(str(error))
    st.stop()

start, end = result[0].nav.index[[0, -1]]
st.subheader("三年績效")
st.caption(f"{start:%Y-%m-%d} 至 {end:%Y-%m-%d} · 每日收盤調回目標配置 · 借款年利率 {funding:.2%} · 單邊交易費 {fee:g} bps")

table = pd.DataFrame([{
    "總槓桿": f"{item.leverage}×",
    "風險資產曝險": item.risky_exposure,
    "累積報酬": item.total_return,
    "年化報酬": item.annual_return,
    "年化波動": item.volatility,
    "Sharpe": item.sharpe,
    "Calmar": item.calmar,
    "最大回撤": item.max_drawdown,
    "狀態": f"淨值歸零 {item.liquidation_date:%Y-%m-%d}" if item.liquidation_date is not None else "完成",
} for item in result])

ratio_columns = {name: st.column_config.NumberColumn(format="%.2f") for name in ("Sharpe", "Calmar")}
pct_columns = {name: st.column_config.NumberColumn(format="percent")
               for name in ("風險資產曝險", "累積報酬", "年化報酬", "年化波動", "最大回撤")}
st.dataframe(table, hide_index=True, use_container_width=True, column_config={**ratio_columns, **pct_columns})

nav_tab, drawdown_tab = st.tabs(["累積淨值", "回撤"])
colors = ["#257de0", "#00876c", "#ca8b20", "#9357c0", "#d24854"]
for target, column, axis in ((nav_tab, "nav", "淨值（起始 = 1）"), (drawdown_tab, "drawdown", "回撤")):
    with target:
        figure = go.Figure()
        for item, color in zip(result, colors):
            series = getattr(item, column)
            figure.add_trace(go.Scatter(x=series.index, y=series.to_numpy(), name=f"{item.leverage}×",
                                        mode="lines", line=dict(color=color, width=2)))
        figure.update_layout(hovermode="x unified", height=380, margin=dict(l=8, r=8, t=10, b=12),
                             legend=dict(orientation="h", y=1.03), yaxis_title=axis)
        if column == "drawdown":
            figure.update_yaxes(tickformat=".0%")
        st.plotly_chart(figure, use_container_width=True, key=f"portfolio_lab_{column}")

with st.expander("績效與槓桿怎麼算"):
    st.markdown(
        "**Sharpe** 按日超額報酬的均值與標準差年化。**Calmar** 是三年複合報酬年化後除以最大回撤的絕對值。"
        "同一組自選權重用在全部槓桿。若配置現金，表格會另外顯示股票、債券等風險資產的實際曝險。"
        "例如 2 倍總槓桿、配置 25% 現金時，風險資產曝險為本金的 150%。"
    )
    st.markdown(
        "模擬在交易日收盤調倉，含進場交易費，期末按市價估值。"
        "融資利率與費率可調。淨值歸零後終止持倉並將 Sharpe 留白。"
        "各券商的維持率、盤中追繳及強制平倉條件未納入。"
    )

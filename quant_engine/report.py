"""Standalone offline research report and exact tabular exports."""
import csv
import html
import json
from pathlib import Path

from .api import app,demo
from .contracts import DemoResponse
from .portfolio import PRESETS

COLORS=["#0072b2","#d55e00","#00866b","#8056a2","#909000","#555"]
LABELS={"equal_weight":"Equal Weight","min_variance":"Min Variance","risk_parity":"Risk Parity",
        "mean_variance":"Mean Variance"}
METRICS=["annual_return","volatility","sharpe","sortino","max_drawdown","turnover"]


def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")


def chart(title,series,dates,step=False):
    width,height=850,180
    left,right,top,bottom=85,825,17,146
    low=min(min(v) for v in series.values())
    high=max(max(v) for v in series.values())
    margin=max((high-low)*.05,.0001)
    low,high=low-margin,high+margin
    y=lambda v:bottom-(v-low)/(high-low)*(bottom-top)
    lines=[]
    for i in range(4):
        value=low+i*(high-low)/3
        pos=y(value)
        lines.append(f'<path d="M{left},{pos:.2f} H{right}" stroke="#ddd"/><text x="4" y="{pos+4:.2f}">{value:.3f}</text>')
    legend=[]
    for i,(name,values) in enumerate(series.items()):
        color=COLORS[i%len(COLORS)]
        points=[]
        for j,val in enumerate(values):
            x=left+(right-left)*j/max(1,len(values)-1)
            if step and j:
                points.append(f'{x:.2f},{y(values[j-1]):.2f}')
            points.append(f'{x:.2f},{y(val):.2f}')
        coords=" ".join(points)
        lines.append(f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{coords}"/>')
        legend.append(f'<span style="color:{color}">■ {html.escape(name)}</span>')
    lines.append(f'<text x="{left}" y="172">{dates[0]}</text><text text-anchor="end" x="{right}" y="172">{dates[-1]}</text>')
    return f'<h3>{html.escape(title)}</h3><div>{" &nbsp; ".join(legend)}</div><svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">{"".join(lines)}</svg>'


def export(out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    dump(out/"openapi.json",app.openapi())
    table=[]
    sections=[]
    for profile in PRESETS:
        obj=DemoResponse.model_validate(demo(profile)).model_dump(mode="json",exclude_unset=True)
        dump(out/(profile+".json"),obj)
        bt=obj["backtest"]
        sections.append(f'<h2>{profile.title()}</h2><p>OOS begins {bt["split_date"]}. Forecast horizon {bt["horizon_sessions"]} sessions. Cost {bt["fee_bps"]} bps.</p>')
        current=obj["allocation"]
        sections.append(f'<h3>Mean-variance allocation at {current["as_of"]}</h3><table><tr><th>Asset</th><th>Weight</th><th>Active vs equal</th><th>Horizon estimate</th><th>Historical OOF RMSE</th><th>Risk share</th></tr>')
        for asset,weight in current["weights"].items():
            estimate=current["assets"].get(asset)
            active=current["benchmark"]["active_weights"][asset]
            expected=f'{estimate["expected_return"]:.2%}' if estimate else "0.00%"
            rmse=f'{estimate["oof_rmse"]:.2%}' if estimate and estimate["oof_rmse"] is not None else "—"
            share=current["risk"]["risk_contribution"].get(asset,0.)
            sections.append(f'<tr><th>{html.escape(asset)}</th><td>{weight:.2%}</td><td>{active:+.2%}</td><td>{expected}</td><td>{rmse}</td><td>{share:.2%}</td></tr>')
        sections.append('</table><h3>One-session 95% expected shortfall</h3><table><tr><th>Scenario</th><th>Estimated loss</th><th>Largest risk source</th></tr>')
        for name,scenario in current["risk"]["scenarios"].items():
            sections.append(f'<tr><th>{name.replace("_"," ").title()}</th><td>{scenario["estimated_loss"]:.2%}</td><td>{scenario["largest_risk_source"] or "Cash"}</td></tr>')
        sections.append('</table>')
        for group in ("in_sample","out_of_sample"):
            segments={LABELS[k]:v[group] for k,v in bt["strategies"].items()}
            rows=[]
            for method,segment in segments.items():
                metrics=segment["metrics"]
                table.append(dict(profile=profile,segment=group,method=method,**{k:metrics[k] for k in METRICS}))
            for k in METRICS:
                values=[s["metrics"][k] for s in segments.values()]
                items=[("—" if v is None else (f'{v:.2f}' if k in ("sharpe","sortino") else f'{v:.2%}')) for v in values]
                rows.append(f'<tr><th>{k.replace("_"," ").title()}</th>'+''.join(f'<td>{v}</td>' for v in items)+'</tr>')
            columns=["Metric",*segments]
            sections.append(f'<h3>{group.replace("_"," ").title()}</h3><table><tr>'+''.join(f'<th>{k}</th>' for k in columns)+'</tr>'+''.join(rows)+'</table>')
            dates=[v["date"] for v in next(iter(segments.values()))["curve"]]
            for key,label in (("equity","Net asset value (base 1)"),("drawdown","Drawdown (fraction)")):
                series={m:[p[key] for p in s["curve"]] for m,s in segments.items()}
                sections.append(chart(label,series,dates))
        for method,segment in bt["strategies"].items():
            trades=segment["rebalances"]
            series={a:[v["weights"][a] for v in trades] for a in trades[0]["weights"]}
            sections.append(chart(LABELS[method]+" | post-fill weights",series,[v["execution_date"] for v in trades],True))
    with (out/"performance.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    with (out/"performance-matrix.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.writer(f)
        writer.writerow(["profile","segment","Metric",*LABELS.values()])
        for profile in PRESETS:
            for group in ("in_sample","out_of_sample"):
                selected=[row for row in table if row["profile"]==profile and row["segment"]==group]
                for metric in METRICS:
                    writer.writerow([profile,group,metric,*[row[metric] for row in selected]])
    header="""<!doctype html><html lang="en"><meta charset="utf-8"><title>Portfolio research | Synthetic Demo Data</title>
<style>body{font:15px system-ui,sans-serif;max-width:960px;margin:36px auto;padding:0 16px;color:#183243}h2{margin-top:48px;border-top:2px solid #183243;padding-top:20px}table{border-collapse:collapse}th,td{text-align:right;padding:6px 10px;border-bottom:1px solid #ddd}th:first-child{text-align:left}svg{width:100%;height:auto;font:12px system-ui}p{max-width:75ch}</style>
<h1>Quantitative Portfolio Intelligence Engine</h1><p><b>Synthetic Demo Data.</b> Five simulated asset series. Returns and risk estimates apply only to this simulation. Both segments use walk-forward forecasts. NAV restarts at 1 per segment and carries portfolio holdings across the split. Weight charts show allocations at rebalance executions. Turnover is cumulative one-way traded notional.</p>"""
    (out/"report.html").write_text(header+"".join(sections)+"</html>",encoding="utf-8")
    return out

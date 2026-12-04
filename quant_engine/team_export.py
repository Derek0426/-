"""Export the Quant Engine to the Streamlit team's CONTRACT.md format.

Run from the team repository: python -m quant_engine.team_export
"""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from core.contract import validate
from core.portfolio_math import efficient_frontier, max_sharpe, max_utility, port_stats
from mock_data import ASSETS, CAP, CORR, RF
from .alpha import Research


ROOT = Path(__file__).resolve().parents[1]
SEED = 731904
HORIZON = 21
FEE_BPS = 5
RISKY = [row for row in ASSETS if row[0] != "CASH"]
IDS = [row[0] for row in RISKY] + ["CASH"]


def synthetic_prices():
    """Simulate separate risky price series using the team's demo assumptions."""
    index = pd.bdate_range("2015-01-01", "2024-12-31")
    vol = np.array([row[4] for row in RISKY])
    drift = np.array([row[3] for row in RISKY])
    positions = [ASSETS.index(row) for row in RISKY]
    cov = np.outer(vol, vol) * CORR[np.ix_(positions, positions)]
    rng = np.random.default_rng(SEED)
    shocks = rng.standard_normal((len(index) - 1, len(vol))) @ np.linalg.cholesky(cov / 252).T
    increments = shocks + (drift - .5 * vol ** 2) / 252
    levels = 100 * np.exp(np.vstack([np.zeros(len(vol)), increments]).cumsum(axis=0))
    return pd.DataFrame(levels, index=index, columns=IDS[:-1])


def estimates(research, t):
    forecast, fit = research.forecast(t)
    daily_cov, diagnostic = research.covariance(t)
    # The UI consumes annual arithmetic means and annual covariance throughout.
    return forecast * (252 / HORIZON), daily_cov * 252, fit, diagnostic


def held_out(prices, research):
    # Decide on the penultimate training close, fill on the final training close.
    fill = prices.index.get_indexer([pd.Timestamp("2021-12-31")])[0]
    if fill < 2 or fill >= len(prices) - 1:
        raise ValueError("The train/test boundary is missing from the synthetic series.")
    train_mu, train_cov, fit, _ = estimates(research, fill - 1)
    optimum = max_sharpe(train_mu, train_cov, RF, CAP)
    stock_bond = dict(TW_EQ=.3, US_EQ=.3, GL_BOND=.4)
    portfolios = {
        "訓練期最大夏普": optimum,
        "60/40 股債": np.array([stock_bond.get(k, 0.) for k in IDS[:-1]]),
        "風險資產等權重": np.full(len(optimum), 1 / len(optimum)),
    }
    relative = prices.iloc[fill:] / prices.iloc[fill]
    dates = relative.groupby(relative.index.to_period("M")).tail(1).index
    curves = {}
    for name, weights in portfolios.items():
        # Frozen holdings drift after purchase. Starting NAV precedes the entry fee.
        nav = relative.loc[dates].to_numpy() @ weights * (1 - FEE_BPS / 10000)
        nav[0] = 1.
        curves[name] = nav.tolist()
    return dict(train_period=f"{prices.index[0]:%Y-%m} ~ {prices.index[fill]:%Y-%m}",
                test_period=f"{dates[1]:%Y-%m} ~ {dates[-1]:%Y-%m}",
                dates=dates.strftime("%Y-%m").tolist(), series=curves,
                signal_date=research.date(fill-1), fill_date=research.date(fill),
                last_train_label_end=fit["last_train_label_end"], entry_fee_bps=FEE_BPS,
                sampling="Month-end NAV; fixed holdings after entry.")


def build_model(prices):
    if list(prices.columns) != IDS[:-1]:
        raise ValueError("The five required synthetic asset IDs must match the team contract.")
    research = Research(prices, HORIZON)
    mu, cov, fit, diag = estimates(research, len(prices) - 1)
    full_mu = np.r_[mu, RF]
    full_cov = np.zeros((len(IDS), len(IDS)))
    full_cov[:-1, :-1] = cov
    vol = np.sqrt(np.diag(full_cov))
    corr = np.eye(len(IDS))
    corr[:-1, :-1] = cov / np.outer(vol[:-1], vol[:-1])
    rows = {row[0]: row for row in ASSETS}
    assets = [dict(id=k, name=rows[k][1], category=rows[k][2],
                   exp_return=float(full_mu[i]), volatility=float(vol[i])) for i, k in enumerate(IDS)]

    def portfolio(weights):
        if (not np.isfinite(weights).all() or abs(weights.sum()-1) > 1e-7
                or weights.min() < -1e-8 or weights.max() > CAP+1e-7):
            raise ValueError("Optimizer returned weights outside the team contract.")
        return dict(weights=dict(zip(IDS, weights.tolist())), **port_stats(weights, full_mu, full_cov, RF))

    maximum = portfolio(np.r_[max_sharpe(mu, cov, RF, CAP), 0.])
    utility = [dict(risk_aversion=float(lam), **portfolio(max_utility(full_mu, full_cov, lam, CAP)))
               for lam in np.arange(1., 12.01, .5)]
    frontier = efficient_frontier(full_mu, full_cov, CAP, 40)
    data = dict(meta=dict(is_mock=True, data_label="Synthetic Demo Data", seed=SEED,
                          data_start=research.date(0), data_end=research.date(len(prices)-1),
                          frequency="daily", risk_free_rate=RF, max_weight=CAP,
                          model="Quant Engine: pooled Ridge + Ledoit-Wolf",
                          horizon_sessions=HORIZON, annualization="Arithmetic forecast x 252/21",
                          cash_assumption="Constant risk-free return, zero volatility",
                          forecast_fit=fit, covariance=diag),
                assets=assets, correlation=corr.tolist(), frontier=frontier,
                max_sharpe=maximum, utility_portfolios=utility, out_of_sample=held_out(prices, research))
    errors, warnings = validate(data)
    if errors or warnings:
        raise ValueError("Team contract: " + " / ".join(errors + warnings))
    return data


def export(root=ROOT):
    directory = Path(root) / "data"
    data = build_model(synthetic_prices())
    profile = json.loads((directory / "user_profile.json").read_text(encoding="utf-8"))
    scenarios = json.loads((directory / "scenarios.json").read_text(encoding="utf-8"))
    referenced = {a["asset_id"] for a in profile["accounts"] if a.get("asset_id")}
    for scenario in scenarios:
        referenced.update(scenario["asset_shocks"])
    if referenced - set(IDS):
        raise ValueError(f"Unmapped team asset IDs: {sorted(referenced - set(IDS))}")
    output = directory / "model_output.json"
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    temp = NamedTemporaryFile("w", encoding="utf-8", newline="\n", dir=directory, delete=False)
    temp_path = Path(temp.name)
    try:
        with temp:
            temp.write(payload)
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    print(export())

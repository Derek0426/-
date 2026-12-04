"""Synthetic product catalog and fixed-weight leverage backtest."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from mock_data import ASSETS, CORR, RF


SESSIONS_PER_YEAR = 252
SOURCE = "Synthetic Demo Data"
SEED = 731904
BASE_PRODUCTS = tuple(row for row in ASSETS if row[0] != "CASH")
EXTRA_PRODUCTS = (
    ("REIT", "不動產 REITs", "不動產", .065, .19),
    ("CORP_BOND", "投資級公司債", "債券", .044, .083),
)
PRODUCTS = {row[0]: row[1] for row in (*ASSETS, *EXTRA_PRODUCTS)}
DEFAULT_WEIGHTS = {"TW_EQ": .30, "US_EQ": .30, "GL_BOND": .40}


@dataclass
class Performance:
    leverage: int
    risky_exposure: float
    total_return: float
    annual_return: float
    volatility: float
    sharpe: float | None
    calmar: float | None
    max_drawdown: float
    liquidation_date: pd.Timestamp | None
    nav: pd.Series
    drawdown: pd.Series


def synthetic_prices(include_satellites=True):
    """Generate separate synthetic product histories on common weekdays."""
    dates = pd.bdate_range("2015-01-01", "2024-12-31")
    drift = np.array([row[3] for row in BASE_PRODUCTS])
    vol = np.array([row[4] for row in BASE_PRODUCTS])
    positions = [ASSETS.index(row) for row in BASE_PRODUCTS]
    correlation = CORR[np.ix_(positions, positions)]
    rng = np.random.default_rng(SEED)
    factors = rng.standard_normal((len(dates) - 1, len(vol)))
    factor_loadings = np.linalg.cholesky(correlation)
    shocks = factors @ np.linalg.cholesky(np.outer(vol, vol) * correlation / SESSIONS_PER_YEAR).T
    ids = [row[0] for row in BASE_PRODUCTS]
    if include_satellites:
        # Blend existing equity/rates shocks with independent innovations.
        drivers = np.vstack([.60 * factor_loadings[ids.index("US_EQ")],
                             .32 * factor_loadings[ids.index("US_EQ")] + .55 * factor_loadings[ids.index("GL_BOND")]])
        residual = np.sqrt(1 - np.square(drivers).sum(axis=1))
        independent = np.random.default_rng(SEED + 1).standard_normal((len(factors), len(EXTRA_PRODUCTS)))
        extra_vol = np.array([row[4] for row in EXTRA_PRODUCTS])
        extra_shocks = (factors @ drivers.T + independent * residual) * extra_vol / np.sqrt(SESSIONS_PER_YEAR)
        shocks = np.column_stack([shocks, extra_shocks])
        vol = np.r_[vol, extra_vol]
        drift = np.r_[drift, [row[3] for row in EXTRA_PRODUCTS]]
        ids.extend(row[0] for row in EXTRA_PRODUCTS)
    increments = shocks + (drift - .5 * vol ** 2) / SESSIONS_PER_YEAR
    levels = 100 * np.exp(np.vstack([np.zeros(len(vol)), increments]).cumsum(axis=0))
    return pd.DataFrame(levels, index=dates, columns=ids)


def three_year_window(prices):
    if (not isinstance(prices.index, pd.DatetimeIndex) or len(prices) < 2
            or not prices.index.is_monotonic_increasing or prices.index.has_duplicates
            or prices.index.hasnans or prices.columns.has_duplicates):
        raise ValueError("價格必須有唯一、遞增的日期和唯一的產品代號。")
    cutoff = prices.index[-1] - pd.DateOffset(years=3)
    start = prices.index.searchsorted(cutoff, side="right") - 1
    if start < 0 or cutoff - prices.index[start] > pd.Timedelta(days=7):
        raise ValueError("價格資料不足三年。")
    return prices.iloc[start:]


def compare_leverage(prices, weights, funding_rate=.05, fee_bps=5., risk_free=RF):
    """Compare 1–5x portfolios with daily post-fee rebalancing at the close."""
    if (not np.isfinite([funding_rate, fee_bps, risk_free]).all()
            or not 0 <= funding_rate <= 1 or not 0 <= fee_bps <= 100 or not -1 < risk_free <= 1):
        raise ValueError("請輸入有效的年化融資利率與交易費率。")
    if not weights or set(weights) - (set(prices) | {"CASH"}):
        raise ValueError("請從產品清單選擇資產。")
    values = np.array(list(weights.values()), dtype=float)
    if not np.isfinite(values).all() or min(values) < 0 or abs(values.sum() - 1) > .000100001:
        raise ValueError("權重須為非負數，且總和須等於 100%。")
    normalized = {key: value / values.sum() for key, value in weights.items()}
    active = [key for key, weight in normalized.items() if key != "CASH" and weight > 0]
    window = three_year_window(prices.loc[:, active])
    source = window.to_numpy(dtype=float)
    if not np.isfinite(source).all() or (source <= 0).any():
        raise ValueError("所選產品在三年期間的價格有缺漏或無效值。")
    multipliers = source[1:] / source[:-1]
    returns = multipliers - 1
    daily_rf = (1 + risk_free)**(1 / SESSIONS_PER_YEAR) - 1
    daily_funding = (1 + funding_rate)**(1 / SESSIONS_PER_YEAR) - 1
    cost = fee_bps / 10_000
    years = (window.index[-1] - window.index[0]).days / 365.2425
    results = []

    for leverage in range(1, 6):
        targets = leverage * np.array([normalized[key] for key in active])
        risky_exposure = float(targets.sum())
        cash = leverage * normalized.get("CASH", 0.)
        net_carry = cash * daily_rf - (leverage - 1) * daily_funding
        # Entry and daily reset both target post-fee equity.
        entry = 1 / (1 + cost * risky_exposure)
        equity = entry
        path = np.zeros(len(window))
        path[0] = 1.
        liquidation = None
        for day, asset_returns in enumerate(returns, 1):
            equity_before_fee = equity * (1 + targets @ asset_returns + net_carry)
            if equity_before_fee <= 0:
                liquidation = window.index[day]
                break
            if day == len(returns) or cost == 0 or not active:
                equity = equity_before_fee
            else:
                drifted = equity * targets * multipliers[day - 1]
                if equity_before_fee <= cost * drifted.sum():
                    liquidation = window.index[day]
                    break
                equity = brentq(
                    lambda balance: balance + cost * np.abs(targets * balance - drifted).sum() - equity_before_fee,
                    0., equity_before_fee, xtol=1e-14,
                )
            path[day] = equity
        highs = np.maximum.accumulate(path)
        drawdowns = path / highs - 1
        max_drawdown = float(min(drawdowns.min(), entry - 1))
        annual_return = float(path[-1]**(1 / years) - 1)
        periods = day if liquidation is not None else len(returns)
        realized = path[1:periods+1] / path[:periods] - 1
        deviation = float(np.std(realized, ddof=1)) if len(realized) > 1 else 0.
        sharpe = None
        if deviation > 1e-14 and liquidation is None:
            sharpe = float((realized.mean() - daily_rf) / deviation * np.sqrt(SESSIONS_PER_YEAR))
        results.append(Performance(
            leverage, risky_exposure, float(path[-1] - 1), annual_return,
            float(deviation * np.sqrt(SESSIONS_PER_YEAR)), sharpe,
            annual_return / abs(max_drawdown) if max_drawdown < -1e-14 else None,
            max_drawdown, liquidation, pd.Series(path, index=window.index),
            pd.Series(drawdowns, index=window.index),
        ))
    return results

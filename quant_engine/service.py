from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import os
import numpy as np
import pandas as pd
from .alpha import Research
from .backtest import walk_forward
from .data import DATA, QuantError, load_prices
from .portfolio import PRESETS, Allocation, Policy, turnover
from .risk import risk_report


@lru_cache(maxsize=2)
def dataset(path):
    return load_prices(Path(path))


def market():
    return dataset(os.environ.get("QUANT_SYNTHETIC_CSV",str(DATA)))


def universe(assets=None, as_of=None):
    prices,metadata=market()
    if assets is not None:
        if not assets or len(set(assets))!=len(assets) or set(assets)-set(prices.columns):
            raise QuantError("Asset list contains unknown or duplicate identifiers, or is empty.")
        prices=prices[assets]
    if as_of is not None:
        end=pd.Timestamp(as_of)
        if end<prices.index[0] or end>prices.index[-1]:
            raise QuantError("as_of lies outside the dataset.")
        prices=prices.loc[:end]
    return prices,metadata


def weight_vector(assets, weights):
    if weights is None:
        return np.r_[np.zeros(len(assets)),1.]
    if set(weights)-set([*assets,"CASH"]):
        raise QuantError("Weight map contains an unknown asset.")
    w=np.array([weights.get(a,0.) for a in [*assets,"CASH"]],dtype=float)
    if not np.isfinite(w).all() or min(w)<0 or abs(w.sum()-1)>1e-8:
        raise QuantError("Weights including CASH must sum to 1 and be nonnegative.")
    return w


def prepare(args):
    prices,meta=universe(args.assets,args.as_of)
    r=Research(prices,args.horizon_sessions,args.enabled_groups,args.forecast_model)
    values=PRESETS[args.profile].copy()
    for key in ("min_cash","max_weight","risk_preference","target_vol","turnover_limit","turnover_penalty"):
        value=getattr(args,key,None)
        if value is not None:
            values[key]=value
    policy=Policy(**values)
    budgets=None
    if args.risk_budgets is not None:
        if set(args.risk_budgets)!=set(prices.columns):
            raise QuantError("Provide one risk budget per selected risky asset.")
        budgets=[args.risk_budgets[a] for a in prices]
    return r,policy,weight_vector(list(prices.columns),args.current_weights),budgets,meta


def mapped(names,w):
    return {name:float(v) for name,v in zip(names,w)}


def optimize(args,with_frontier=False):
    r,pol,prev,budgets,meta=prepare(args)
    t=len(r.p)-1
    signal=r.signals(t)
    mu,_=r.forecast(t)
    cov,diagnostics=r.covariance(t)
    alloc=Allocation(mu,cov,r.h,pol,prev,budgets)
    w=alloc.weights(args.method)
    benchmark=alloc.weights("equal_weight")
    assets=list(r.p.columns)
    names=assets+["CASH"]
    summary=risk_report(assets,w,cov,r.returns.iloc[-diagnostics["daily_observations"]:].to_numpy())
    turn=turnover(w,prev)
    objectives={"equal_weight":"Nearest feasible weights to equal risky allocations",
                "min_variance":"Minimum portfolio variance at the feasible risky exposure",
                "risk_parity":"Nearest feasible allocation to the risk-budget solution",
                "mean_variance":"Holding-period variance, expected return preference and L1 turnover penalty"}
    result=dict(data_label=meta["label"],data_sha256=meta["sha256"],as_of=r.date(t),method=args.method,
                profile=args.profile,assets=signal["assets"],model_validation=signal["validation"],
                model_fit=signal["fit"],weights=mapped(names,w),expected_horizon_return=float(mu@w[:-1]),
                risk=summary,turnover=turn,estimated_fee_fraction=turn*args.fee_bps/10000,
                assumptions=dict(**asdict(pol),fee_bps=args.fee_bps,horizon_sessions=r.h,
                                 forecast_model=signal["model"],ridge_alpha=signal["alpha"],
                                 enabled_groups=r.groups,risk_budgets=mapped(assets,alloc.budget),
                                 cash_daily_return=0.,covariance=diagnostics),
                solver=dict(status="optimal",algorithm="HiGHS LP + SLSQP",risky_exposure=float(1-w[-1])),
                attribution=dict(objective=objectives[args.method],
                                 at_asset_cap=[a for a,v in zip(assets,w) if abs(v-pol.max_weight)<1e-6],
                                 at_cash_floor=bool(abs(w[-1]-pol.min_cash)<1e-6),
                                 largest_risk_source=summary["scenarios"]["normal"]["largest_risk_source"],
                                 realized_risk_budget_gap={a:summary["risk_contribution"][a]-float(b)
                                                           for a,b in zip(assets,alloc.budget)}),
                benchmark=dict(method="equal_weight",weights=mapped(names,benchmark),
                               active_weights=mapped(names,w-benchmark),
                               expected_horizon_return=float(mu@benchmark[:-1]),
                               annual_volatility=float(np.sqrt(252*benchmark[:-1]@cov@benchmark[:-1]))))
    if with_frontier:
        result["frontier"]=[dict(weights=mapped(names,v),expected_horizon_return=float(mu@v[:-1]),
                                 annual_volatility=float(np.sqrt(252*v[:-1]@cov@v[:-1]))) for v in alloc.frontier()]
    return result


def backtest(args):
    r,pol,prev,budgets,meta=prepare(args)
    return dict(data_label=meta["label"],data_sha256=meta["sha256"],profile=args.profile,
                forecast_model=r.model,enabled_groups=r.groups,
                horizon_sessions=r.h,policy=asdict(pol),**walk_forward(r,pol,args.fee_bps,
                args.rebalance_sessions,args.split_fraction,prev,budgets))

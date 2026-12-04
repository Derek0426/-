import numpy as np
from .data import QuantError
from .portfolio import METHODS, Allocation, turnover
from .risk import metrics


def apply_day(previous, returns, target, fee_bps, turnover_limit=None):
    """Existing holdings earn the close-to-close return before the new target fills."""
    multipliers=1+np.r_[returns,0.]
    gross=float(previous@(multipliers-1))
    drift=previous*multipliers/(1+gross)
    traded=turnover(drift,target) if target is not None else 0.
    skipped=turnover_limit is not None and traded>turnover_limit+1e-8
    if skipped:
        target,traded=None,0.
    weight=drift if target is None else target
    fee=traded*fee_bps/10000
    return weight, gross, traded, (1+gross)*(1-fee)-1, skipped


def walk_forward(research,policy,fee_bps=5,rebalance=21,split=.65,previous=None,budgets=None):
    r=research
    assets=list(r.p.columns)
    names=assets+["CASH"]
    n=len(assets)
    valid=np.flatnonzero(r.valid_features)
    if not len(valid):
        raise QuantError("Insufficient history for selected signals.")
    first=int(valid[0]) + (60+r.h+1 if r.model=="ridge" else 0)
    start=first+1  # first fill, based on first decision
    stop=len(r.p)
    cut=start+int((stop-start)*split)
    if min(cut-start,stop-cut)<max(21,rebalance):
        raise QuantError("Both evaluation segments require at least one rebalance interval and 21 sessions.")
    prev=np.r_[np.zeros(n),1.] if previous is None else np.asarray(previous)
    holdings={m:prev.copy() for m in METHODS}
    records={m:dict(gross=[],turn=[],net=[],trades=[]) for m in METHODS}
    daily=r.returns.to_numpy()
    pending={}
    for t in range(first,stop):
        for method in METHODS:
            if t>=start:
                old=holdings[method]
                goal=pending.get(method)
                new,gross,traded,net,skip=apply_day(old,daily[t],goal,fee_bps,policy.turnover_limit)
                rec=records[method]
                rec["gross"].append(gross)
                rec["turn"].append(traded)
                rec["net"].append(net)
                holdings[method]=new
                if goal is not None:
                    rec["trades"].append(dict(signal_date=r.date(t-1),execution_date=r.date(t),
                                               effective_from=r.date(t+1) if t+1<stop else None,
                                               status="skipped_fill_turnover_limit" if skip else "filled",
                                               weights=dict(zip(names,new.tolist())),target=dict(zip(names,goal.tolist())),
                                               turnover=traded,fee_fraction=traded*fee_bps/10000))
        pending={}
        if (t-first)%rebalance==0 and t<stop-1:
            mu,_=r.forecast(t)
            cov,_=r.covariance(t)
            for method in METHODS:
                problem=Allocation(mu,cov,r.h,policy,holdings[method],budgets)
                pending[method]=problem.weights(method)
    results={}
    slices={"in_sample":slice(0,cut-start),"out_of_sample":slice(cut-start,None)}
    for method,rec in records.items():
        nets,gross,traded=map(np.asarray,[rec["net"],rec["gross"],rec["turn"]])
        seg={}
        for key,sl in slices.items():
            ret=nets[sl]
            nav=np.cumprod(1+ret)
            draw=nav/np.maximum.accumulate(np.r_[1.,nav])[1:]-1
            dates=r.p.index[start:][sl]
            curve=[dict(date=str(d.date()),equity=float(v),drawdown=float(dd))
                   for d,v,dd in zip(dates,nav,draw)]
            sens={}
            for bps in sorted(set([0.,float(fee_bps),10.,25.])):
                sample=(1+gross[sl])*(1-traded[sl]*bps/10000)-1
                sens[f"{bps:g}"]=metrics(sample,traded[sl])["annual_return"]
            seg[key]=dict(metrics=metrics(ret,traded[sl]),curve=curve,cost_sensitivity_annual_return=sens)
        results[method]=dict(**seg,rebalances=rec["trades"])
    return dict(split_date=r.date(cut),first_execution=r.date(start),last_date=r.date(stop-1),
                initial_weights=dict(zip(names,prev.tolist())),fee_bps=fee_bps,rebalance_sessions=rebalance,
                split_fraction=split,strategies=results,
                execution="Decision at close t; old weights earn through close t+1; proportional fee at fill; new weights earn from t+2. OOS carries holdings; segment NAV starts at 1.")

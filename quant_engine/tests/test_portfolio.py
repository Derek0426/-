import numpy as np
import pytest
from quant_engine.portfolio import METHODS, Allocation, Policy, turnover
from quant_engine.data import QuantError
from quant_engine.risk import metrics,risk_report
from quant_engine.backtest import apply_day,walk_forward
from quant_engine.alpha import Research
from quant_engine.data import load_prices


def problem(policy=None,previous=(0,0,1),budgets=None):
    return Allocation(np.array([.015,.002]),np.diag([.0004,.0001]),21,
                      policy or Policy(0,1,.3),previous,budgets)


def test_analytic_weights_and_risk_budgets():
    a=problem()
    np.testing.assert_allclose(a.weights("min_variance"),[.2,.8,0],atol=2e-6)
    np.testing.assert_allclose(a.weights("equal_weight"),[.5,.5,0],atol=2e-6)
    np.testing.assert_allclose(a.weights("risk_parity"),[1/3,2/3,0],atol=2e-5)
    b=problem(budgets=[1,3])
    w=b.weights("risk_parity")[:2]
    fractions=w*(b.cov@w)/(w@b.cov@w)
    np.testing.assert_allclose(fractions,[.25,.75],atol=2e-5)


def test_frontier_and_mean_variance_objective():
    a=problem(Policy(.1,.8,.3,turnover_penalty=.001),(.3,.6,.1))
    w=a.weights("mean_variance")
    obj=lambda v: .5*21*v[:2]@a.cov@v[:2]-.3*a.mu@v[:2]+.001*np.abs(v-a.prev).sum()
    for x in np.linspace(.1,.8,85):
        assert obj(w)<=obj(np.array([x,.9-x,.1]))+1e-8
    curve=a.frontier()
    assert len(curve)>1
    rets=[a.mu@v[:2] for v in curve]
    vols=[v[:2]@a.cov@v[:2] for v in curve]
    assert min(np.diff(rets))>=-1e-8 and min(np.diff(vols))>=-1e-8


@pytest.mark.parametrize("method",METHODS)
def test_turnover_cash_cap_and_volatility(method):
    a=problem(Policy(.10,.60,.3,.10,.25),previous=(.0,.0,1.))
    w=a.weights(method)
    assert min(w)>=-1e-9 and w.sum()==pytest.approx(1)
    assert .10-1e-7<=w[-1] and max(w[:2])<=.60+1e-7
    assert turnover(w,a.prev)<=.25+1e-7 and a.variance(w)<=.10**2+1e-7


def test_infeasible_reports_error():
    with pytest.raises(QuantError):
        problem(Policy(.8,.3,.3,turnover_limit=.1),previous=(1,0,0))
    with pytest.raises(QuantError):
        problem(Policy(0,1,.3,.01,0),previous=(1,0,0))
    with pytest.raises(QuantError):
        problem(budgets=[1,0])


def test_binding_volatility_cap_increases_cash():
    a=problem(Policy(.01,1,.3,.03))
    for method in METHODS:
        w=a.weights(method)
        assert w[-1]>.75 and np.sqrt(a.variance(w))==pytest.approx(.03,abs=1e-6)
    assert len(a.frontier())==1


def test_financial_metrics_and_scenario_attribution():
    hist=metrics([-.1,.2], [.2,.1])
    assert hist["max_drawdown"]==pytest.approx(-.1)
    assert hist["annual_return"]==pytest.approx(1.08**126-1)
    assert hist["turnover"]==pytest.approx(.3)
    assert hist["historical_cvar_95"]==pytest.approx(.1)
    a=problem()
    w=a.weights("risk_parity")
    r=risk_report(["A","B"],w,a.cov,np.array([[-.1,.01],[.1,.03]]))
    assert sum(r["risk_contribution"].values())==pytest.approx(1)
    for scenario in r["scenarios"].values():
        assert sum(scenario["component_losses"].values())==pytest.approx(scenario["estimated_loss"])
    assert r["scenarios"]["high_volatility"]["estimated_loss"]==pytest.approx(1.75*r["scenarios"]["normal"]["estimated_loss"])
    cash=risk_report(["A","B"],[0,0,1],a.cov,np.zeros((3,2)))
    assert cash["historical_constant_mix"]["sharpe"] is None and cash["annual_volatility"]==0


def test_execution_and_cost_by_hand():
    w,g,t,net,skipped=apply_day(np.array([0.,1.]),np.array([.5]),np.array([1.,0.]),10)
    assert (g,t,skipped)==(0.,1.,False)
    assert net==pytest.approx(-.001)
    _,g,t,net,_=apply_day(w,np.array([.10]),np.array([0.,1.]),10)
    assert g==pytest.approx(.1) and net==pytest.approx(1.1*.999-1)
    w,_,t,_,skipped=apply_day(np.array([.5,.5]),np.array([1.]),np.array([.5,.5]),10,.1)
    assert skipped and t==0 and w[0]==pytest.approx(2/3)


def test_future_perturbation_cannot_change_executed_history():
    p,_=load_prices()
    p=p.iloc[:370].copy()
    altered=p.copy()
    altered.iloc[310:,0]*=1.4
    left=walk_forward(Research(p),Policy(.1,.5,.3))
    right=walk_forward(Research(altered),Policy(.1,.5,.3))
    cutoff=str(p.index[310].date())
    for method in METHODS:
        a,b=left["strategies"][method],right["strategies"][method]
        for key in ("in_sample","out_of_sample"):
            assert [row for row in a[key]["curve"] if row["date"]<cutoff]==[row for row in b[key]["curve"] if row["date"]<cutoff]
        assert [x for x in a["rebalances"] if x["execution_date"]<cutoff]==[x for x in b["rebalances"] if x["execution_date"]<cutoff]
        for trade in a["rebalances"]:
            assert trade["signal_date"]<trade["execution_date"]<trade["effective_from"]

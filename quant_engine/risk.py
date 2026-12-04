import numpy as np
from scipy.stats import norm


def metrics(returns, traded=None):
    r=np.asarray(returns,dtype=float)
    path=np.r_[1,np.cumprod(1+r)]
    dd=path/np.maximum.accumulate(path)-1
    vol=float(np.std(r,ddof=1)) if len(r)>1 else 0.
    downside=float(np.sqrt(np.mean(np.minimum(r,0)**2)))
    threshold=float(np.quantile(-r,.95))
    return dict(annual_return=float(path[-1]**(252/len(r))-1),volatility=vol*np.sqrt(252),
                sharpe=float(r.mean()/vol*np.sqrt(252)) if vol>1e-14 else None,
                sortino=float(r.mean()/downside*np.sqrt(252)) if downside>1e-14 else None,
                max_drawdown=float(dd.min()),historical_var_95=threshold,
                historical_cvar_95=float((-r)[-r>=threshold].mean()),sessions=len(r),
                turnover=float(np.sum(traded)) if traded is not None else None)


def risk_report(assets,weights,cov,returns):
    w=np.asarray(weights)[:-1]
    sd=np.sqrt(np.diag(cov))
    corr=cov/np.outer(sd,sd)
    vol=float(np.sqrt(max(0,w@cov@w)*252))
    def mapping(values):
        return {a:float(x) for a,x in zip(assets,values)}
    scenarios={}
    # One-session zero-mean Gaussian 95% expected shortfall.
    tail=norm.pdf(norm.ppf(.95))/.05
    for name,mult,blend in [("normal",1.,0.),("high_volatility",1.75,0.),
                            ("rising_correlation",1.25,.65)]:
        stress=mult**2*np.outer(sd,sd)*((1-blend)*corr+blend)
        sig=float(np.sqrt(max(0,w@stress@w)))
        parts=tail*w*(stress@w)/sig if sig else np.zeros(len(w))
        scenarios[name]=dict(estimated_loss=float(tail*sig),component_losses=mapping(parts),
                             largest_risk_source=assets[int(np.argmax(parts))] if sig else None,
                             volatility_multiplier=mult,correlation_blend=blend)
    rc=w*(cov@w)/(w@cov@w) if vol else np.zeros(len(w))
    return dict(annual_volatility=vol, concentration_hhi=float(np.sum(np.square(weights))),
                risk_contribution=mapping(rc), correlation_matrix={a:mapping(row) for a,row in zip(assets,corr)},
                historical_constant_mix=metrics(returns@w), historical_observations=len(returns),
                scenarios=scenarios,scenario_measure="Gaussian 95% expected shortfall; one session; zero mean")

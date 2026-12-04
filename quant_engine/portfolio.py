from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog, minimize

from .data import QuantError

METHODS = ("equal_weight", "min_variance", "risk_parity", "mean_variance")
PRESETS = {"conservative": dict(min_cash=.25, max_weight=.35, risk_preference=.12, target_vol=.08),
           "balanced": dict(min_cash=.10, max_weight=.40, risk_preference=.35, target_vol=.12),
           "aggressive": dict(min_cash=.02, max_weight=.55, risk_preference=.80, target_vol=.18)}
TOL = 2e-7


@dataclass(frozen=True)
class Policy:
    min_cash: float
    max_weight: float
    risk_preference: float
    target_vol: float | None = None
    turnover_limit: float | None = None
    turnover_penalty: float = .0003


def turnover(w, previous):
    return float(.5*np.abs(w-previous).sum())


class Allocation:
    """Choose maximum feasible risky exposure, then solve the selected objective."""
    def __init__(self, mu, daily_cov, horizon, policy, previous, budgets=None):
        self.mu = np.asarray(mu, dtype=float)
        self.cov = np.asarray(daily_cov,dtype=float)
        self.h = horizon
        self.pol = policy
        self.n = len(mu)
        self.m = self.n+1
        self.prev = np.asarray(previous,dtype=float)
        self.budget = np.asarray(np.ones(self.n) if budgets is None else budgets,dtype=float)
        if (self.budget.shape!=(self.n,) or not np.isfinite(self.budget).all() or min(self.budget)<=0):
            raise QuantError("Risk budgets must be positive for every risky asset.")
        self.budget = self.budget/self.budget.sum()
        if (self.prev.shape!=(self.m,) or not np.isfinite(self.prev).all() or min(self.prev)<0
                or abs(self.prev.sum()-1)>1e-8):
            raise QuantError("Current weights including CASH must be long-only and sum to one.")
        m = self.m
        eye = np.eye(m)
        # Decision vector [weights including cash, absolute changes including cash].
        A = np.vstack((np.hstack((eye,-eye)),np.hstack((-eye,-eye))))
        b = np.r_[self.prev,-self.prev]
        if policy.turnover_limit is not None:
            A = np.vstack((A,np.r_[np.zeros(m),np.ones(m)]))
            b = np.r_[b,2*policy.turnover_limit]
        self.A,self.b = A,b
        self.total = np.r_[np.ones(m),np.zeros(m)]
        upper=0 if policy.target_vol==0 else policy.max_weight
        self.bounds = [(0,upper)]*self.n+[(policy.min_cash,1)]+[(0,1)]*m
        cash = np.zeros(2*m)
        cash[self.n] = 1
        self.constraints = [
            dict(type="eq",fun=lambda x:self.total@x-1,jac=lambda x:self.total),
            dict(type="ineq",fun=lambda x:self.b-self.A@x,jac=lambda x:-self.A)]
        lp = linprog(cash,A_ub=A,b_ub=b,A_eq=[self.total],b_eq=[1],bounds=self.bounds,method="highs")
        if not lp.success:
            raise QuantError("Infeasible cash, asset cap or turnover constraints.")
        self.seed = lp.x
        if policy.target_vol is not None:
            cap2 = policy.target_vol**2
            if self.variance(self.seed)>cap2+1e-12:
                result = self.solve(lambda x:self.variance(x),lambda x:self.variance_grad(x))
                if self.variance(result)>cap2+1e-10:
                    raise QuantError("Volatility cap is infeasible under the turnover constraint.")
                self.seed = result
            self.constraints.append(dict(type="ineq",fun=lambda x:cap2-self.variance(x),
                                         jac=lambda x:-self.variance_grad(x)))
            if self.seed[self.n]>lp.x[self.n]+1e-9:
                self.seed = self.solve(lambda x:cash@x,lambda x:cash)
        self.cash = float(np.clip(self.seed[self.n],policy.min_cash,1))
        self.only_portfolio = self.cash > lp.x[self.n] + 1e-7
        # Zero-width cash bounds also work for all-cash and one-asset allocations.
        self.bounds[self.n]=(self.cash,self.cash)

    def variance(self,x):
        w=x[:self.n]
        return float(252*w@self.cov@w)

    def expanded(self,grad):
        return np.r_[grad,np.zeros(2*self.m-len(grad))]

    def variance_grad(self,x):
        return self.expanded(504*self.cov@x[:self.n])

    def solve(self,fun,jac,extra=()):
        constraints = [*self.constraints,*extra]
        res = minimize(fun,self.seed,jac=jac,method="SLSQP",bounds=self.bounds,constraints=constraints,
                       options=dict(maxiter=400,ftol=1e-11))
        x = res.x
        valid = (np.isfinite(x).all() and all(lo-TOL<=v<=hi+TOL for v,(lo,hi) in zip(x,self.bounds))
                 and all((np.abs(c["fun"](x)).max() if c["type"]=="eq"
                          else -np.min(c["fun"](x)))<=TOL for c in constraints))
        if not valid or not res.success:
            raise QuantError(f"Constrained solver failed: {res.message}")
        return x

    def risk_target(self):
        C = self.cov/np.mean(np.diag(self.cov))
        result = minimize(lambda x:.5*x@C@x-self.budget@np.log(x),np.ones(self.n),
                          jac=lambda x:C@x-self.budget/x,method="L-BFGS-B",bounds=[(1e-10,None)]*self.n,
                          options=dict(ftol=1e-14,gtol=1e-10))
        if not result.success:
            raise QuantError("Risk budgeting solver failed.")
        return (1-self.cash)*result.x/result.x.sum()

    def weights(self, method, required_return=None):
        if method not in METHODS:
            raise QuantError("Unknown allocation method.")
        n = self.n
        if self.only_portfolio:
            # Strictly positive definite covariance makes the maximum-exposure
            # tangency point unique when the risk limit cuts the linear optimum.
            return self.checked_weights(self.seed[:self.m])
        if method in ("equal_weight","risk_parity"):
            target = (np.full(n,(1-self.cash)/n) if method=="equal_weight" else self.risk_target())
            fun = lambda x:.5*np.sum((x[:n]-target)**2)
            jac = lambda x:self.expanded(x[:n]-target)
        elif method=="min_variance":
            fun,jac=self.variance,self.variance_grad
        else:
            pref,fee=self.pol.risk_preference,self.pol.turnover_penalty
            fun=lambda x:100*(.5*self.h*x[:n]@self.cov@x[:n]-pref*self.mu@x[:n]+fee*x[self.m:].sum())
            jac=lambda x:100*np.r_[self.h*self.cov@x[:n]-pref*self.mu,0,np.full(self.m,fee)]
        extra=[]
        if required_return is not None:
            a=self.expanded(self.mu)
            extra=[dict(type="ineq",fun=lambda x:a@x-required_return,jac=lambda x:a)]
        return self.checked_weights(self.solve(fun,jac,extra)[:self.m])

    def checked_weights(self,weights):
        w=weights.copy()
        w[np.abs(w)<1e-12]=0
        pol=self.pol
        if (abs(w.sum()-1)>TOL or w.min() < -TOL or max(w[:-1])>pol.max_weight+TOL
                or w[-1]<pol.min_cash-TOL
                or (pol.target_vol is not None and np.sqrt(self.variance(w))>pol.target_vol+3e-6)
                or (pol.turnover_limit is not None and turnover(w,self.prev)>pol.turnover_limit+TOL)):
            raise QuantError("Post-solve portfolio violates a hard constraint.")
        return w

    def frontier(self,count=9):
        low=self.weights("min_variance")
        if self.only_portfolio:
            return [low]
        a=self.expanded(self.mu)
        high=self.solve(lambda x:-a@x,lambda x:-a)[:self.m]
        points=[]
        for target in np.linspace(self.mu@low[:-1],self.mu@high[:-1],count):
            w=self.weights("min_variance",target-1e-10)
            if not points or np.linalg.norm(w-points[-1])>1e-6:
                points.append(w)
        return points

"""
投資組合數學工具（前端與假資料產生器共用）。

注意：明天正式版的最佳化結果由「模型同學」產出 JSON，
這裡的最佳化函式只用來產生假資料、以及在前端算「目前配置」的報酬/波動。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def cov_from(vols: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """由年化波動與相關係數矩陣組出共變異數矩陣。"""
    v = np.asarray(vols, dtype=float)
    return np.outer(v, v) * np.asarray(corr, dtype=float)


def port_stats(w: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float) -> dict:
    w = np.asarray(w, dtype=float)
    ret = float(w @ mu)
    vol = float(np.sqrt(max(w @ cov @ w, 0.0)))
    sharpe = (ret - rf) / vol if vol > 1e-12 else float("nan")
    return {"ret": ret, "vol": vol, "sharpe": sharpe}


def _solve(obj, n, cap, extra_cons=()):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}, *extra_cons]
    bounds = [(0.0, cap)] * n
    best = None
    # 多個起點，避免 SLSQP 卡在局部解
    starts = [np.full(n, 1.0 / n)] + [np.random.default_rng(i).dirichlet(np.ones(n)) for i in range(4)]
    for x0 in starts:
        x0 = np.minimum(x0, cap)
        x0 = x0 / x0.sum()
        r = minimize(obj, x0, method="SLSQP", bounds=bounds, constraints=cons,
                     options={"maxiter": 500, "ftol": 1e-12})
        if r.success and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        raise RuntimeError("optimizer failed")
    w = np.clip(best.x, 0, cap)
    return w / w.sum()


def max_sharpe(mu, cov, rf, cap):
    n = len(mu)

    def neg_sharpe(w):
        vol = np.sqrt(w @ cov @ w)
        return -(w @ mu - rf) / vol

    return _solve(neg_sharpe, n, cap)


def max_utility(mu, cov, risk_aversion, cap):
    """U = w'mu - (λ/2) w'Σw"""
    n = len(mu)
    return _solve(lambda w: -(w @ mu - 0.5 * risk_aversion * (w @ cov @ w)), n, cap)


def efficient_frontier(mu, cov, cap, n_points=40):
    n = len(mu)
    w_minvar = _solve(lambda w: w @ cov @ w, n, cap)
    r_min = float(w_minvar @ mu)
    # 有權重上限時，最高可達報酬 = 把報酬最高的資產依序塞到上限
    order = np.argsort(mu)[::-1]
    w_max = np.zeros(n)
    left = 1.0
    for i in order:
        take = min(cap, left)
        w_max[i] = take
        left -= take
        if left <= 1e-12:
            break
    r_max = float(w_max @ mu)
    pts = []
    for target in np.linspace(r_min, r_max, n_points):
        try:
            w = _solve(lambda w: w @ cov @ w, n, cap,
                       extra_cons=[{"type": "eq", "fun": lambda w, t=target: w @ mu - t}])
            pts.append({"ret": float(w @ mu), "vol": float(np.sqrt(w @ cov @ w))})
        except RuntimeError:
            continue
    return pts

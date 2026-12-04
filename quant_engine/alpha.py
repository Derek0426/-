from functools import cached_property
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .data import QuantError

GROUPS = {"momentum": ["mom20", "mom60", "mom120"], "volatility": ["vol20", "vol60"],
          "mean_reversion": ["reversion"], "trend": ["trend60"], "risk_adjusted": ["ram60"]}


class Research:
    def __init__(self, prices, horizon=21, groups=None, forecast_model="ridge"):
        self.p = prices
        self.h = horizon
        self.model = forecast_model
        if forecast_model not in ("ridge", "factor_score"):
            raise QuantError("Unknown return model.")
        self.groups = list(GROUPS) if groups is None else list(groups)
        if not self.groups or len(set(self.groups)) != len(self.groups) or set(self.groups)-GROUPS.keys():
            raise QuantError("Choose unique, known alpha model groups.")
        r = prices.pct_change(fill_method=None)
        self.returns = r
        f = {f"mom{k}": prices.pct_change(k, fill_method=None) for k in (20,60,120)}
        for k in (20,60):
            f[f"vol{k}"] = r.rolling(k).std() * np.sqrt(252)
        five = prices.pct_change(5, fill_method=None)
        f["reversion"] = -(five-five.rolling(60).mean()) / five.rolling(60).std().clip(lower=1e-9)
        f["trend60"] = prices/prices.rolling(60).mean()-1
        f["ram60"] = f["mom60"]/(f["vol60"]*np.sqrt(60/252)).clip(lower=1e-9)
        f["skew60"] = r.rolling(60).skew().fillna(0)
        f["downside60"] = r.clip(upper=0).pow(2).rolling(60).mean().pow(.5)
        self.features = f
        names = [c for g in self.groups for c in GROUPS[g]] + ["skew60","downside60"]
        self.x = np.stack([f[c].to_numpy() for c in names], axis=-1)
        # Signal at close t, fill at close t+1, hold h full sessions.
        self.y = (prices.shift(-horizon-1)/prices.shift(-1)-1).to_numpy()
        self.valid_features = np.isfinite(self.x).all(axis=(1,2))
        self._fits = {}

    @cached_property
    def dates(self):
        return np.arange(len(self.p))

    def forecast(self, t):
        if t in self._fits:
            return self._fits[t]
        if not self.valid_features[t]:
            raise QuantError("Not enough price history for the selected signal windows.")
        if self.model == "factor_score":
            _, scores = self.factor_scores(t)
            score = sum(scores.values()) / len(scores)
            vol_h = self.features["vol60"].iloc[t] * np.sqrt(self.h/252)
            result = (score * vol_h * .25).to_numpy()
            self._fits[t] = result, dict(train_dates=0, last_train_feature=None, last_train_label_end=None)
            return self._fits[t]
        train = self.valid_features & (self.dates+self.h+1 < t) & np.isfinite(self.y).all(axis=1)
        if train.sum() < 60:
            raise QuantError("Ridge needs 60 matured training dates after signal warm-up.")
        x = self.x[train].reshape(-1,self.x.shape[-1])
        model = make_pipeline(StandardScaler(), Ridge(alpha=25))
        model.fit(x,self.y[train].ravel())
        pred = model.predict(self.x[t])
        last = int(self.dates[train][-1])
        self._fits[t] = pred, dict(train_dates=int(train.sum()), last_train_feature=self.date(last),
                                   last_train_label_end=self.date(last+self.h+1))
        return self._fits[t]

    def date(self,t):
        return str(self.p.index[t].date())

    def factor_scores(self,t):
        raw = {n:self.features[n].iloc[t] for g in self.groups for n in GROUPS[g]}
        scores = {}
        for g in self.groups:
            parts = []
            for name in GROUPS[g]:
                v = -raw[name] if g=="volatility" else raw[name]
                parts.append(2*(v.rank()-1)/max(1,len(v)-1)-1 if len(v)>1 else v*0)
            scores[g] = sum(parts)/len(parts)
        return raw,scores

    def signals(self,t):
        pred, fit = self.forecast(t)
        assets = list(self.p.columns)
        raw,scores = self.factor_scores(t)
        errors, folds = [], []
        for end in range(t-self.h-2,0,-self.h):
            try:
                est, info = self.forecast(end)
            except QuantError:
                break
            errors.append(est-self.y[end])
            folds.append(dict(as_of=self.date(end), label_end=self.date(end+self.h+1), **info))
            if len(errors)==8:
                break
        err = np.array(errors)
        rows = {}
        for j,a in enumerate(assets):
            rows[a] = dict(features={k:float(v[a]) for k,v in raw.items()},
                           signals={g:float(scores[g][a]) for g in scores},
                           score=float(np.mean([v[a] for v in scores.values()])),
                           expected_return=float(pred[j]), annual_volatility=float(self.features["vol60"].iloc[t,j]),
                           oof_rmse=float(np.mean(err[:,j]**2)**.5) if len(err) else None)
        return dict(as_of=self.date(t), horizon_sessions=self.h,
                    model="StandardScaler + pooled Ridge" if self.model=="ridge" else "Factor score × 0.25 × horizon volatility",
                    alpha=25 if self.model=="ridge" else None, enabled_groups=self.groups, assets=rows, fit=fit,
                    validation=dict(folds=folds, observations=int(err.size),
                                    mae=float(np.abs(err).mean()) if len(err) else None,
                                    rmse=float(np.mean(err**2)**.5) if len(err) else None))

    def covariance(self,t):
        sample = self.returns.iloc[max(1,t-125):t+1].to_numpy()
        if len(sample)<60:
            raise QuantError("Covariance requires 60 historical daily returns.")
        model = LedoitWolf().fit(sample)
        vals, vecs = np.linalg.eigh((model.covariance_+model.covariance_.T)*.5)
        floor = max(1e-12,float(vals.max())*1e-8)
        cov = (vecs*np.maximum(vals,floor))@vecs.T
        return cov,dict(estimator="LedoitWolf", daily_observations=len(sample),
                        shrinkage=float(model.shrinkage_), min_eigenvalue=float(max(vals.min(),floor)),
                        condition_number=float(np.linalg.cond(cov)))

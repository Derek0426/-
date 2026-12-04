import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("data") / "synthetic_prices.csv"
ASSETS = ["SYN_EQUITY", "SYN_BOND", "SYN_GOLD", "SYN_REIT", "SYN_CREDIT"]
LABEL = "Synthetic Demo Data"


class QuantError(ValueError):
    """A request cannot be computed under the stated assumptions."""


def generate(path=DATA):
    """Deterministic correlated log returns with changing volatility."""
    rng = np.random.default_rng(731904)
    n = 880
    factors = rng.standard_normal((n, 3))
    loadings = np.array([[.85, .1, .04], [-.12, .65, .05], [.04, -.1, .75],
                         [.6, .25, -.08], [.35, .45, .05]])
    scale = np.array([.010, .004, .008, .009, .005])
    regime = np.ones(n)
    regime[290:355] = 1.8
    regime[635:710] = 1.55
    shock = factors @ loadings.T + .55 * rng.standard_normal((n, len(ASSETS)))
    log_ret = .00012 + regime[:, None] * scale * shock
    prices = pd.DataFrame(100 * np.exp(np.cumsum(log_ret, axis=0)),
                          index=pd.bdate_range("2022-01-03", periods=n), columns=ASSETS)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, index_label="date", float_format="%.8f", lineterminator="\n")


def load_prices(path=DATA):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        headers = [s.strip().upper() for s in next(csv.reader(stream), [])]
    if (len(headers) < 2 or headers[0] != "DATE" or len(set(headers)) != len(headers)
            or any(not re.fullmatch(r"SYN_[A-Z0-9_]{1,40}", h) for h in headers[1:])):
        raise QuantError("Expected date and unique SYN_* synthetic asset columns.")
    raw = pd.read_csv(path, names=headers, header=0)
    try:
        idx = pd.to_datetime(raw.pop("DATE"), utc=True, errors="raise", format="mixed")
        prices = raw.apply(pd.to_numeric, errors="raise")
    except (ValueError, TypeError) as exc:
        raise QuantError("Invalid date or non-numeric price.") from exc
    prices.index = pd.DatetimeIndex(idx).normalize().tz_localize(None)
    if prices.index.hasnans or prices.index.has_duplicates:
        raise QuantError("Missing or duplicate UTC session dates.")
    prices = prices.sort_index()
    if np.isinf(prices.to_numpy()).any() or (prices <= 0).any().any():
        raise QuantError("Prices must be finite and strictly positive.")
    missing = prices.isna()
    prices = prices.ffill(limit=2)
    first = prices.dropna().index.min()
    if pd.isna(first):
        raise QuantError("No complete session.")
    prices = prices.loc[first:]
    if prices.isna().any().any() or len(prices) < 2:
        raise QuantError("Insufficient aligned prices or gap longer than two sessions.")
    changes = prices.pct_change(fill_method=None)
    extremes = changes.abs().gt(.25).stack()
    return prices, dict(label=LABEL, source=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        first=str(prices.index[0].date()), last=str(prices.index[-1].date()),
                        sessions=len(prices), timezone="UTC", missing_cells=int(missing.sum().sum()),
                        filled_cells=int(missing.loc[first:].sum().sum()), trimmed_sessions=int(len(raw)-len(prices)),
                        extreme_daily_moves=[dict(date=str(d.date()), asset=a, simple_return=float(changes.loc[d,a]))
                                             for d,a in extremes[extremes].index])


if __name__ == "__main__":
    generate()

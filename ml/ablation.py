"""Where does ridge's edge over HAR on stocks come from? Development years only."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from model import challengers
from pooled import STOCKS, splits
from volatility import dataset

HAR = ["rv_1", "rv_5", "rv_22"]

def interval(diff, block=20, n=2000):
    """95% range for the mean daily difference, resampling blocks of days."""
    d, rng = diff.to_numpy(), np.random.default_rng(0)
    starts = rng.integers(0, len(d) - block + 1, (n, len(d) // block + 1))
    means = [d[(s[:, None] + np.arange(block)).ravel()[:len(d)]].mean() for s in starts]
    return np.percentile(means, [2.5, 97.5])

def main():
    data = dataset(STOCKS, False, 5)
    every = [c for c in data.columns if c not in ("y", "move", "symbol")]
    vix = ["vix", "vix_chg"]
    market = vix + [c for c in every if c.startswith("mkt_")]
    variants = {
        "Ridge, all inputs": every,
        "Ridge, no VIX": [c for c in every if c not in vix],
        "Ridge, no market data": [c for c in every if c not in market],
        "Ridge, HAR inputs only": HAR,
        "HAR + VIX (linear)": HAR + vix,
    }
    errors = []
    for tr, te in splits(data, 5, False):
        train, test = data[data.index.isin(tr)], data[data.index.isin(te)]
        fold = pd.DataFrame(index=test.index)
        har = LinearRegression().fit(train[HAR], train["y"])
        fold["HAR"] = np.abs(har.predict(test[HAR]) - test["y"])
        for name, cols in variants.items():
            m = LinearRegression() if "linear" in name else challengers()["Ridge"]
            fold[name] = np.abs(m.fit(train[cols], train["y"]).predict(test[cols]) - test["y"])
        errors.append(fold)
    e = pd.concat(errors)
    daily = e.groupby(level=0).mean()  # tickers move together, so average each day first
    rows = []
    for name in e.columns:
        row = {"model": name, "mae": e[name].mean()}
        if name != "HAR":
            lo, hi = interval(daily[name] - daily["HAR"])
            row.update(minus_HAR=row["mae"] - e["HAR"].mean(), low_95=lo, high_95=hi)
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model")
    print(table.round(4).to_string())
    table.to_csv("ablation.csv")

if __name__ == "__main__":
    main()
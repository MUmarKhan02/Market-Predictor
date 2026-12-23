"""One pooled model per asset class, with and without market context.

python ml/pooled.py           development years only (run this while experimenting)
python ml/pooled.py --final   the locked latest year (run once, at the end)
"""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

from data import fetch_bars
from model import challengers, features

STOCKS = "AAPL MSFT NVDA AMZN GOOGL META TSLA AMD JPM XOM KO SPY".split()
CRYPTO = "BTC ETH SOL XRP ADA DOGE".split()

def bars(symbol, crypto):
    df = fetch_bars(symbol, crypto)
    df.index = df.index.tz_localize(None).normalize()  # align exchanges by date
    return df

def context(crypto):
    lead = np.log(bars("BTC" if crypto else "SPY", crypto)["close"])
    out = pd.DataFrame({f"mkt_ret_{n}": lead.diff(n) for n in (1, 5, 20)})
    out["mkt_vol"] = lead.diff().rolling(20).std()
    if not crypto:
        vix = bars("^VIX", False)["close"]
        out = out.join(pd.DataFrame({"vix": vix, "vix_chg": vix.diff(5)}))
    return out

def dataset(symbols, crypto, horizon):
    market, parts = context(crypto), []
    for s in symbols:
        df = bars(s, crypto)
        x = features(df).join(market)
        x["y"] = np.log(df["close"].shift(-horizon) / df["close"])
        x["symbol"] = s
        parts.append(x.dropna(subset=["y", "pos_52w"]))
        print("loaded", s)
    return pd.concat(parts), list(market.columns)

def models():
    boost = HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, learning_rate=0.03,
                                          max_iter=150, min_samples_leaf=100, random_state=0)
    return {"Gradient boosting": boost, **challengers()}

def splits(data, horizon, final):
    """Split by date so no ticker's future leaks into another's training rows."""
    dates = np.sort(data.index.unique())
    cutoff = dates[-1] - np.timedelta64(365, "D")
    before = dates[dates < cutoff]
    dev = before[:-horizon]  # drop labels that reach into the locked year
    if final:
        yield dev, dates[dates >= cutoff]
        return
    for tr, te in TimeSeriesSplit(n_splits=5, gap=horizon).split(dev):
        yield dev[tr], dev[te]

def evaluate(data, cols, horizon, final):
    out = []
    for train_dates, test_dates in splits(data, horizon, final):
        train, test = data[data.index.isin(train_dates)], data[data.index.isin(test_dates)]
        fold = test[["symbol", "y"]].copy()
        for name, m in models().items():
            fold[name] = m.fit(train[cols], train["y"]).predict(test[cols])
        out.append(fold)
    return pd.concat(out)

def summarize(res):
    flat = res["y"].abs().groupby(res["symbol"]).mean()
    rows = [{"model": "No change", "mae": res["y"].abs().mean()}]
    for name in models():
        err = (res["y"] - res[name]).abs()
        rows.append({"model": name, "mae": err.mean(),
                     "direction": ((res[name] > 0) == (res["y"] > 0)).mean(),
                     "tickers_beating": f"{(err.groupby(res['symbol']).mean() < flat).sum()}/{len(flat)}"})
    rows.append({"model": "Always up", "direction": (res["y"] > 0).mean()})
    return pd.DataFrame(rows).set_index("model")

def main(final=False):
    tables = []
    for label, symbols, crypto, horizon in (("stocks", STOCKS, False, 5), ("crypto", CRYPTO, True, 7)):
        data, market = dataset(symbols, crypto, horizon)
        own = [c for c in data.columns if c not in market + ["y", "symbol"]]
        for inputs, cols in (("own price only", own), ("plus market", own + market)):
            table = summarize(evaluate(data, cols, horizon, final))
            print(f"\n=== {label}, {inputs} {'(LOCKED YEAR)' if final else ''}\n{table.round(4)}")
            tables.append(table.assign(assets=label, inputs=inputs))
    pd.concat(tables).to_csv("pooled_final.csv" if final else "pooled_dev.csv")

if __name__ == "__main__":
    main("--final" in sys.argv)
"""Can we forecast how much a price will swing over the next week?

python ml/volatility.py           development years
python ml/volatility.py --final   the latest year (run once, at the end)
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from model import features
from pooled import CRYPTO, STOCKS, bars, context, models, splits

def log_vol(x):
    return np.log(np.sqrt(x).clip(lower=1e-4))

def inputs(df, market):
    sq = np.log(df["close"]).diff() ** 2
    x = features(df).join(market)
    for n in (1, 5, 22):
        x[f"rv_{n}"] = log_vol(sq.rolling(n).mean())
    x["ewma"] = log_vol(sq.ewm(alpha=0.06).mean())
    return x, sq

def dataset(symbols, crypto, h):
    market, parts = context(crypto), []
    for s in symbols:
        df = bars(s, crypto)
        x, sq = inputs(df, market)
        x["y"] = log_vol(sq.rolling(h).mean().shift(-h))  # the NEXT h days
        x["move"] = np.log(df["close"].shift(-h) / df["close"])
        x["symbol"] = s
        parts.append(x.dropna(subset=["y", "pos_52w", "rv_22"]))
        print("loaded", s)
    return pd.concat(parts)

@lru_cache(maxsize=None)
def returns(symbol):
    """All daily returns in percent, including the warm-up year the features drop."""
    return (np.log(bars(symbol, symbol in CRYPTO)["close"]).diff() * 100).dropna()

def garch(data, train_end, h):
    """GARCH(1,1) per ticker: parameters from training dates only, then rolled forward."""
    from arch import arch_model
    out = {}
    for s, d in data.groupby("symbol"):
        r = returns(s)
        p = arch_model(r[r.index <= train_end], vol="GARCH", p=1, q=1).fit(disp="off").params
        mu, w, a, b = p["mu"], p["omega"], p["alpha[1]"], p["beta[1]"]
        keep = min(a + b, 0.999)
        long_run = w / (1 - keep)
        e2 = ((r - mu) ** 2).to_numpy()
        var, nxt = long_run, []
        for x in e2:  # tomorrow's variance, using data up to today
            var = w + a * x + b * var
            nxt.append(var)
        decay = np.mean(keep ** np.arange(h))  # average over the next h days
        mean_var = long_run + decay * (np.array(nxt) - long_run)
        out[s] = pd.Series(np.log(np.sqrt(mean_var) / 100), index=r.index).reindex(d.index.sort_values())
    return out

def evaluate(data, h, final):
    cols = [c for c in data.columns if c not in ("y", "move", "symbol")]
    out = []
    for train_dates, test_dates in splits(data, h, final):
        train, test = data[data.index.isin(train_dates)], data[data.index.isin(test_dates)]
        fold = test[["symbol", "y"]].copy()
        # baselines
        fold["Last week"] = test["rv_5"]
        fold["EWMA"] = test["ewma"]
        har = ["rv_1", "rv_5", "rv_22"]
        fold["HAR (linear)"] = LinearRegression().fit(train[har], train["y"]).predict(test[har])
        end = train_dates.max()
        g = garch(data, end, h)
        fold["GARCH"] = np.nan
        fold["GARCH (calibrated)"] = np.nan
        for sym, pred in g.items():
            rows = fold["symbol"] == sym
            # GARCH targets average variance; remove its typical bias, measured on training data
            past = train[train["symbol"] == sym]
            bias = (pred.reindex(past.index) - past["y"]).median()
            fold.loc[rows, "GARCH"] = pred.reindex(fold.index[rows]).to_numpy()
            fold.loc[rows, "GARCH (calibrated)"] = fold.loc[rows, "GARCH"] - bias
        for name, m in models().items():
            fold[name] = m.fit(train[cols], train["y"]).predict(test[cols])
        out.append(fold)
    return pd.concat(out)

def summarize(res):
    names = [c for c in res.columns if c not in ("y", "symbol")]
    errors = res[names].sub(res["y"], axis=0).abs()
    per = errors.groupby(res["symbol"]).mean()
    return pd.DataFrame({"mae_log_vol": errors.mean(),
                         "tickers_beating_HAR": [f"{(per[n] < per['HAR (linear)']).sum()}/{len(per)}"
                                                 for n in names]}, index=names)

# development errors from volatility.py and lstm.py, shown next to each model
ERRORS = {False: {"Last week": 0.4659, "HAR": 0.3767, "Ridge": 0.3655, "LSTM": 0.3693},
          True: {"Last week": 0.5062, "HAR": 0.3996, "Ridge": 0.4058, "LSTM": 0.4063}}
HAR_COLS = ["rv_1", "rv_5", "rv_22"]

@lru_cache(maxsize=4)
def trained(crypto, day):
    """Fit once a day. Each model gets its own band width from past moves."""
    h = 7 if crypto else 5
    data = dataset(CRYPTO if crypto else STOCKS, crypto, h)
    every = [c for c in data.columns if c not in ("y", "move", "symbol")]
    size = data["move"].abs() / np.sqrt(h)
    fitted = {"Last week": (None, ["rv_5"], float((size / np.exp(data["rv_5"])).quantile(0.8)))}
    for name, m, cols in (("HAR", LinearRegression(), HAR_COLS), ("Ridge", models()["Ridge"], every)):
        m.fit(data[cols], data["y"])
        fitted[name] = (m, cols, float((size / np.exp(m.predict(data[cols]))).quantile(0.8)))
    return fitted, context(crypto)

def lstm_forecast(x, crypto):
    """(log volatility, band width) from the saved LSTM, or None if unavailable."""
    path = Path(__file__).with_name(f"lstm_{'crypto' if crypto else 'stocks'}.pt")
    if not path.exists():
        return None
    try:
        import torch
        from lstm import WINDOW, Net
        saved = torch.load(path, weights_only=True)
        window = x[saved["cols"]].tail(WINDOW).to_numpy("float32")
        if len(window) < WINDOW:
            return None
        scaled = (window - saved["mean"].numpy()) / saved["std"].numpy()
        batch = torch.from_numpy(np.nan_to_num(scaled).astype("float32"))[None]
        preds = []
        for state in saved["states"]:
            net = Net(len(saved["cols"]))
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                preds.append(net(batch).item())
        return float(np.mean(preds)) * saved["y_std"] + saved["y_mean"], saved["k"]
    except Exception as e:
        print("LSTM unavailable:", e)
        return None

def swing(symbol, crypto):
    h = 7 if crypto else 5
    fitted, market = trained(crypto, str(pd.Timestamp.now().date()))
    x, _ = inputs(bars(symbol, crypto), market)
    x = x.dropna(subset=["rv_22"])
    last = x.iloc[[-1]]
    preds = {name: (float(last["rv_5"].iloc[0] if m is None else m.predict(last[cols])[0]), k)
             for name, (m, cols, k) in fitted.items()}
    lstm = lstm_forecast(x, crypto)
    if lstm:
        preds["LSTM"] = lstm
    width = {n: float(np.expm1(k * np.exp(p) * np.sqrt(h))) for n, (p, k) in preds.items()}
    main_model = "HAR" if crypto else "Ridge"
    usual = float(np.exp(last["rv_22"].iloc[0]))
    return {"swing": width[main_model], "vs_month": float(np.exp(preds[main_model][0])) / usual - 1,
            "model": main_model, "tested": symbol.upper() in (CRYPTO if crypto else STOCKS),
            "models": [{"model": n, "swing": w, "error": ERRORS[crypto][n]} for n, w in width.items()]}

def main(final=False):
    tables = []
    for label, symbols, crypto, h in (("stocks", STOCKS, False, 5), ("crypto", CRYPTO, True, 7)):
        table = summarize(evaluate(dataset(symbols, crypto, h), h, final))
        print(f"\n=== {label} {'(LATEST YEAR)' if final else ''}\n{table.round(4)}")
        tables.append(table.assign(assets=label))
    pd.concat(tables).to_csv("volatility_final.csv" if final else "volatility_dev.csv")

if __name__ == "__main__":
    main("--final" in sys.argv)
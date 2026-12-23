"""Forecast the h-bar forward log return and test it walk-forward."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

COST = 0.001  # 10 bps per round trip

def features(df):
    c, v = df["close"], df["volume"]
    r = np.log(c).diff()
    f = pd.DataFrame(index=df.index)
    for n in (1, 5, 10, 20):
        f[f"ret_{n}"] = np.log(c / c.shift(n))
    for n in (10, 20):
        f[f"vol_{n}"] = r.rolling(n).std()
    up, down = r.clip(lower=0).rolling(14).mean(), (-r.clip(upper=0)).rolling(14).mean()
    f["rsi"] = up / (up + down)
    for n in (20, 50):
        f[f"ma_{n}"] = c / c.rolling(n).mean() - 1
    f["vol_z"] = (v - v.rolling(20).mean()) / v.rolling(20).std()
    hi, lo = c.rolling(252).max(), c.rolling(252).min()
    f["pos_52w"] = (c - lo) / (hi - lo)
    return f.replace([np.inf, -np.inf], np.nan)

def _fit(X, y, q):
    return HistGradientBoostingRegressor(
        loss="quantile", quantile=q, max_depth=3, learning_rate=0.03,
        max_iter=150, min_samples_leaf=30, random_state=0).fit(X, y)

def challengers():
    return {"Ridge": make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=10)),
            "Random forest": make_pipeline(SimpleImputer(), RandomForestRegressor(
                n_estimators=100, min_samples_leaf=30, random_state=0))}

def run(df, horizon):
    X = features(df)
    y = np.log(df["close"].shift(-horizon) / df["close"])
    known = y.notna() & X["pos_52w"].notna()
    Xk, yk = X[known], y[known]
    if len(Xk) < 400:
        raise ValueError("Not enough history (need about 2.5 years)")

    folds = []
    # gap=horizon stops training labels from overlapping the test window
    for tr, te in TimeSeriesSplit(n_splits=5, gap=horizon).split(Xk):
        lo, mid, hi = (_fit(Xk.iloc[tr], yk.iloc[tr], q).predict(Xk.iloc[te])
                       for q in (0.1, 0.5, 0.9))
        extra = {n: m.fit(Xk.iloc[tr], yk.iloc[tr]).predict(Xk.iloc[te])
                 for n, m in challengers().items()}
        folds.append(pd.DataFrame({**extra, "y": yk.iloc[te], "pred": mid, "lo": lo, "hi": hi,
                                   "momentum": np.log(df["close"] / df["close"].shift(horizon)).loc[Xk.index[te]]}))
    bt = pd.concat(folds)

    mae = lambda p: float(np.mean(np.abs(bt["y"] - p)))
    metrics = {
        "mae_model": mae(bt["pred"]), "mae_flat": mae(0), "mae_momentum": mae(bt["momentum"]),
        "direction": float(np.mean((bt["pred"] > 0) == (bt["y"] > 0))),
        "always_up": float(np.mean(bt["y"] > 0)),
        "coverage": float(np.mean((bt["y"] >= bt["lo"]) & (bt["y"] <= bt["hi"]))),
    }

    preds = {"Gradient boosting": bt["pred"], "Ridge": bt["Ridge"],
             "Random forest": bt["Random forest"], "No change": bt["pred"] * 0,
             "Momentum": bt["momentum"]}
    comparison = [{"model": n, "mae": mae(p),
                   "direction": None if n == "No change" else float(np.mean((p > 0) == (bt["y"] > 0)))}
                  for n, p in preds.items()]

    # non-overlapping trades: long when predicted return beats costs, else cash
    t = bt.iloc[::horizon]
    simple = np.expm1(t["y"])
    equity = pd.DataFrame({
        "strategy": (1 + np.where(t["pred"] > COST, simple - COST, 0)).cumprod(),
        "buy_and_hold": (1 + simple).cumprod()}, index=t.index)

    latest = X.iloc[[-1]]
    price = float(df["close"].iloc[-1])
    q = sorted(float(_fit(Xk, yk, a).predict(latest)[0]) for a in (0.1, 0.5, 0.9))
    low, base, high = (price * float(np.exp(v)) for v in q)

    # what each model predicts today, so they can be compared side by side
    logs = {"Gradient boosting": q[1], "No change": 0.0,
            "Momentum": float(np.log(price / df["close"].iloc[-1 - horizon]))}
    for n, m in challengers().items():
        logs[n] = float(m.fit(Xk, yk).predict(latest)[0])
    for row in comparison:
        row["price"] = price * float(np.exp(logs[row["model"]]))

    has_edge = (metrics["mae_model"] < metrics["mae_flat"]
                and metrics["direction"] > metrics["always_up"])
    if not has_edge:
        signal = "NO EDGE"
    elif q[1] > COST:
        signal = "BUY"
    elif q[1] < -COST:
        signal = "AVOID"
    else:
        signal = "HOLD"
    return {"price": price, "low": low, "base": base, "high": high,
            "signal": signal, "metrics": metrics, "equity": equity, "comparison": comparison}
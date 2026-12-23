"""LSTM for next-week volatility, scored like HAR and ridge.

pip install torch
python ml/lstm.py            development years
python ml/lstm.py --final    latest year (already seen by other models: indicative only)
"""
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.linear_model import LinearRegression

from ablation import HAR, interval
from model import challengers
from pooled import CRYPTO, STOCKS, splits
from volatility import dataset

WINDOW, SEEDS = 22, (0, 1, 2)

class Net(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.lstm = nn.LSTM(n, 32, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(32, 1))

    def forward(self, x):
        return self.out(self.lstm(x)[0][:, -1]).squeeze(-1)

def sequences(data, cols):
    """For each row, the last WINDOW days of the same ticker (never the future)."""
    X = np.full((len(data), WINDOW, len(cols)), np.nan, dtype="float32")
    ok = np.zeros(len(data), bool)
    for s in data["symbol"].unique():
        rows = np.flatnonzero(data["symbol"].to_numpy() == s)  # already in date order
        values = data[cols].to_numpy("float32")[rows]
        for j in range(WINDOW - 1, len(rows)):
            X[rows[j]] = values[j - WINDOW + 1: j + 1]
            ok[rows[j]] = True
    return X, ok

def train_one(Xf, yf, Xv, yv, seed):
    torch.manual_seed(seed)
    net = Net(Xf.shape[2])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    best, state, bad = np.inf, None, 0
    for _ in range(40):
        net.train()
        for b in torch.randperm(len(Xf)).split(128):
            opt.zero_grad()
            nn.functional.l1_loss(net(Xf[b]), yf[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val = nn.functional.l1_loss(net(Xv), yv).item()
        if val < best:
            best, bad = val, 0
            state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad == 5:  # stop when validation stops improving
                break
    net.load_state_dict(state)
    return net.eval()

def evaluate(data, h, final):
    cols = [c for c in data.columns if c not in ("y", "move", "symbol")]
    X, ok = sequences(data, cols)
    out = []
    for i, (tr, te) in enumerate(splits(data, h, final), 1):
        train, test = data.index.isin(tr), data.index.isin(te)
        cut = int(len(tr) * 0.85)  # latest 15% of training dates decide when to stop
        fit, val = data.index.isin(tr[:cut - h]) & ok, data.index.isin(tr[cut:]) & ok
        # scaling comes from the fitting rows only
        mean = data.loc[fit, cols].mean().to_numpy("float32")
        std = data.loc[fit, cols].std().to_numpy("float32") + 1e-8
        y_mean, y_std = data.loc[fit, "y"].mean(), data.loc[fit, "y"].std()
        tensor = lambda m: torch.from_numpy(np.nan_to_num((X[m] - mean) / std))
        target = lambda m: torch.tensor(((data.loc[m, "y"] - y_mean) / y_std).to_numpy("float32"))

        fold = data.loc[test, ["y"]].copy()
        fold["HAR"] = LinearRegression().fit(data.loc[train, HAR], data.loc[train, "y"]).predict(data.loc[test, HAR])
        ridge = challengers()["Ridge"].fit(data.loc[train, cols], data.loc[train, "y"])
        fold["Ridge"] = ridge.predict(data.loc[test, cols])
        for seed in SEEDS:
            net = train_one(tensor(fit), target(fit), tensor(val), target(val), seed)
            with torch.no_grad():
                fold[f"LSTM seed {seed}"] = net(tensor(test)).numpy() * y_std + y_mean
        fold["LSTM average"] = fold[[f"LSTM seed {s}" for s in SEEDS]].mean(axis=1)
        out.append(fold)
        print("finished period", i)
    return pd.concat(out)

def main(final=False):
    tables = []
    for label, symbols, crypto, h in (("stocks", STOCKS, False, 5), ("crypto", CRYPTO, True, 7)):
        res = evaluate(dataset(symbols, crypto, h), h, final)
        errors = res.drop(columns="y").sub(res["y"], axis=0).abs()
        daily = errors.groupby(level=0).mean()
        rows = []
        for name in errors.columns:
            lo, hi = interval(daily[name] - daily["HAR"]) if name != "HAR" else (np.nan, np.nan)
            rows.append({"model": name, "mae": errors[name].mean(),
                         "minus_HAR": errors[name].mean() - errors["HAR"].mean(),
                         "low_95": lo, "high_95": hi})
        table = pd.DataFrame(rows).set_index("model")
        print(f"\n=== {label}{' (LATEST YEAR)' if final else ''}\n{table.round(4).to_string()}")
        tables.append(table.assign(assets=label))
    pd.concat(tables).to_csv("lstm_final.csv" if final else "lstm_dev.csv")

if __name__ == "__main__":
    main("--final" in sys.argv)
"""Train the LSTM once and save it for the app:  python ml/train_lstm.py"""
from pathlib import Path

import numpy as np
import torch

from lstm import SEEDS, sequences, train_one
from pooled import CRYPTO, STOCKS
from volatility import dataset

for name, symbols, crypto, h in (("stocks", STOCKS, False, 5), ("crypto", CRYPTO, True, 7)):
    data = dataset(symbols, crypto, h)
    cols = [c for c in data.columns if c not in ("y", "move", "symbol")]
    X, ok = sequences(data, cols)
    dates = np.sort(data.index.unique())
    cut = int(len(dates) * 0.85)  # latest 15% decides when to stop
    fit, val = data.index.isin(dates[:cut - h]) & ok, data.index.isin(dates[cut:]) & ok
    mean = data.loc[fit, cols].mean().to_numpy("float32")
    std = data.loc[fit, cols].std().to_numpy("float32") + 1e-8
    y_mean, y_std = float(data.loc[fit, "y"].mean()), float(data.loc[fit, "y"].std())
    tensor = lambda m: torch.from_numpy(np.nan_to_num((X[m] - mean) / std))
    target = lambda m: torch.tensor(((data.loc[m, "y"] - y_mean) / y_std).to_numpy("float32"))
    nets = [train_one(tensor(fit), target(fit), tensor(val), target(val), s) for s in SEEDS]
    with torch.no_grad():
        pred = sum(n(tensor(ok)).numpy() for n in nets) / len(nets) * y_std + y_mean
    # same band rule as the other models: 8 in 10 past moves inside
    k = float(np.quantile(np.abs(data.loc[ok, "move"]) / (np.exp(pred) * np.sqrt(h)), 0.8))
    torch.save({"states": [n.state_dict() for n in nets], "cols": cols, "k": k,
                "mean": torch.from_numpy(mean), "std": torch.from_numpy(std),
                "y_mean": y_mean, "y_std": y_std},
               Path(__file__).with_name(f"lstm_{name}.pt"))
    print("saved", name)
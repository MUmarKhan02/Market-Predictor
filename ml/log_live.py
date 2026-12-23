"""Record forecasts before the outcome is known, then score them later.

Run once a week, on the same day:  python ml/log_live.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from model import challengers
from pooled import CRYPTO, STOCKS, bars, context
from volatility import dataset, inputs, log_vol

LOG = Path(__file__).with_name("live_log.csv")
MODELS = ["Last week", "HAR", "Ridge"]
HAR = ["rv_1", "rv_5", "rv_22"]

def new_forecasts(symbols, crypto, h, logged):
    data, market = dataset(symbols, crypto, h), context(crypto)
    cols = [c for c in data.columns if c not in ("y", "move", "symbol")]
    har = LinearRegression().fit(data[HAR], data["y"])
    ridge = challengers()["Ridge"].fit(data[cols], data["y"])
    rows = []
    for s in symbols:
        x, _ = inputs(bars(s, crypto), market)
        last = x.iloc[[-1]]
        as_of = last.index[0].date().isoformat()
        if (s, as_of) in logged:  # never overwrite an earlier forecast
            continue
        rows.append({"logged_at": pd.Timestamp.now().isoformat(timespec="seconds"),
                     "symbol": s, "as_of": as_of, "days": h,
                     "Last week": last["rv_5"].iloc[0], "HAR": har.predict(last[HAR])[0],
                     "Ridge": ridge.predict(last[cols])[0], "actual": np.nan})
    return rows

def score(log):
    """Fill in what happened, once the whole window has passed."""
    for symbol, group in log[log["actual"].isna()].groupby("symbol"):
        sq = np.log(bars(symbol, symbol in CRYPTO)["close"]).diff() ** 2
        for i, row in group.iterrows():
            after = sq[sq.index > pd.Timestamp(row["as_of"])].iloc[: int(row["days"])]
            if len(after) == row["days"]:
                log.loc[i, "actual"] = log_vol(pd.Series([after.mean()])).iloc[0]

def main():
    log = pd.read_csv(LOG) if LOG.exists() else pd.DataFrame()
    if len(log):
        score(log)
    logged = set(zip(log["symbol"], log["as_of"])) if len(log) else set()
    rows = new_forecasts(STOCKS, False, 5, logged) + new_forecasts(CRYPTO, True, 7, logged)
    log = pd.concat([log, pd.DataFrame(rows)], ignore_index=True)
    log.to_csv(LOG, index=False)
    print(f"\nadded {len(rows)} forecasts, {log['actual'].notna().sum()} scored so far")

    done = log.dropna(subset=["actual"])
    for label, part in (("stocks", done[~done["symbol"].isin(CRYPTO)]),
                        ("crypto", done[done["symbol"].isin(CRYPTO)])):
        if len(part):
            print(f"\n{label}: average error over {part['as_of'].nunique()} logged dates")
            print(part[MODELS].sub(part["actual"], axis=0).abs().mean().round(4).to_string())

if __name__ == "__main__":
    main()
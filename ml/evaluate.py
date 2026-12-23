"""Compare all models across many tickers: python ml/evaluate.py"""
import pandas as pd
from data import fetch_bars
from model import run

STOCKS = "AAPL MSFT NVDA AMZN GOOGL META TSLA AMD JPM XOM KO SPY".split()
CRYPTO = "BTC ETH SOL XRP ADA DOGE".split()

rows = []
for symbol in STOCKS + CRYPTO:
    crypto = symbol in CRYPTO
    try:
        res = run(fetch_bars(symbol, crypto), 7 if crypto else 5)
    except Exception as e:
        print(f"skipped {symbol}: {e}")
        continue
    flat = next(r["mae"] for r in res["comparison"] if r["model"] == "No change")
    rows += [{"symbol": symbol, **r, "beats_no_change": r["mae"] < flat} for r in res["comparison"]]
    print("done", symbol)

df = pd.DataFrame(rows)
df.to_csv("evaluation.csv", index=False)
print(df.groupby("model")[["mae", "direction", "beats_no_change"]].mean().round(4))

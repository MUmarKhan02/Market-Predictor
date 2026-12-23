"""Daily bars from Yahoo Finance via yfinance (unofficial, no key)."""
import pandas as pd
import yfinance as yf

def fetch_bars(symbol, is_crypto, years=6):
    if is_crypto and "-" not in symbol:
        symbol = f"{symbol}-USD"
    df = yf.Ticker(symbol).history(period=f"{years}y", interval="1d", auto_adjust=True)
    if df.empty:
        raise ValueError(f"No data for {symbol} (check the ticker, or Yahoo is throttling)")
    df = df.rename(columns={"Close": "close", "Volume": "volume"})[["close", "volume"]]
    today = pd.Timestamp.now(tz=df.index.tz).date()
    return df[df.index.date < today].dropna()  # drop today's unfinished bar

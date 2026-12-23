import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from data import fetch_bars
from model import run
from volatility import swing

app = FastAPI()
SYM = Query(pattern=r"^[A-Za-z0-9.\-]{1,12}$")

def bars(symbol, crypto):
    try:
        return fetch_bars(symbol.upper(), crypto)
    except Exception as e:
        raise HTTPException(404, str(e))

@app.get("/search")
def search(q: str = Query(min_length=1, max_length=40), crypto: bool = False):
    try:
        quotes = yf.Search(q, max_results=25, news_count=0).quotes
    except Exception:
        raise HTTPException(502, "Yahoo search is unavailable")
    kinds = {"CRYPTOCURRENCY"} if crypto else {"EQUITY", "ETF"}
    out = []
    for x in quotes:
        symbol = x.get("symbol", "")
        if x.get("quoteType") not in kinds or (crypto and not symbol.endswith("-USD")):
            continue
        out.append({"symbol": symbol.removesuffix("-USD") if crypto else symbol,
                    "name": x.get("shortname") or x.get("longname") or symbol,
                    "exchange": x.get("exchDisp", "")})
    return out[:8]

@app.get("/volatility")
def volatility(symbol: str = SYM, crypto: bool = False):
    try:
        return swing(symbol.upper(), crypto)
    except Exception:
        raise HTTPException(422, "Not enough data to estimate the swing")

@app.get("/asset")
def asset(symbol: str = SYM, crypto: bool = False):
    c = bars(symbol, crypto)["close"]
    try:
        info = yf.Ticker(f"{symbol}-USD" if crypto else symbol).info
    except Exception:
        info = {}
    year = c.tail(365 if crypto else 252)
    cap = info.get("marketCap")
    d = c.to_frame("price")
    d["ma20"] = c.rolling(20).mean()
    move = c.diff()
    up, down = move.clip(lower=0).rolling(14).mean(), (-move.clip(upper=0)).rolling(14).mean()
    d["rsi"] = 100 * up / (up + down)
    d = d.tail(120)
    history = [{"date": i.strftime("%b %d"), **{k: None if v != v else float(v) for k, v in r.items()}}
               for i, r in d.iterrows()]
    return {"valid": True, "currency": info.get("currency") or "USD", "ticker": symbol.upper(), "name": info.get("shortName") or symbol.upper(),
            "currentPrice": float(c.iloc[-1]), "previousClose": float(c.iloc[-2]),
            "weekHigh52": float(year.max()), "weekLow52": float(year.min()),
            "marketCap": f"{cap / 1e9:.1f}B" if cap else "",
            "sector": "Cryptocurrency" if crypto else info.get("sector", ""),
            "volatility": float(c.pct_change().tail(60).std()),
            "history": history}

@app.get("/predict")
def predict(symbol: str = SYM, crypto: bool = False, steps: int = Query(5, ge=1, le=60)):
    try:
        r = run(bars(symbol, crypto), steps)
    except ValueError as e:
        raise HTTPException(422, str(e))
    p, cov = r["price"], r["metrics"]["coverage"]
    # one h-step forecast; the path between is interpolated, range widens with sqrt(time)
    preds = []
    for i in range(1, steps + 1):
        t = i / steps
        mid = p * (r["base"] / p) ** t
        preds.append({"price": mid, "lower": mid - (r["base"] - r["low"]) * t ** 0.5,
                      "upper": mid + (r["high"] - r["base"]) * t ** 0.5, "confidence": cov})
    equity = [{"date": i.strftime("%b %y"), "strategy": float(a), "hold": float(b)}
              for i, a, b in r["equity"].itertuples()]
    return {"predictions": preds, "metrics": r["metrics"], "signal": r["signal"],
            "comparison": r["comparison"], "equity": equity}
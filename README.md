# Market Predictor

Can daily market data forecast next week's **price direction** or **volatility** for stocks and crypto?

**Short answer:** direction, not reliably. Volatility, yes, though complex models added little or nothing over a simple one.

## Setup

- **Data:** daily bars from Yahoo Finance (`yfinance`), about 6 years.
- **Universe:** 12 US stocks and ETFs (AAPL MSFT NVDA AMZN GOOGL META TSLA AMD JPM XOM KO SPY) and 6 coins (BTC ETH SOL XRP ADA DOGE).
- **Horizon:** 5 trading days (stocks), 7 days (crypto).
- **Evaluation:** 5-fold walk-forward, split by date, with a gap equal to the horizon. The latest year was held out for the pooled experiments.
- **Metric:** mean absolute error (MAE) of the log return or log volatility. Lower is better.

## 1. Return direction

| Experiment (development)     | No change  | Best ML |
| ---------------------------- | ---------- | ------- |
| One model per ticker, all 18 | **0.0481** | 0.0530  |
| Pooled, stocks               | **0.0354** | 0.0363  |
| Pooled, crypto               | **0.0775** | 0.0805  |

- Adding market context (SPY, VIX or BTC) made every pooled model worse in development.
- On the held-out year the best ML models roughly tied "no change": stocks 0.0381 vs 0.0381, crypto 0.0635 vs 0.0637.

## 2. Volatility

| Model (development)    | Stocks     | Crypto     |
| ---------------------- | ---------- | ---------- |
| Last week              | 0.4659     | 0.5062     |
| EWMA                   | 0.3987     | 0.4253     |
| HAR                    | 0.3767     | **0.3996** |
| GARCH(1,1)             | 0.4280     | 0.5083     |
| GARCH, bias-calibrated | 0.3722     | 0.4058     |
| Ridge                  | **0.3655** | 0.4058     |
| Gradient boosting      | 0.3713     | 0.4109     |
| Random forest          | 0.3710     | 0.4182     |
| LSTM, 3-seed average   | 0.3693     | 0.4063     |

**Latest year** (GARCH and LSTM were not scored on it):

| Model             | Stocks     | Crypto     |
| ----------------- | ---------- | ---------- |
| Last week         | 0.4863     | 0.5421     |
| HAR               | 0.3919     | 0.4031     |
| Ridge             | **0.3794** | **0.3982** |
| Gradient boosting | 0.3869     | 0.3984     |

The app's headline estimate uses **ridge for stocks and HAR for crypto**, chosen on development data before the latest-year run.

### Is ridge's edge over HAR real?

Stocks, development data. Ranges are 95% block bootstrap intervals of the MAE difference from HAR; negative is better.

| Variant                | Difference | 95% range          |
| ---------------------- | ---------- | ------------------ |
| Ridge, all inputs      | -0.0112    | -0.0240 to 0.0014  |
| Ridge, no VIX          | -0.0099    | -0.0216 to 0.0013  |
| Ridge, no market data  | -0.0087    | -0.0194 to 0.0019  |
| Ridge, HAR inputs only | 0.0000     | -0.0000 to 0.0001  |
| HAR + VIX              | -0.0070    | -0.0141 to -0.0003 |

Ridge's gain is **not statistically clear**. It comes mostly from extra price and volume inputs, not from the ridge method. The LSTM's gain over HAR (-0.0074, range -0.0161 to 0.0001) is not clear either.

## Limitations

- Tickers were hand-picked from large, surviving names, so results may not carry over to others.
- The latest year had already been used for the return experiments before the volatility ones, so it is not a fully fresh test.
- GARCH was given more price history after its first result looked badly off.
- Several models were compared, and the intervals do not correct for that.
- No data snapshot is saved. Yahoo revises adjusted prices, so reruns can differ slightly.
- The app's swing range is calibrated on past data and its coverage has not been tested out of sample.
- Educational project, not financial advice.

## Live forecasts

`ml/live_log.csv` records Last week, HAR and ridge forecasts before outcomes are known. It started on 2026-12-23. The first batch uses data through 2026-12-21, so one day of its window had already passed when it was logged. No conclusions until at least 8 to 12 weeks are scored.

## Run it

```
pip install -r ml/requirements.txt
pip install torch                 # for the LSTM
python ml/train_lstm.py           # once
python -m uvicorn api:app --app-dir ml --port 8000
```

In a second terminal:

```
npm install
npm run dev
```

Open http://localhost:3000. No API keys are needed.

## Reproduce

| Script             | What it does                                           |
| ------------------ | ------------------------------------------------------ |
| `ml/evaluate.py`   | Return models, one per ticker                          |
| `ml/pooled.py`     | Pooled return models (`--final` for the held-out year) |
| `ml/volatility.py` | Volatility models (`--final` for the latest year)      |
| `ml/ablation.py`   | Ablation and confidence intervals                      |
| `ml/lstm.py`       | LSTM evaluation                                        |
| `ml/log_live.py`   | Log and score live forecasts (weekly)                  |

**Stack:** Next.js, React, Recharts, FastAPI, scikit-learn, PyTorch, arch.

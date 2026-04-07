# SPY Multi-Index OLS Predictor
### Quant Freshman Project — Multi-Index Regression Strategy

A signal-based trading strategy using OLS regression on world equity indices
to predict next-day SPY open movement. Built with Python, Flask, and Chart.js.

---

## Project Structure

```
spy_predictor/
├── backtest.py          ← Core quant engine (show this to recruiters)
├── app.py               ← Flask API server
├── requirements.txt     ← Python dependencies
├── templates/
│   └── index.html       ← Dashboard frontend
└── README.md
```

---

## Quickstart

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the server
```bash
python app.py
```

### 3. Open your browser
```
http://localhost:5000
```

On first run the server downloads ~6 years of data from yfinance
and fits the OLS model. This takes about 20–40 seconds.
After that, results are cached until you hit "refresh".

---

## How it works

### Data (`backtest.py → download_data`)
- Downloads daily OHLCV from yfinance for 9 indices:
  SPY, Nikkei, HSI, DAX, CAC40, All Ords, S&P500, DJI, NASDAQ
- Constructs features:
  - Overnight moves (open-to-open) for US indices
  - Intraday moves (close-to-open) for Asian/European indices
  - SPY lag-1 return as an autoregressive feature

### Model (`backtest.py → fit_model`)
- OLS regression via `statsmodels.formula.api.ols`
- Formula: `spy ~ nikkei + hsi + dax + cac40 + aord + sp500 + dji + nasdaq + spy_lag1`
- Train/test split: last 2000 days → 1000 train, 1000 test

### Strategy (`backtest.py → run_strategy`)
- If predicted return > 0 → BUY (order = +1)
- If predicted return < 0 → SHORT (order = -1)
- Daily P&L = order × actual SPY return

### Metrics
| Metric           | Description                              |
|------------------|------------------------------------------|
| Sharpe Ratio     | Annualized: √252 × mean / std of log-ret |
| Adjusted R²      | OLS fit quality on test set              |
| RMSE             | Root mean squared prediction error       |
| Max Drawdown     | Worst peak-to-trough loss                |
| Direction Acc.   | % of days the sign of prediction matched |

---

## API Endpoints

| Method | Endpoint       | Description                        |
|--------|----------------|------------------------------------|
| POST   | `/api/run`     | Run backtest (optional feature list in body) |
| POST   | `/api/refresh` | Clear cache + re-download data     |
| GET    | `/api/features`| List all available feature keys    |

**Example: run with custom features**
```bash
curl -X POST http://localhost:5000/api/run \
  -H "Content-Type: application/json" \
  -d '{"features": ["nikkei", "dax", "hsi", "spy_lag1"]}'
```

---

## Key concepts demonstrated
- Feature engineering from raw OHLCV data
- OLS regression with `statsmodels` (coefficients, p-values, R²)
- Walk-forward train/test split
- Signal-based strategy evaluation
- Sharpe ratio, max drawdown, RMSE
- Flask REST API
- Interactive frontend with Chart.js

---

## Disclaimer
This is an educational project. Past performance does not guarantee future returns.
Do not use this for real trading decisions.

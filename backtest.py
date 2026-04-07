"""
backtest.py — SPY Multi-Index OLS Predictor
============================================
Core quant engine. Downloads world index data via yfinance,
builds features, fits an OLS regression, runs a signal-based
strategy, and returns all metrics + time-series results.

Run standalone:
    python backtest.py

Or import into app.py:
    from backtest import run_backtest
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import yfinance as yf
from scipy import stats
from datetime import datetime, timedelta


# ── INDEX TICKERS ────────────────────────────────────────────────────────────
TICKERS = {
    "spy":    "SPY",
    "nikkei": "^N225",
    "hsi":    "^HSI",
    "dax":    "^GDAXI",
    "cac40":  "^FCHI",
    "aord":   "^AORD",
    "sp500":  "^GSPC",
    "dji":    "^DJI",
    "nasdaq": "^IXIC",
}

FEATURE_LABELS = {
    "spy_lag1": "SPY Lag-1",
    "nikkei":   "Nikkei 225",
    "hsi":      "Hang Seng",
    "dax":      "DAX",
    "cac40":    "CAC 40",
    "aord":     "All Ords",
    "sp500":    "S&P 500",
    "dji":      "Dow Jones",
    "nasdaq":   "NASDAQ",
}


# ── DATA DOWNLOAD ─────────────────────────────────────────────────────────────
def download_data(years: int = 6) -> pd.DataFrame:
    """Download OHLCV for all tickers and return a clean panel DataFrame."""
    end   = datetime.today()
    start = end - timedelta(days=365 * years)

    raw = {}
    for name, ticker in TICKERS.items():
        try:
            df = yf.download(ticker, start=start, end=end,
                             auto_adjust=True, progress=False)
            if df.empty:
                raise ValueError(f"No data for {ticker}")
            raw[name] = df
        except Exception as e:
            print(f"  [warn] {ticker}: {e}")

    # Build indicator panel (timezone-aware index → normalise)
    spy    = raw["spy"]
    panel  = pd.DataFrame(index=spy.index)

    # Target: tomorrow's SPY open – today's SPY open
    panel["spy"]      = spy["Open"].shift(-1) - spy["Open"]
    panel["spy_lag1"] = panel["spy"].shift(1)
    panel["price"]    = spy["Open"]

    # Overnight moves for US indices (open-to-open)
    for key in ("sp500", "nasdaq", "dji"):
        if key in raw:
            panel[key] = raw[key]["Open"] - raw[key]["Open"].shift(1)

    # Intraday moves for overnight indices (close-to-open gap proxy)
    for key in ("nikkei", "hsi", "aord", "dax", "cac40"):
        if key in raw:
            panel[key] = raw[key]["Close"] - raw[key]["Open"]

    panel = panel.ffill().dropna()
    return panel


# ── TRAIN / TEST SPLIT ───────────────────────────────────────────────────────
def split(panel: pd.DataFrame, test_size: int = 1000):
    train_size = len(panel) - test_size
    if train_size < 500:
        raise ValueError("Not enough training data. Reduce test_size or increase years.")
    train = panel.iloc[-len(panel):-test_size].copy()
    test  = panel.iloc[-test_size:].copy()
    return train, test


# ── OLS MODEL ────────────────────────────────────────────────────────────────
def fit_model(train: pd.DataFrame, features: list[str]) -> object:
    formula = "spy ~ " + " + ".join(features)
    model   = smf.ols(formula=formula, data=train).fit()
    return model


# ── EVALUATION METRICS ───────────────────────────────────────────────────────
def adjusted_r2(data: pd.DataFrame, model, k: int) -> tuple[float, float]:
    yhat = model.predict(data)
    y    = data["spy"]
    sst  = ((y - y.mean()) ** 2).sum()
    sse  = ((y - yhat) ** 2).sum()
    ssr  = ((yhat - y.mean()) ** 2).sum()
    n    = len(y)
    r2   = ssr / sst
    adj  = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    rmse = (sse / (n - k - 1)) ** 0.5
    return round(adj, 4), round(rmse, 4)


def sharpe_ratio(wealth: pd.Series) -> float:
    log_ret = (np.log(wealth) - np.log(wealth.shift(1))).dropna()
    if log_ret.std() == 0:
        return 0.0
    return round((252 ** 0.5) * log_ret.mean() / log_ret.std(ddof=1), 4)


def max_drawdown(wealth: pd.Series) -> float:
    peak = wealth.cummax()
    dd   = (peak - wealth) / peak
    return round(float(dd.max()), 4)


def direction_accuracy(actual: pd.Series, predicted: pd.Series) -> float:
    match = np.sign(actual) == np.sign(predicted)
    return round(float(match.mean()), 4)


# ── STRATEGY ─────────────────────────────────────────────────────────────────
def run_strategy(data: pd.DataFrame, starting_price: float) -> pd.DataFrame:
    data = data.copy()
    data["order"]  = data["predicted_y"].apply(lambda x: 1 if x > 0 else -1)
    data["profit"] = data["spy"] * data["order"]
    data["wealth"] = data["profit"].cumsum() + starting_price
    data["peak"]   = data["wealth"].cummax()
    return data


# ── FULL BACKTEST ─────────────────────────────────────────────────────────────
def run_backtest(features: list[str] | None = None, test_size: int = 1000) -> dict:
    """
    Main entry point. Returns a dict with:
      - metrics        : Sharpe, R², RMSE, MDD, direction accuracy
      - train_results  : daily predicted/actual/wealth for train set
      - test_results   : daily predicted/actual/wealth for test set
      - correlations   : each feature's Pearson correlation with SPY
      - model_summary  : OLS summary text
      - feature_pvalues: p-value per feature
    """
    print("Downloading market data...")
    panel = download_data()

    default_features = [f for f in FEATURE_LABELS if f in panel.columns]
    features = features or default_features

    # Validate requested features exist
    features = [f for f in features if f in panel.columns]
    if not features:
        raise ValueError("No valid features found in panel.")

    print(f"Features: {features}")
    print(f"Panel shape: {panel.shape}")

    train, test = split(panel, test_size=min(test_size, len(panel) // 3))

    print("Fitting OLS model...")
    model = fit_model(train, features)

    train["predicted_y"] = model.predict(train)
    test["predicted_y"]  = model.predict(test)

    # Strategy
    train = run_strategy(train, float(train["price"].iloc[0]))
    test  = run_strategy(test,  float(test["price"].iloc[0]))

    # Metrics
    train_r2, train_rmse = adjusted_r2(train, model, len(features))
    test_r2,  test_rmse  = adjusted_r2(test,  model, len(features))

    train_sharpe = sharpe_ratio(train["wealth"])
    test_sharpe  = sharpe_ratio(test["wealth"])

    train_mdd = max_drawdown(train["wealth"])
    test_mdd  = max_drawdown(test["wealth"])

    train_acc = direction_accuracy(train["spy"], train["predicted_y"])
    test_acc  = direction_accuracy(test["spy"],  test["predicted_y"])

    # Buy-and-hold baseline
    test["bh_wealth"] = test["spy"].cumsum() + float(test["price"].iloc[0])

    # Correlations
    corr_series = train[features + ["spy"]].corr()["spy"].drop("spy")
    correlations = [
        {
            "feature": f,
            "label":   FEATURE_LABELS.get(f, f),
            "corr":    round(float(corr_series.get(f, 0)), 4),
        }
        for f in features
    ]
    correlations.sort(key=lambda x: abs(x["corr"]), reverse=True)

    # p-values per feature
    pvalues = {
        f: round(float(model.pvalues.get(f, 1.0)), 4)
        for f in features
    }

    # Time-series for charts (last 200 days of test for readability)
    chart_slice = test.tail(200)
    dates = [str(d.date()) for d in chart_slice.index]

    def to_list(series):
        return [round(float(v), 4) for v in series]

    # Recent signals (last 10 rows)
    sig_slice = test.tail(10).copy()
    signals = []
    for idx, row in sig_slice.iterrows():
        signals.append({
            "date":      str(idx.date()),
            "predicted": round(float(row["predicted_y"]), 3),
            "actual":    round(float(row["spy"]), 3),
            "signal":    "BUY" if row["order"] == 1 else "SELL",
            "pnl":       round(float(row["profit"]), 3),
        })
    signals.reverse()

    return {
        "metrics": {
            "train": {
                "sharpe": train_sharpe,
                "r2":     train_r2,
                "rmse":   train_rmse,
                "mdd":    train_mdd,
                "acc":    train_acc,
            },
            "test": {
                "sharpe": test_sharpe,
                "r2":     test_r2,
                "rmse":   test_rmse,
                "mdd":    test_mdd,
                "acc":    test_acc,
            },
        },
        "chart": {
            "dates":     dates,
            "actual":    to_list(chart_slice["spy"]),
            "predicted": to_list(chart_slice["predicted_y"]),
            "wealth":    to_list(chart_slice["wealth"]),
            "bh_wealth": to_list(chart_slice["bh_wealth"]),
        },
        "correlations": correlations,
        "signals":       signals,
        "features":      features,
        "feature_labels": FEATURE_LABELS,
        "pvalues":        pvalues,
        "model_summary":  model.summary().as_text(),
        "train_size":     len(train),
        "test_size":      len(test),
    }


# ── STANDALONE RUN ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    results = run_backtest()
    m = results["metrics"]["test"]
    print("\n=== TEST SET RESULTS ===")
    print(f"  Sharpe Ratio       : {m['sharpe']}")
    print(f"  Adjusted R²        : {m['r2']}")
    print(f"  RMSE               : {m['rmse']}")
    print(f"  Max Drawdown       : {m['mdd']:.1%}")
    print(f"  Direction Accuracy : {m['acc']:.1%}")
    print("\n=== OLS SUMMARY ===")
    print(results["model_summary"])

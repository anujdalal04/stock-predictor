"""
train_model.py
--------------
Trains a Linear Regression model to predict stock closing prices.
Features: Open, High, Low, Volume  →  Target: Close (next day)

Run: python model/train_model.py
"""

import numpy as np
import pandas as pd
import joblib
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

# ──────────────────────────────────────────────
# 1. Data Acquisition
# ──────────────────────────────────────────────
def get_data(ticker="AAPL", period="2y"):
    """Download OHLCV data via yfinance, fall back to synthetic data."""
    try:
        import yfinance as yf
        df = yf.download(ticker, period=period, progress=False)
        if df.empty:
            raise ValueError("Empty dataframe returned")
        print(f"[INFO] Downloaded {len(df)} rows for {ticker}")
        return df
    except Exception as e:
        print(f"[WARN] yfinance failed ({e}). Using synthetic data.")
        return _synthetic_data()


def _synthetic_data(n=500):
    """Generate reproducible synthetic OHLCV data as fallback."""
    np.random.seed(42)
    close = 150 + np.cumsum(np.random.randn(n) * 2)
    df = pd.DataFrame({
        "Open":   close + np.random.randn(n),
        "High":   close + np.abs(np.random.randn(n)) + 1,
        "Low":    close - np.abs(np.random.randn(n)) - 1,
        "Volume": np.random.randint(1_000_000, 10_000_000, n).astype(float),
        "Close":  close,
    })
    return df


# ──────────────────────────────────────────────
# 2. Feature Engineering
# ──────────────────────────────────────────────
FEATURES = ["Open", "High", "Low", "Volume"]
TARGET   = "Close"

def build_features(df: pd.DataFrame):
    """
    Features:
      - Open, High, Low  : price context for the day
      - Volume           : trading activity (sentiment proxy)
    
    Target:
      - Close            : closing price of the SAME day
                           (a realistic next-day shift is added below)
    """
    df = df.copy()

    # Flatten MultiIndex columns if yfinance returns them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Shift target by -1 so we predict tomorrow's close from today's OHLCV
    df["Target"] = df[TARGET].shift(-1)
    df.dropna(inplace=True)

    X = df[FEATURES].values
    y = df["Target"].values
    return X, y


# ──────────────────────────────────────────────
# 3. Train & Evaluate
# ──────────────────────────────────────────────
def train(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=False
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_s, y_train)

    preds = model.predict(X_test_s)
    mae   = mean_absolute_error(y_test, preds)
    r2    = r2_score(y_test, preds)

    print(f"[RESULT] MAE  : {mae:.4f}")
    print(f"[RESULT] R²   : {r2:.4f}")
    return model, scaler


# ──────────────────────────────────────────────
# 4. Persist Artifacts
# ──────────────────────────────────────────────
def save(model, scaler, out_dir="model"):
    os.makedirs(out_dir, exist_ok=True)
    joblib.dump(model,  os.path.join(out_dir, "model.pkl"))
    joblib.dump(scaler, os.path.join(out_dir, "scaler.pkl"))
    print(f"[SAVED] model.pkl and scaler.pkl → {out_dir}/")


if __name__ == "__main__":
    df        = get_data()
    X, y      = build_features(df)
    model, sc = train(X, y)
    save(model, sc)

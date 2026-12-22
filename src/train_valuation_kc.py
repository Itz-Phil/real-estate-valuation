"""Phase 7b - location-aware price model trained on individual home sales.

Uses King County, WA (Seattle area) sales from May 2014 to May 2015. This is the
baseline price model used by src/pipeline.py.

The model trains on earlier sales and is tested on the most recent 20%, because
in real use you always price a home using sales that already happened.

The county's own `condition` rating is left out on purpose: the photo detector
supplies the condition signal, so including both would count it twice.

Usage:
    python -m scripts.download_data --slug harlfoxem/housesalesprediction \
        --out "$PWD/data/raw/king-county"
    python -m src.train_valuation_kc
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "raw" / "king-county" / "kc_house_data.csv"
MODEL_OUT = ROOT / "models" / "valuator_kc.json"

HOME_COLS = ["sqft_living", "sqft_basement", "sqft_lot", "bedrooms", "bathrooms",
             "floors", "grade", "yr_built", "yr_renovated", "waterfront", "view"]
# Coordinates, plus the typical home and lot size of the 15 nearest neighbors.
LOCATION_COLS = ["lat", "long", "sqft_living15", "sqft_lot15"]
FEATURES = HOME_COLS + LOCATION_COLS


def load_sales(csv: Path = DATA) -> pd.DataFrame:
    """Load sales, oldest first, dropping rows with impossible room counts."""
    if not csv.exists():
        raise FileNotFoundError(f"No sales data at {csv}. See the usage notes in "
                                "src/train_valuation_kc.py to download it.")
    df = pd.read_csv(csv)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%dT%H%M%S")
    ok = df["bedrooms"].between(1, 12) & (df["bathrooms"] > 0)
    return df[ok].sort_values(["date", "id"]).reset_index(drop=True)


def split_by_date(df: pd.DataFrame, test_size: float = 0.2):
    """Older sales for training, most recent sales for testing."""
    cutoff = df["date"].iloc[int(len(df) * (1 - test_size))]
    test = df[df["date"] >= cutoff].reset_index(drop=True)
    return df[df["date"] < cutoff], test


def fit(train: pd.DataFrame, cols: list[str], seed: int = 42):
    import xgboost as xgb

    model = xgb.XGBRegressor(
        n_estimators=600, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.8, random_state=seed,
    )
    # Log prices make a 10% miss count the same on cheap and expensive homes.
    model.fit(train[cols], np.log(train["price"]))
    return model


def score(model, test: pd.DataFrame, cols: list[str]) -> dict:
    preds = np.exp(model.predict(test[cols]))
    pct_err = np.abs(test["price"] - preds) / test["price"] * 100
    return {"r2": r2_score(test["price"], preds),
            "mae": mean_absolute_error(test["price"], preds),
            "mape": float(pct_err.mean()),
            "median": float(pct_err.median())}


def main() -> None:
    train, test = split_by_date(load_sales())
    print(f"Train: {len(train):,} sales, {train.date.min():%b %d %Y} to {train.date.max():%b %d %Y}")
    print(f"Test:  {len(test):,} sales, {test.date.min():%b %d %Y} to {test.date.max():%b %d %Y}\n")

    print(f"{'Model':<30}{'R^2':>7}{'MAE':>12}{'Avg err':>10}{'Median err':>12}")
    runs = {
        "Home details only": HOME_COLS,
        "+ location (final model)": FEATURES,
        "+ county condition rating": FEATURES + ["condition"],
    }
    for name, cols in runs.items():
        model = fit(train, cols)
        s = score(model, test, cols)
        print(f"{name:<30}{s['r2']:>7.3f}{s['mae']:>12,.0f}{s['mape']:>9.1f}%{s['median']:>11.1f}%")
        if cols is FEATURES:
            final = model

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    final.save_model(str(MODEL_OUT))
    MODEL_OUT.with_suffix(".columns.json").write_text(json.dumps(FEATURES))
    print(f"\nModel saved to {MODEL_OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

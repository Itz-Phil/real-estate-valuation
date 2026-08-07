"""Phase 5 - train the baseline property valuation model.

Learns to predict a property's price from its features (area, bedrooms,
condition of amenities, etc.) using gradient-boosted trees. This is the
"baseline value" half of the pipeline; in Phase 6 the detector's
damage_severity score modifies this baseline up or down.

Note: housing.csv has no photo/condition column, so this model is trained on
property attributes alone. That's the honest limitation of the available data —
there's no public dataset pairing building photos with sale prices.

Usage:
    python -m src.train_valuation
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "housing.csv"
MODEL_OUT = ROOT / "models" / "valuator.json"

YES_NO = ["mainroad", "guestroom", "basement", "hotwaterheating",
          "airconditioning", "prefarea"]
FURNISH_MAP = {"unfurnished": 0, "semi-furnished": 1, "furnished": 2}


def load_and_encode(csv: Path = DATA) -> pd.DataFrame:
    df = pd.read_csv(csv)
    for col in YES_NO:
        df[col] = (df[col] == "yes").astype(int)
    df["furnishingstatus"] = df["furnishingstatus"].map(FURNISH_MAP)
    return df


def train(seed: int = 42) -> Path:
    import xgboost as xgb

    if not DATA.exists():
        raise FileNotFoundError(f"No dataset at {DATA}. Put housing.csv in data/.")
    df = load_and_encode()

    y = df["price"]
    X = df.drop(columns=["price"])
    feature_cols = list(X.columns)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )

    model = xgb.XGBRegressor(
        n_estimators=400, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, random_state=seed,
    )
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mape = float(np.mean(np.abs((y_test - preds) / y_test)) * 100)
    r2 = r2_score(y_test, preds)

    print("[valuation] held-out test performance:")
    print(f"  MAE:  {mae:,.0f}")
    print(f"  MAPE: {mape:.1f}%")
    print(f"  R^2:  {r2:.3f}")

    # Show which features drive price the most (nice for the writeup).
    importances = sorted(
        zip(feature_cols, model.feature_importances_),
        key=lambda t: t[1], reverse=True,
    )
    print("\n[valuation] top price drivers:")
    for name, imp in importances[:5]:
        print(f"  {name:<18} {imp:.3f}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_OUT))
    with open(MODEL_OUT.with_suffix(".columns.json"), "w") as f:
        json.dump(feature_cols, f)
    print(f"\n[valuation] model saved to {MODEL_OUT.relative_to(ROOT)}")
    return MODEL_OUT


if __name__ == "__main__":
    argparse.ArgumentParser(description="Train the valuation model.").parse_args()
    train()

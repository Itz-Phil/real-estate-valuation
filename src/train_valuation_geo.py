"""Phase 7 - location-aware valuation + how much location actually matters.

The earlier valuation model (train_valuation.py) had almost no location
information, which is the #1 driver of real-estate prices. This version uses a
dataset with real coordinates (California Housing, built into scikit-learn) and
runs a simple experiment: train once WITH location, once WITHOUT, and compare.

The gap between the two R^2 scores is, concretely, how much value the location
features add. That's the headline result of this phase.

Usage:
    python -m src.train_valuation_geo
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
MODEL_OUT = ROOT / "models" / "valuator_geo.json"

LOCATION_COLS = ["Latitude", "Longitude"]


def load_data() -> tuple[pd.DataFrame, pd.Series]:
    ds = fetch_california_housing(as_frame=True)
    X = ds.data.copy()
    # Target is median house value in units of $100,000.
    y = ds.target * 100_000
    return X, y


def _fit_eval(X, y, seed=42):
    import xgboost as xgb

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=seed)
    model = xgb.XGBRegressor(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, random_state=seed,
    )
    model.fit(X_tr, y_tr)
    preds = model.predict(X_te)
    return model, {
        "r2": r2_score(y_te, preds),
        "mae": mean_absolute_error(y_te, preds),
        "mape": float(np.mean(np.abs((y_te - preds) / y_te)) * 100),
    }


def train(seed: int = 42) -> Path:
    X, y = load_data()

    # 1) WITHOUT location
    X_noloc = X.drop(columns=LOCATION_COLS)
    _, m_noloc = _fit_eval(X_noloc, y, seed)

    # 2) WITH location
    model, m_loc = _fit_eval(X, y, seed)

    lift = m_loc["r2"] - m_noloc["r2"]
    print("=" * 52)
    print("  DOES LOCATION MATTER?  (California Housing)")
    print("=" * 52)
    print(f"  Without location (lat/long):  R^2 = {m_noloc['r2']:.3f}  "
          f"MAPE = {m_noloc['mape']:.1f}%")
    print(f"  With location (lat/long):     R^2 = {m_loc['r2']:.3f}  "
          f"MAPE = {m_loc['mape']:.1f}%")
    print("-" * 52)
    print(f"  Location lift:                +{lift:.3f} R^2 "
          f"({lift / max(m_noloc['r2'], 1e-9) * 100:.0f}% better)")
    print("=" * 52)

    # Feature importances for the full model (location should rank high).
    importances = sorted(zip(X.columns, model.feature_importances_),
                         key=lambda t: t[1], reverse=True)
    print("\n  Top price drivers (with location):")
    for name, imp in importances[:6]:
        tag = "  <-- location" if name in LOCATION_COLS else ""
        print(f"    {name:<12} {imp:.3f}{tag}")

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_OUT))
    with open(MODEL_OUT.with_suffix(".columns.json"), "w") as f:
        json.dump(list(X.columns), f)
    print(f"\n[valuation-geo] model saved to {MODEL_OUT.relative_to(ROOT)}")
    return MODEL_OUT


if __name__ == "__main__":
    train()

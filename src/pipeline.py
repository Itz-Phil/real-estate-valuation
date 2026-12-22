"""The full pipeline: photo + property details -> condition-adjusted value.

    photo ------------> detector ---------> damage_severity --+
                                                              +--> adjusted value
    property details -> location-aware price model -----------+

    final = baseline * (1 - severity_impact * severity)

The price model covers King County, WA (Seattle area) at 2014-2015 prices.

Usage:
    # A real home from the test sales (never seen in training) + a photo:
    python -m src.pipeline --photo path/to/photo.jpg --row 0

    # Or describe a home yourself:
    python -m src.pipeline --photo path/to/photo.jpg \
        --lat 47.61 --long -122.33 --sqft_living 1800 --sqft_lot 5000 \
        --bedrooms 3 --bathrooms 2 --yr_built 1975
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.features import features_from_image
from src.train_valuation_kc import load_sales, split_by_date

ROOT = Path(__file__).resolve().parents[1]

# Area covered by the training sales. Outside it, predictions are meaningless.
LAT_RANGE = (47.15, 47.78)
LONG_RANGE = (-122.52, -121.31)


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def baseline_value(home: dict) -> float:
    """Predict the price from property details, before any photo discount."""
    import xgboost as xgb

    model_path = ROOT / load_config()["valuation"]["model_out"]
    if not model_path.exists():
        raise FileNotFoundError(
            "Price model missing. Train it first: python -m src.train_valuation_kc")
    cols = json.loads(model_path.with_suffix(".columns.json").read_text())
    missing = [c for c in cols if c not in home]
    if missing:
        raise ValueError(f"Missing property details: {missing}")

    model = xgb.XGBRegressor()
    model.load_model(str(model_path))
    X = pd.DataFrame([{c: home[c] for c in cols}]).astype(float)
    return float(np.exp(model.predict(X)[0]))  # the model predicts log(price)


def estimate(photo: str, home: dict) -> dict:
    """Full pipeline: returns baseline, severity, and adjusted value."""
    impact = load_config()["valuation"]["severity_impact"]
    # Run the detector (PyTorch) before the price model (XGBoost). On macOS the
    # two can hang or crash if XGBoost runs first, as both bring their own OpenMP.
    print("Scanning photo for defects...", flush=True)
    feats = features_from_image(photo)
    severity = feats["damage_severity"]
    print("Estimating price...", flush=True)
    base = baseline_value(home)
    adjusted = base * (1.0 - impact * severity)
    return {
        "baseline_value": base,
        "damage_severity": severity,
        "discount_pct": impact * severity * 100,
        "adjusted_value": adjusted,
        "value_lost": base - adjusted,
        "detections": feats["total_detections"],
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Photo + property -> adjusted value.")
    p.add_argument("--photo", required=True, help="Building photo path")
    p.add_argument("--row", type=int, help="Use this home from the test sales")
    p.add_argument("--lat", type=float)
    p.add_argument("--long", type=float)
    p.add_argument("--sqft_living", type=float)
    p.add_argument("--sqft_lot", type=float)
    p.add_argument("--bedrooms", type=int)
    p.add_argument("--bathrooms", type=float)
    p.add_argument("--yr_built", type=int)
    p.add_argument("--sqft_basement", type=float, default=0)
    p.add_argument("--floors", type=float, default=1)
    p.add_argument("--grade", type=int, default=7,
                   help="County build quality, 1-13 (7 = average)")
    p.add_argument("--yr_renovated", type=int, default=0, help="0 = never")
    p.add_argument("--waterfront", type=int, choices=[0, 1], default=0)
    p.add_argument("--view", type=int, choices=range(5), default=0)
    p.add_argument("--sqft_living15", type=float,
                   help="Typical neighbor home size (default: same as this home)")
    p.add_argument("--sqft_lot15", type=float,
                   help="Typical neighbor lot size (default: same as this home)")
    args = p.parse_args()

    if not Path(args.photo).is_file():
        p.error(f"no photo at {args.photo}")

    sold_for = None
    if args.row is not None:
        _, test = split_by_date(load_sales())
        if not 0 <= args.row < len(test):
            p.error(f"--row must be 0 to {len(test) - 1}")
        home = test.iloc[args.row].to_dict()
        sold_for = home["price"]
    else:
        home = vars(args).copy()
        required = ["lat", "long", "sqft_living", "sqft_lot", "bedrooms",
                    "bathrooms", "yr_built"]
        missing = [f"--{c}" for c in required if home[c] is None]
        if missing:
            p.error("use --row, or also give: " + " ".join(missing))
        if not (LAT_RANGE[0] <= args.lat <= LAT_RANGE[1]
                and LONG_RANGE[0] <= args.long <= LONG_RANGE[1]):
            p.error("that location is outside King County, WA, the only area "
                    "this model was trained on")
        for col in ("sqft_living", "sqft_lot"):
            if home[f"{col}15"] is None:
                home[f"{col}15"] = home[col]

    r = estimate(args.photo, home)
    print("\n" + "=" * 50)
    print("  CONDITION-ADJUSTED VALUATION (2014-15 prices)")
    print("=" * 50)
    print(f"  Baseline value:     ${r['baseline_value']:>13,.0f}")
    print(f"  Damage severity:    {r['damage_severity']:>14.3f}   "
          f"({r['detections']} defects found)")
    print(f"  Condition discount: {r['discount_pct']:>13.1f}%")
    print(f"  Value lost:         ${r['value_lost']:>13,.0f}")
    print("-" * 50)
    print(f"  ADJUSTED VALUE:     ${r['adjusted_value']:>13,.0f}")
    print("=" * 50)
    if sold_for is not None:
        print(f"  This home actually sold for ${sold_for:,.0f}. The photo is not of")
        print("  this home, so compare that price with the baseline only.")


if __name__ == "__main__":
    main()

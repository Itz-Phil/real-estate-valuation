"""Phase 6 - the full pipeline: photo + property details -> condition-adjusted value.

Ties everything together:

    photo ──► detector ──► damage_severity ─┐
                                            ├─► adjusted value
    property details ──► valuation model ──►┘   (baseline discounted by damage)

The baseline value comes from the property attributes. The detector's severity
score then discounts it:  final = baseline * (1 - severity_impact * severity).

Usage:
    # Use a property row from housing.csv (by index) + a photo:
    python -m src.pipeline --photo path/to/photo.jpg --row 0

    # Or pass property details explicitly:
    python -m src.pipeline --photo path/to/photo.jpg \
        --area 7420 --bedrooms 4 --bathrooms 2 --stories 3 --parking 2 \
        --mainroad yes --airconditioning yes --prefarea yes \
        --furnishingstatus furnished
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

from src.features import features_from_image
from src.train_valuation import load_and_encode, YES_NO, FURNISH_MAP

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def baseline_value(property_row: dict) -> float:
    """Predict the undamaged baseline price from property attributes."""
    import xgboost as xgb

    cfg = load_config()
    model_path = ROOT / cfg["valuation"]["model_out"]
    cols_path = model_path.with_suffix(".columns.json")
    if not model_path.exists():
        raise FileNotFoundError(
            "Valuation model missing. Train it first: python -m src.train_valuation"
        )
    with open(cols_path) as f:
        cols = json.load(f)

    model = xgb.XGBRegressor()
    model.load_model(str(model_path))

    row = {c: property_row.get(c, 0) for c in cols}
    X = pd.DataFrame([row], columns=cols)
    return float(model.predict(X)[0])


def estimate(photo: str, property_row: dict) -> dict:
    """Full pipeline: returns baseline, severity, and adjusted value."""
    cfg = load_config()
    impact = cfg["valuation"]["severity_impact"]

    feats = features_from_image(photo)
    severity = feats["damage_severity"]

    base = baseline_value(property_row)
    adjusted = base * (1.0 - impact * severity)

    return {
        "baseline_value": base,
        "damage_severity": severity,
        "discount_pct": impact * severity * 100,
        "adjusted_value": adjusted,
        "value_lost": base - adjusted,
        "detections": feats["total_detections"],
    }


def _property_from_args(args) -> dict:
    """Build a property dict either from a housing.csv row or explicit flags."""
    if args.row is not None:
        df = load_and_encode()
        if not (0 <= args.row < len(df)):
            raise IndexError(f"--row must be 0..{len(df) - 1}")
        return df.drop(columns=["price"]).iloc[args.row].to_dict()

    # Explicit flags (encode yes/no + furnishing like training does).
    row = {
        "area": args.area, "bedrooms": args.bedrooms, "bathrooms": args.bathrooms,
        "stories": args.stories, "parking": args.parking,
    }
    for f in YES_NO:
        row[f] = 1 if getattr(args, f) == "yes" else 0
    row["furnishingstatus"] = FURNISH_MAP.get(args.furnishingstatus, 1)
    return row


def main() -> None:
    p = argparse.ArgumentParser(description="Photo + property -> adjusted value.")
    p.add_argument("--photo", required=True, help="Building photo path")
    p.add_argument("--row", type=int, default=None,
                   help="Use property attributes from this housing.csv row index")
    # Explicit property flags (used when --row is not given)
    p.add_argument("--area", type=float, default=5000)
    p.add_argument("--bedrooms", type=int, default=3)
    p.add_argument("--bathrooms", type=int, default=2)
    p.add_argument("--stories", type=int, default=2)
    p.add_argument("--parking", type=int, default=1)
    for f in YES_NO:
        p.add_argument(f"--{f}", choices=["yes", "no"], default="no")
    p.add_argument("--furnishingstatus",
                   choices=list(FURNISH_MAP), default="semi-furnished")
    args = p.parse_args()

    prop = _property_from_args(args)
    r = estimate(args.photo, prop)

    print("\n" + "=" * 46)
    print("  CONDITION-ADJUSTED VALUATION")
    print("=" * 46)
    print(f"  Baseline value:     {r['baseline_value']:>14,.0f}")
    print(f"  Damage severity:    {r['damage_severity']:>14.3f}   "
          f"({r['detections']} defects found)")
    print(f"  Condition discount: {r['discount_pct']:>13.1f}%")
    print(f"  Value lost:         {r['value_lost']:>14,.0f}")
    print("-" * 46)
    print(f"  ADJUSTED VALUE:     {r['adjusted_value']:>14,.0f}")
    print("=" * 46)


if __name__ == "__main__":
    main()

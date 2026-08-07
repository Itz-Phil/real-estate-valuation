"""Phase 4 - turn defect detections into a numeric condition profile.

Runs the fine-tuned detector on a photo and converts the raw boxes into a
fixed set of features the valuation model (Phase 5) can consume:

    count_<class>     - how many of each defect type were found
    area_<class>      - total affected-area fraction for that type (box area / image)
    damage_severity   - single 0..1 score weighting classes by severity and area
    total_detections  - overall count

The severity score is the key signal: it collapses "what's wrong and how much"
into one number that acts as a condition modifier on a property's value.

Usage:
    python -m src.features "data/raw/building-defect/test/images/<some>.jpg"
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def feature_columns() -> list[str]:
    """Stable, ordered list of feature names (so training/serving line up)."""
    classes = load_config()["detection"]["classes"]
    cols = [f"count_{c}" for c in classes]
    cols += [f"area_{c}" for c in classes]
    cols += ["damage_severity", "total_detections"]
    return cols


def detect_raw(image_path: str) -> list[dict]:
    """Run the detector, returning label + confidence + affected-area fraction."""
    from ultralytics import YOLO

    cfg = load_config()
    trained = ROOT / cfg["detection"].get("weights_out", "models/detector.pt")
    model = YOLO(str(trained) if trained.exists() else cfg["detection"]["base_model"])

    results = model(image_path, verbose=False)
    if not results:
        return []
    r = results[0]
    h, w = r.orig_shape
    img_area = float(h * w) or 1.0

    dets: list[dict] = []
    for box in r.boxes:
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        dets.append({
            "class_name": r.names[cls_id],
            "confidence": float(box.conf[0]),
            "area_fraction": box_area / img_area,
        })
    return dets


def build_features(detections: list[dict]) -> dict:
    """Aggregate raw detections into the fixed feature row."""
    cfg = load_config()["detection"]
    classes = cfg["classes"]
    severity_weights = cfg.get("severity_weights", {})

    row: dict[str, float] = {}
    for c in classes:
        row[f"count_{c}"] = 0
        row[f"area_{c}"] = 0.0

    weighted = 0.0
    for d in detections:
        c = d["class_name"]
        if f"count_{c}" not in row:
            continue  # unknown class, ignore
        row[f"count_{c}"] += 1
        area = float(d.get("area_fraction", 0.0))
        row[f"area_{c}"] += area
        weighted += severity_weights.get(c, 0.5) * area

    # Squash to 0..1 so severity is bounded regardless of how many defects appear.
    row["damage_severity"] = 1.0 - 1.0 / (1.0 + weighted)
    row["total_detections"] = len(detections)
    return row


def features_from_image(image_path: str) -> dict:
    """Convenience: photo path -> feature row."""
    return build_features(detect_raw(image_path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Photo -> condition features.")
    parser.add_argument("image", help="Path to a building photo")
    args = parser.parse_args()

    feats = features_from_image(args.image)
    print(f"\nCondition profile for {Path(args.image).name}:\n")
    for k, v in feats.items():
        if isinstance(v, float):
            print(f"  {k:<22} {v:.4f}")
        else:
            print(f"  {k:<22} {v}")
    print(f"\n  >> damage_severity {feats['damage_severity']:.3f} "
          f"(0 = pristine, 1 = severely damaged)")

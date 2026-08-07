"""Phase 3 - fine-tune YOLO to detect building-condition defects.

Trains on the Roboflow "Building Defect" dataset (5 classes: crack, mold,
peeling_paint, stairstep_crack, water_seepage) starting from pretrained YOLO
weights, then copies the best model to models/detector.pt.

Usage:
    # quick smoke test first (a few epochs, just to confirm it trains):
    python -m src.train_detector --epochs 3

    # then a real run:
    python -m src.train_detector --epochs 50

    # if the Apple GPU (mps) errors, fall back to CPU:
    python -m src.train_detector --epochs 50 --device cpu
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def resolve_data_yaml(src_yaml: Path) -> Path:
    """Roboflow's data.yaml uses '../train/images' paths that break depending on
    where you run from. Rewrite it with an absolute root + clean subpaths so
    training works no matter the working directory."""
    src = Path(src_yaml).resolve()
    with open(src) as f:
        d = yaml.safe_load(f)

    root = src.parent
    d["path"] = str(root)
    d["train"] = "train/images"
    d["val"] = "valid/images" if (root / "valid/images").exists() else "val/images"
    if (root / "test/images").exists():
        d["test"] = "test/images"

    out = root / "data.resolved.yaml"
    with open(out, "w") as f:
        yaml.safe_dump(d, f, sort_keys=False)
    return out


def train(epochs: int | None = None, device: str | None = None,
          batch: int | None = None, imgsz: int | None = None) -> Path:
    cfg = load_config()
    dcfg = cfg["detection"]

    from ultralytics import YOLO

    data_yaml = ROOT / dcfg["dataset_yaml"]
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_yaml}. Download it into "
            "data/raw/building-defect/ first."
        )
    resolved = resolve_data_yaml(data_yaml)

    model = YOLO(dcfg["base_model"])  # start from pretrained weights
    model.train(
        data=str(resolved),
        epochs=epochs or dcfg["epochs"],
        imgsz=imgsz or dcfg["imgsz"],
        batch=batch or dcfg["batch"],
        device=device or dcfg["device"],
        seed=cfg["project"]["seed"],
        project=str(ROOT / "runs"),
        name="detector",
        exist_ok=True,
    )

    # Copy the best checkpoint somewhere predictable.
    best = ROOT / "runs" / "detector" / "weights" / "best.pt"
    weights_out = ROOT / dcfg["weights_out"]
    weights_out.parent.mkdir(parents=True, exist_ok=True)
    if best.exists():
        shutil.copy(best, weights_out)
        print(f"\n[train] best weights copied to {weights_out.relative_to(ROOT)}")
    else:
        print(f"\n[train] finished, but {best} not found — check the run output.")
    return weights_out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune the defect detector.")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None, help="mps | cpu | 0 (CUDA)")
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--imgsz", type=int, default=None)
    args = parser.parse_args()
    train(epochs=args.epochs, device=args.device, batch=args.batch, imgsz=args.imgsz)

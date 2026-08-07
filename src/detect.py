"""Phase 2 - run a YOLO detector on a building photo.

Right now this uses the *pretrained* YOLO model (which knows generic objects
like cars and people, NOT building damage). The point of this phase is to prove
the detection machinery works end to end: load a model, run it on an image,
get labeled boxes back, and save an annotated copy you can look at.

In Phase 3 we swap in a model fine-tuned on real damage classes.

Usage:
    python -m src.detect data/raw/house.jpg
    python -m src.detect path/to/photo.jpg --conf 0.4
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    with open(ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def detect(image_path: str, conf: float = 0.25, save: bool = True) -> list[dict]:
    """Run detection on one image. Returns a list of detections and (optionally)
    saves an annotated image to outputs/."""
    image_path = str(image_path)
    p = Path(image_path)
    if not p.exists():
        raise FileNotFoundError(
            f"No image at: {image_path}\n"
            "Drop a building photo into data/raw/ and pass its path."
        )

    # Verify the file is actually a readable image before handing it to YOLO.
    # (A failed download often leaves a tiny HTML error page named .jpg.)
    try:
        with Image.open(image_path) as im:
            im.verify()
    except Exception:
        size = p.stat().st_size
        raise ValueError(
            f"'{image_path}' is not a valid image (only {size} bytes).\n"
            "The download probably failed. Use a real photo: drag one from your "
            "Mac into data/raw/, or re-download with a proper User-Agent."
        )

    cfg = load_config()
    # Prefer our fine-tuned defect detector; fall back to the generic model.
    trained = ROOT / cfg["detection"].get("weights_out", "models/detector.pt")
    if trained.exists():
        model = YOLO(str(trained))
        print(f"Using fine-tuned detector: {trained.relative_to(ROOT)}")
    else:
        model = YOLO(cfg["detection"]["base_model"])
        print("Fine-tuned weights not found — using generic pretrained model.")

    results = model(image_path, conf=conf)
    if not results:
        print("Model returned no results for this image.")
        return []
    r = results[0]

    detections: list[dict] = []
    for box in r.boxes:
        cls_id = int(box.cls[0])
        detections.append(
            {
                "label": r.names[cls_id],
                "confidence": round(float(box.conf[0]), 3),
                "bbox": [round(float(v), 1) for v in box.xyxy[0]],
            }
        )

    # Print a readable summary.
    if detections:
        print(f"\nFound {len(detections)} object(s) in {Path(image_path).name}:")
        for d in detections:
            print(f"  {d['label']:<15} confidence={d['confidence']}")
    else:
        print(f"\nNo objects detected in {Path(image_path).name} "
              f"(try lowering --conf).")

    # Save an annotated image (boxes drawn on) so you can actually see it.
    if save:
        out_dir = ROOT / "outputs"
        out_dir.mkdir(exist_ok=True)
        annotated = r.plot()  # numpy array, BGR
        out_path = out_dir / f"{Path(image_path).stem}_detected.jpg"
        Image.fromarray(annotated[:, :, ::-1]).save(out_path)  # BGR -> RGB
        print(f"\nAnnotated image saved to: {out_path.relative_to(ROOT)}")

    return detections


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect objects in a building photo.")
    parser.add_argument("image", help="Path to an image (e.g. data/raw/house.jpg)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="Confidence threshold (0-1). Lower = more boxes.")
    parser.add_argument("--no-save", action="store_true",
                        help="Don't save the annotated image.")
    args = parser.parse_args()
    detect(args.image, conf=args.conf, save=not args.no_save)

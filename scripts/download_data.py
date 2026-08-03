"""Download a licensed building-damage dataset from Kaggle (reproducible).

A few vetted, ML-licensed datasets are built in so you don't have to hunt for
slugs. Pick one by name, or pass any Kaggle dataset slug directly.

Setup (one time):
    1. pip install kaggle           # already in requirements.txt
    2. Create a Kaggle API token: kaggle.com -> your profile -> Settings ->
       API -> "Create New Token". This downloads kaggle.json.
    3. Move it into place:
           mkdir -p ~/.kaggle
           mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
           chmod 600 ~/.kaggle/kaggle.json

Usage:
    python -m scripts.download_data --list
    python -m scripts.download_data --name damaged-constructions
    python -m scripts.download_data --slug arunrk7/surface-crack-detection
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

# Vetted, ML-licensed damage datasets (name -> Kaggle slug).
DATASETS: dict[str, dict] = {
    "damaged-constructions": {
        "slug": "turkertuncer/damaged-constructions-image-dataset",
        "note": "Damaged vs. non-damaged buildings/highways + debris. Closest to "
                "whole-building damage.",
    },
    "surface-cracks": {
        "slug": "arunrk7/surface-crack-detection",
        "note": "40k crack / no-crack images. Big and clean; good for the 'crack' class.",
    },
    "sdnet2018": {
        "slug": "aniruddhsharma/structural-defects-network-concrete-crack-images",
        "note": "Concrete cracks on walls, pavement, bridges (SDNET2018).",
    },
}


def list_datasets() -> None:
    print("Available datasets (use with --name):\n")
    for name, info in DATASETS.items():
        print(f"  {name}")
        print(f"      slug: {info['slug']}")
        print(f"      {info['note']}\n")


def _get_api():
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError:
        sys.exit("The 'kaggle' package isn't installed. Run: pip install kaggle")

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception:
        sys.exit(
            "Kaggle authentication failed. Set up your API token:\n"
            "  1. kaggle.com -> Settings -> API -> 'Create New Token' (saves kaggle.json)\n"
            "  2. mkdir -p ~/.kaggle && mv ~/Downloads/kaggle.json ~/.kaggle/\n"
            "  3. chmod 600 ~/.kaggle/kaggle.json\n"
            "Then re-run this command."
        )
    return api


def download(slug: str, out_dir: Path) -> Path:
    api = _get_api()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading '{slug}' into {out_dir.relative_to(ROOT)} ...")
    api.dataset_download_files(slug, path=str(out_dir), unzip=True)
    print("Done. Files extracted to:", out_dir.relative_to(ROOT))
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a Kaggle damage dataset.")
    parser.add_argument("--list", action="store_true", help="List built-in datasets.")
    parser.add_argument("--name", choices=list(DATASETS), help="A built-in dataset name.")
    parser.add_argument("--slug", help="Any Kaggle dataset slug, e.g. user/dataset.")
    parser.add_argument("--out", default=None, help="Output dir (default: data/raw/<name>).")
    args = parser.parse_args()

    if args.list or (not args.name and not args.slug):
        list_datasets()
        if not args.list:
            print("Pick one with --name, or pass --slug user/dataset.")
        return

    if args.slug:
        slug = args.slug
        default_sub = slug.split("/")[-1]
    else:
        slug = DATASETS[args.name]["slug"]
        default_sub = args.name

    out_dir = Path(args.out) if args.out else RAW_DIR / default_sub
    download(slug, out_dir)


if __name__ == "__main__":
    main()

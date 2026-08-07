"""Download a bounding-box-labeled dataset from Roboflow Universe (YOLO format).

Unlike Kaggle, each Roboflow dataset has its own workspace/project/version.
Open a dataset on universe.roboflow.com, click "Download Dataset" -> format
"YOLOv8", and it shows a snippet like:

    rf.workspace("some-workspace").project("some-project")
    project.version(3).download("yolov8")

Take those three values (workspace, project, version) and pass them here.

Setup (one time):
    1. pip install roboflow                 # already in requirements.txt
    2. Get your API key: roboflow.com -> Settings -> API keys
    3. Put it in your environment (don't hard-code it):
           export ROBOFLOW_API_KEY=your_key_here      # add to ~/.zshrc to persist

Usage:
    export ROBOFLOW_API_KEY=your_key_here
    python -m scripts.download_roboflow \
        --workspace yolo-concrete-damage-detection \
        --project yolov11-iavvq \
        --version 1
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


def download(workspace: str, project: str, version: int, out_dir: Path,
             fmt: str = "yolov8") -> Path:
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit(
            "ROBOFLOW_API_KEY is not set.\n"
            "  1. roboflow.com -> Settings -> API keys (copy your key)\n"
            "  2. export ROBOFLOW_API_KEY=your_key_here\n"
            "Then re-run this command."
        )

    try:
        from roboflow import Roboflow
    except ImportError:
        sys.exit("The 'roboflow' package isn't installed. Run: pip install roboflow")

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {workspace}/{project} v{version} ({fmt}) ...")

    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    proj.version(version).download(fmt, location=str(out_dir))

    print("Done. Dataset extracted to:", out_dir.relative_to(ROOT))
    print("Look for a data.yaml inside — that's what YOLO training points at.")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a Roboflow YOLO dataset.")
    parser.add_argument("--workspace", required=True, help="Roboflow workspace slug")
    parser.add_argument("--project", required=True, help="Roboflow project slug")
    parser.add_argument("--version", type=int, required=True, help="Dataset version number")
    parser.add_argument("--format", default="yolov8", help="Export format (default: yolov8)")
    parser.add_argument("--out", default=None,
                        help="Output dir (default: data/raw/<project>)")
    args = parser.parse_args()

    out_dir = Path(args.out) if args.out else RAW_DIR / args.project
    download(args.workspace, args.project, args.version, out_dir, args.format)


if __name__ == "__main__":
    main()

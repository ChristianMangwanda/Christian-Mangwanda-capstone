"""Build the 224 x 224 fold 1 image bundle for the baseline CNN.

Reads the raw cohort images, checks each against its cohort.csv hash, applies the
Phase 0 field-of-view crop, and writes one PNG per image outside iCloud.
The output folder is all the GPU machine needs.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

BASELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASELINE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT / "phase0" / "src"))
from run_phase0 import preprocess_image  # noqa: E402

TARGETS = ["DR", "NORMAL", "ODC", "MH", "DN"]


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path.home() / "capstone_data" / "baseline_cnn_fold1")
    args = parser.parse_args()

    split = pd.read_csv(BASELINE_DIR / "data" / "fold1_split.csv")
    cohort = pd.read_csv(PROJECT_ROOT / "phase0" / "artifacts" / "cohort.csv", usecols=["image_id", "sha256"])
    split = split.merge(cohort, on="image_id", how="left", validate="one_to_one")

    image_dir = args.out / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, row in enumerate(split.itertuples(index=False), start=1):
        source = PROJECT_ROOT / row.relative_path
        if sha256_file(source) != row.sha256:
            raise ValueError(f"{source} does not match its cohort.csv hash")
        with Image.open(source) as image:
            crop, _ = preprocess_image(image)
        destination = image_dir / f"{row.image_id}.png"
        crop.save(destination, format="PNG")
        rows.append({
            "image_id": row.image_id,
            "split": row.split,
            "image_path": f"images/{destination.name}",
            "source_dataset": row.source_dataset,
            "analysis_group_id": row.analysis_group_id,
            **{target: getattr(row, target) for target in TARGETS},
            "source_sha256": row.sha256,
            "image_sha256": sha256_file(destination),
        })
        if index % 250 == 0:
            print(f"{index}/{len(split)}", flush=True)

    manifest = pd.DataFrame(rows)
    manifest.to_csv(args.out / "fold1_split.csv", index=False)
    print(f"Wrote {len(manifest)} images to {image_dir}")


if __name__ == "__main__":
    main()

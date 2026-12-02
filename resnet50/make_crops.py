"""Make square fundus crops at another resolution from the raw MuReD images.

Same steps as preprocess_image in phase0/src/run_phase0.py (field-of-view crop, pad to square, bilinear
resize); only the output size changes. Raw files are matched to image IDs by the source_sha256 column of
the fold split files. Before writing, it checks that the 224 version reproduces the existing crops exactly.

Usage: python make_crops.py SIZE OUT_DIR [--check-dir DIR_WITH_224_CROPS]
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "images"
CROPS_224 = Path.home() / "capstone_data" / "baseline_cnn_fold1"


def crop_square(image: Image.Image, size: int) -> Image.Image:
    rgb = image.convert("RGB")
    red = np.asarray(rgb)[:, :, 0]
    threshold = 0.06 * int(red.max())
    x_hits = np.flatnonzero(red[red.shape[0] // 2, :] > threshold)
    y_hits = np.flatnonzero(red[:, red.shape[1] // 2] > threshold)
    left, right, top, bottom = int(x_hits[0]), int(x_hits[-1]), int(y_hits[0]), int(y_hits[-1])
    crop = rgb.crop((left, top, right + 1, bottom + 1))
    side = max(crop.size)
    pad_x, pad_y = side - crop.width, side - crop.height
    square = ImageOps.expand(crop, border=(pad_x // 2, pad_y // 2, pad_x - pad_x // 2, pad_y - pad_y // 2),
                             fill=(0, 0, 0))
    return square.resize((size, size), Image.Resampling.BILINEAR)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("size", type=int)
    parser.add_argument("out_dir", type=Path)
    args = parser.parse_args()

    splits = {fold: pd.read_csv(CROPS_224 / f"fold{fold}_split.csv", dtype={"image_id": str}) for fold in range(1, 6)}
    needed = splits[1][["image_id", "source_sha256"]]
    raw_by_hash = {sha256(path): path for path in sorted(RAW_DIR.iterdir()) if path.is_file()}
    missing = [h for h in needed["source_sha256"] if h not in raw_by_hash]
    if missing:
        raise SystemExit(f"{len(missing)} raw images not found by hash")

    mismatched = 0
    for image_id, source_hash in needed.itertuples(index=False):
        with Image.open(raw_by_hash[source_hash]) as raw:
            again = np.asarray(crop_square(raw, 224))
        mismatched += not np.array_equal(again, np.asarray(Image.open(CROPS_224 / "images" / f"{image_id}.png").convert("RGB")))
    if mismatched:
        raise SystemExit(f"224 re-crop differs from the existing crops for {mismatched} images")
    print(f"check passed: all {len(needed)} images reproduce the existing 224 crops exactly")

    (args.out_dir / "images").mkdir(parents=True, exist_ok=True)
    new_hash = {}
    for image_id, source_hash in needed.itertuples(index=False):
        destination = args.out_dir / "images" / f"{image_id}.png"
        with Image.open(raw_by_hash[source_hash]) as raw:
            crop_square(raw, args.size).save(destination)
        new_hash[image_id] = sha256(destination)
    for fold, frame in splits.items():
        frame.assign(image_sha256=frame["image_id"].map(new_hash)).to_csv(
            args.out_dir / f"fold{fold}_split.csv", index=False)
    print(f"wrote {len(new_hash)} crops at {args.size}x{args.size} and 5 split files to {args.out_dir}")


if __name__ == "__main__":
    main()

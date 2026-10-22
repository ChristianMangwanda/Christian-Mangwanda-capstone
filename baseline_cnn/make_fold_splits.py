"""Write train / validation / test split files for all five Phase 0 outer folds.

Uses the same 224 x 224 crops as fold 1: every cohort image is in the bundle, so only
the split assignment changes. Fold 1 must match the existing fold1_split.csv exactly.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

TARGETS = ["DR", "NORMAL", "ODC", "MH", "DN"]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = PROJECT_ROOT / "phase0" / "artifacts"


def build_fold(fold: int, manifest: pd.DataFrame) -> pd.DataFrame:
    train_ids = pd.read_csv(ARTIFACTS / "subsets" / f"fold_{fold}_seed_42_n_1044.csv", dtype={"image_id": str})["image_id"]
    inner = pd.read_csv(ARTIFACTS / "inner" / f"outer_fold_{fold}_assignments.csv", dtype={"image_id": str})
    validation_ids = inner.loc[inner["inner_role"] == "inner_validation", "image_id"]
    test_ids = pd.read_csv(ARTIFACTS / "folds" / f"outer_fold_{fold}_test.csv", dtype={"image_id": str})["image_id"]
    if set(train_ids) != set(inner.loc[inner["inner_role"] == "fit_pool", "image_id"]):
        raise ValueError(f"Fold {fold}: the n=1,044 subset is not the full fit pool")

    roles = pd.concat([
        pd.DataFrame({"image_id": train_ids, "split": "train"}),
        pd.DataFrame({"image_id": validation_ids, "split": "validation"}),
        pd.DataFrame({"image_id": test_ids, "split": "test"}),
    ])
    split = roles.merge(manifest.drop(columns="split"), on="image_id", how="left", validate="one_to_one")
    check(split, fold)
    return split[manifest.columns]


def check(split: pd.DataFrame, fold: int) -> None:
    if not split["image_id"].is_unique or split["image_path"].isna().any():
        raise ValueError(f"Fold {fold}: duplicate or unknown images")
    if len(split) != 1489:
        raise ValueError(f"Fold {fold}: {len(split)} images, expected 1,489")
    if split.groupby("analysis_group_id")["split"].nunique().max() != 1:
        raise ValueError(f"Fold {fold}: an analysis group crosses splits")
    for name, frame in split.groupby("split"):
        if not frame[TARGETS].sum().between(1, len(frame) - 1).all():
            raise ValueError(f"Fold {fold} {name}: a class lacks a positive or a negative image")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=Path.home() / "capstone_data" / "baseline_cnn_fold1")
    args = parser.parse_args()

    manifest = pd.read_csv(args.bundle / "fold1_split.csv", dtype={"image_id": str})
    for fold in range(1, 6):
        split = build_fold(fold, manifest)
        sizes = split["split"].value_counts().to_dict()
        if fold == 1:
            existing = manifest.sort_values("image_id").reset_index(drop=True)
            if not split.sort_values("image_id").reset_index(drop=True).equals(existing):
                raise ValueError("Rebuilt fold 1 does not match the existing fold1_split.csv")
            print(f"fold 1: matches the existing file {sizes}")
            continue
        split.to_csv(args.bundle / f"fold{fold}_split.csv", index=False)
        print(f"fold {fold}: wrote {sizes}")


if __name__ == "__main__":
    main()

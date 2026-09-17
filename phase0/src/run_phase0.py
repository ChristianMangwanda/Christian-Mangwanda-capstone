#!/usr/bin/env python3

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps


TARGETS = ["DR", "NORMAL", "ODC", "MH", "DN"]
NON_TARGETS = [
    "TSLN",
    "ARMD",
    "MYA",
    "BRVO",
    "ODP",
    "CRVO",
    "CNV",
    "RS",
    "ODE",
    "LS",
    "CSR",
    "HTR",
    "ASR",
    "CRS",
    "OTHER",
]
ALL_LABELS = ["DR", "NORMAL", "MH", "ODC", *NON_TARGETS[:2], "DN", *NON_TARGETS[2:]]
SOURCES = ["ARIA", "STARE", "RFMiD"]
EXPECTED_COHORT_SIZE = 1489
SPLIT_SEED = 2026
OUTER_TEST_SIZES = [298, 298, 298, 298, 297]
SUBSET_SIZES = {42: [50, 100, 251, 501, 1044], 43: [50, 100], 44: [50]}
PHASH_DISTANCE = 4
NORMALIZED_COLOR_RMSE = 0.35
OFFICIAL_FILES = {
    "train_data.csv": {
        "sha256": "a40f340cba6dd7141a3194214434b51484186dec8903e25d096853b995a5a7ee",
        "url": "https://data.mendeley.com/public-files/datasets/pc4mb3h8hz/files/abbb6389-47eb-4230-a2e2-39a9953dc0c7/file_downloaded",
    },
    "val_data.csv": {
        "sha256": "d7967f05e7f422002e071cdd5288cf822185ac86ad9f237fe698b29915223fb7",
        "url": "https://data.mendeley.com/public-files/datasets/pc4mb3h8hz/files/587c4eea-1a5b-4fb6-8ac5-e38d5e80d55c/file_downloaded",
    },
}


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def read_labels(source_dir):
    rows = []
    expected_header = ["ID", *ALL_LABELS]
    for split in ("train", "val"):
        path = source_dir / f"{split}_data.csv"
        actual_hash = sha256_file(path)
        expected_hash = OFFICIAL_FILES[path.name]["sha256"]
        if actual_hash != expected_hash:
            raise RuntimeError(f"Official hash mismatch for {path}: {actual_hash}")
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != expected_header:
                raise RuntimeError(f"Unexpected columns in {path}: {reader.fieldnames}")
            for row in reader:
                row["official_split"] = split
                rows.append(row)
    if len(rows) != 2208:
        raise RuntimeError(f"Expected 2,208 cleaned label rows, found {len(rows)}")
    ids = [row["ID"] for row in rows]
    if len(ids) != len(set(ids)):
        raise RuntimeError("The official cleaned labels contain duplicate image IDs")
    for row in rows:
        for label in ALL_LABELS:
            if row[label] not in {"0", "1"}:
                raise RuntimeError(f"Non-binary label {label}={row[label]} for {row['ID']}")
    return rows


def image_inventory(images_dir):
    paths = [path for path in images_dir.iterdir() if path.is_file()]
    allowed = {".png", ".tif", ".tiff"}
    unexpected = [path.name for path in paths if path.suffix.lower() not in allowed]
    if unexpected:
        raise RuntimeError(f"Unexpected image extensions: {unexpected[:10]}")
    by_stem = defaultdict(list)
    for path in paths:
        by_stem[path.stem].append(path)
    collisions = {stem: values for stem, values in by_stem.items() if len(values) != 1}
    if collisions:
        raise RuntimeError(f"Non-unique local image stems: {sorted(collisions)[:10]}")
    return paths, {stem: values[0] for stem, values in by_stem.items()}


def source_metadata(image_id):
    aria_name = re.sub(r"^\(\d+\)", "", image_id)
    match = re.fullmatch(r"aria_([acd])_(\d+)(?:_.+)?", aria_name)
    if match:
        subject_id = f"aria_{match.group(1)}_{match.group(2)}"
        return "ARIA", subject_id, f"ARIA:{subject_id}"
    if re.fullmatch(r"im\d+", image_id):
        return "STARE", "", f"STARE:{image_id}"
    if image_id.isdigit():
        return "RFMiD", "", f"RFMiD:{image_id}"
    raise RuntimeError(f"Cannot infer source dataset for image ID {image_id}")


def phash64(image):
    gray = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
    transformed = cv2.dct(gray)[:8, :8]
    values = transformed.flatten()
    median = float(np.median(values[1:]))
    bits = values > median
    result = 0
    for bit in bits:
        result = (result << 1) | int(bit)
    return result


def preprocess_image(image):
    rgb = image.convert("RGB")
    array = np.asarray(rgb)
    red = array[:, :, 0]
    max_intensity = int(red.max())
    if max_intensity == 0:
        raise ValueError("red channel has zero maximum intensity")
    threshold = 0.06 * max_intensity
    center_y = red.shape[0] // 2
    center_x = red.shape[1] // 2
    x_hits = np.flatnonzero(red[center_y, :] > threshold)
    y_hits = np.flatnonzero(red[:, center_x] > threshold)
    if not len(x_hits) or not len(y_hits):
        raise ValueError("field-of-view center scan failed")
    left, right = int(x_hits[0]), int(x_hits[-1])
    top, bottom = int(y_hits[0]), int(y_hits[-1])
    crop = rgb.crop((left, top, right + 1, bottom + 1))
    width, height = crop.size
    side = max(width, height)
    pad_x = side - width
    pad_y = side - height
    square = ImageOps.expand(
        crop,
        border=(pad_x // 2, pad_y // 2, pad_x - pad_x // 2, pad_y - pad_y // 2),
        fill=(0, 0, 0),
    )
    output = square.resize((224, 224), Image.Resampling.BILINEAR)
    metadata = {
        "width": rgb.width,
        "height": rgb.height,
        "max_red_intensity": max_intensity,
        "foreground_threshold": f"{threshold:.6f}",
        "crop_left": left,
        "crop_top": top,
        "crop_right_inclusive": right,
        "crop_bottom_inclusive": bottom,
        "crop_width": width,
        "crop_height": height,
    }
    return output, metadata


def make_contact_sheet(candidates, row_by_id, destination):
    if not candidates:
        return
    tile_width, tile_height = 320, 270
    sheet = Image.new("RGB", (tile_width * 2, tile_height * len(candidates)), "white")
    draw = ImageDraw.Draw(sheet)
    for row_index, candidate in enumerate(candidates):
        for column, key in enumerate(("image_id_a", "image_id_b")):
            image_id = candidate[key]
            path = Path(row_by_id[image_id]["absolute_path"])
            with Image.open(path) as image:
                thumb = image.convert("RGB")
                thumb.thumbnail((tile_width - 20, tile_height - 55), Image.Resampling.LANCZOS)
                x = column * tile_width + (tile_width - thumb.width) // 2
                y = row_index * tile_height + 30
                sheet.paste(thumb, (x, y))
            draw.text((column * tile_width + 8, row_index * tile_height + 7), image_id, fill="black")
        draw.text((8, (row_index + 1) * tile_height - 18), f"{candidate['candidate_id']}  pHash distance={candidate['phash_distance']}", fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination)


def normalized_color_rmse(left, right):
    left_array = np.asarray(left, dtype=np.float32).reshape(-1, 3)
    right_array = np.asarray(right, dtype=np.float32).reshape(-1, 3)
    y, x = np.ogrid[:224, :224]
    mask = ((x - 111.5) ** 2 + (y - 111.5) ** 2 < 88**2).reshape(-1)
    left_center = left_array[mask]
    right_center = right_array[mask]
    left_normalized = (left_center - left_center.mean(axis=0)) / np.maximum(left_center.std(axis=0), 1)
    right_normalized = (right_center - right_center.mean(axis=0)) / np.maximum(right_center.std(axis=0), 1)
    return float(np.sqrt(np.mean((left_normalized - right_normalized) ** 2)))


def audit_cohort(root):
    source_dir = root / "phase0" / "source"
    artifacts = root / "phase0" / "artifacts"
    reports = root / "phase0" / "reports"
    rows = read_labels(source_dir)
    all_paths, by_stem = image_inventory(root / "images")
    missing = [row["ID"] for row in rows if row["ID"] not in by_stem]
    if missing:
        raise RuntimeError(f"Cleaned label paths missing locally: {missing[:10]}")
    cohort = [row for row in rows if any(row[label] == "1" for label in TARGETS)]
    if len(cohort) != EXPECTED_COHORT_SIZE:
        raise RuntimeError(f"Expected cohort size {EXPECTED_COHORT_SIZE}, found {len(cohort)}")
    conflicts = [
        row
        for row in cohort
        if row["NORMAL"] == "1" and any(row[label] == "1" for label in ALL_LABELS if label != "NORMAL")
    ]
    write_csv(reports / "normal_disease_review.csv", conflicts, ["ID", *ALL_LABELS, "official_split"])
    output_rows = []
    hash_to_ids = defaultdict(list)
    preprocessing_rows = []
    phashes = {}
    examples = {}
    failures = []
    for index, row in enumerate(cohort, start=1):
        image_id = row["ID"]
        path = by_stem[image_id]
        source, subject_id, base_group_key = source_metadata(image_id)
        digest = sha256_file(path)
        hash_to_ids[digest].append(image_id)
        with Image.open(path) as image:
            phashes[image_id] = phash64(image)
            try:
                processed, metadata = preprocess_image(image)
            except Exception as error:
                failures.append({"image_id": image_id, "relative_path": str(path.relative_to(root)), "error": str(error)})
                continue
            if source not in examples:
                examples[source] = (path, processed.copy())
        result = {
            "image_id": image_id,
            "relative_path": str(path.relative_to(root)),
            "absolute_path": str(path.resolve()),
            "source_dataset": source,
            "source_subject_id": subject_id,
            "base_group_key": base_group_key,
            "official_split": row["official_split"],
            **{label: row[label] for label in TARGETS},
            **{label: row[label] for label in NON_TARGETS},
            "sha256": digest,
        }
        output_rows.append(result)
        preprocessing_rows.append({"image_id": image_id, "relative_path": result["relative_path"], **metadata})
        if index % 100 == 0:
            print(f"Audited {index}/{len(cohort)} images", flush=True)
    write_csv(reports / "preprocessing_failures.csv", failures, ["image_id", "relative_path", "error"])
    if failures:
        raise RuntimeError(f"Preprocessing failed for {len(failures)} images; see preprocessing_failures.csv")
    duplicate_hashes = {digest: ids for digest, ids in hash_to_ids.items() if len(ids) > 1}
    if duplicate_hashes:
        write_json(reports / "duplicate_sha256.json", duplicate_hashes)
        raise RuntimeError("Duplicate SHA-256 values found in the cohort")
    coarse_pairs = []
    sorted_rows = sorted(output_rows, key=lambda value: value["image_id"])
    screen_number = 0
    for left_index, left in enumerate(sorted_rows):
        for right in sorted_rows[left_index + 1 :]:
            distance = (phashes[left["image_id"]] ^ phashes[right["image_id"]]).bit_count()
            if distance <= PHASH_DISTANCE:
                screen_number += 1
                coarse_pairs.append(
                    {
                        "screen_id": f"PS{screen_number:04d}",
                        "image_id_a": left["image_id"],
                        "image_id_b": right["image_id"],
                        "source_a": left["source_dataset"],
                        "source_b": right["source_dataset"],
                        "phash_distance": distance,
                    }
                )
    processed_cache = {}

    def processed_for(image_id):
        if image_id not in processed_cache:
            with Image.open(Path(row_by_id[image_id]["absolute_path"])) as image:
                processed_cache[image_id], _ = preprocess_image(image)
        return processed_cache[image_id]

    row_by_id = {row["image_id"]: row for row in output_rows}
    for pair in coarse_pairs:
        pair["normalized_color_rmse"] = f"{normalized_color_rmse(processed_for(pair['image_id_a']), processed_for(pair['image_id_b'])):.6f}"
    candidates = []
    for pair in coarse_pairs:
        if float(pair["normalized_color_rmse"]) <= NORMALIZED_COLOR_RMSE:
            candidate = dict(pair)
            candidate["candidate_id"] = f"PD{len(candidates) + 1:04d}"
            candidates.append(candidate)
    preliminary_fields = [
        "image_id",
        "relative_path",
        "source_dataset",
        "source_subject_id",
        "base_group_key",
        "official_split",
        *TARGETS,
        *NON_TARGETS,
        "sha256",
    ]
    write_csv(artifacts / "cohort_preliminary.csv", output_rows, preliminary_fields)
    write_csv(
        reports / "preprocessing_audit.csv",
        preprocessing_rows,
        [
            "image_id",
            "relative_path",
            "width",
            "height",
            "max_red_intensity",
            "foreground_threshold",
            "crop_left",
            "crop_top",
            "crop_right_inclusive",
            "crop_bottom_inclusive",
            "crop_width",
            "crop_height",
        ],
    )
    screen_fields = [
        "screen_id",
        "image_id_a",
        "image_id_b",
        "source_a",
        "source_b",
        "phash_distance",
        "normalized_color_rmse",
    ]
    write_csv(reports / "perceptual_duplicate_screen.csv", coarse_pairs, screen_fields)
    write_csv(
        reports / "perceptual_duplicate_candidates.csv",
        candidates,
        ["candidate_id", *screen_fields],
    )
    make_contact_sheet(candidates, row_by_id, reports / "perceptual_duplicate_candidates.png")
    closest_screen_pairs = sorted(coarse_pairs, key=lambda pair: float(pair["normalized_color_rmse"]))[:3]
    for index, pair in enumerate(closest_screen_pairs, start=1):
        pair["candidate_id"] = f"CLOSEST-{index}"
    make_contact_sheet(closest_screen_pairs, row_by_id, reports / "perceptual_duplicate_screen_closest.png")
    example_dir = reports / "preprocessing_examples"
    example_dir.mkdir(parents=True, exist_ok=True)
    for source, (original_path, processed) in examples.items():
        with Image.open(original_path) as image:
            original = image.convert("RGB")
            original.thumbnail((800, 800), Image.Resampling.LANCZOS)
            original.save(example_dir / f"{source.lower()}_original.png")
        processed.save(example_dir / f"{source.lower()}_processed.png")
    source_counts = Counter(row["source_dataset"] for row in output_rows)
    label_counts = {label: sum(int(row[label]) for row in output_rows) for label in TARGETS}
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_doi": "10.17632/pc4mb3h8hz.1",
        "dataset_version": 1,
        "official_files": {
            name: {
                **details,
                "local_path": str((source_dir / name).relative_to(root)),
                "size_bytes": (source_dir / name).stat().st_size,
            }
            for name, details in OFFICIAL_FILES.items()
        },
        "local_image_inventory": {
            "total": len(all_paths),
            "png": sum(path.suffix.lower() == ".png" for path in all_paths),
            "tif": sum(path.suffix.lower() in {".tif", ".tiff"} for path in all_paths),
        },
        "cleaned_label_rows": len(rows),
        "eligible_cohort_rows": len(output_rows),
        "source_counts": dict(sorted(source_counts.items())),
        "target_positive_counts": label_counts,
        "normal_disease_conflicts": len(conflicts),
        "duplicate_sha256_values": 0,
        "perceptual_duplicate_screen": {
            "phash_maximum_distance": PHASH_DISTANCE,
            "normalized_color_rmse_maximum": NORMALIZED_COLOR_RMSE,
            "coarse_pairs": len(coarse_pairs),
            "closest_pair_normalized_color_rmse": min(
                (float(pair["normalized_color_rmse"]) for pair in coarse_pairs), default=None
            ),
        },
        "perceptual_duplicate_candidates": len(candidates),
        "preprocessing_failures": len(failures),
    }
    write_json(reports / "source_manifest.json", manifest)
    return candidates


class DisjointSet:
    def __init__(self, values):
        self.parent = {value: value for value in values}

    def find(self, value):
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left, right):
        root_left, root_right = self.find(left), self.find(right)
        if root_left != root_right:
            self.parent[root_right] = root_left


def load_duplicate_decisions(root, candidates):
    decisions_path = root / "phase0" / "source" / "duplicate_decisions.csv"
    if not candidates:
        return [], decisions_path
    if not decisions_path.exists():
        template = [
            {**candidate, "decision": "", "review_note": ""}
            for candidate in candidates
        ]
        write_csv(
            decisions_path,
            template,
            [
                "candidate_id",
                "image_id_a",
                "image_id_b",
                "source_a",
                "source_b",
                "phash_distance",
                "decision",
                "review_note",
            ],
        )
        raise RuntimeError(f"Perceptual duplicate decisions required in {decisions_path}")
    with decisions_path.open(newline="", encoding="utf-8") as handle:
        decisions = list(csv.DictReader(handle))
    expected = {candidate["candidate_id"] for candidate in candidates}
    actual = {decision["candidate_id"] for decision in decisions}
    if expected != actual:
        raise RuntimeError("Duplicate decision candidate IDs do not match the current audit")
    allowed = {"duplicate", "not_duplicate"}
    unresolved = [row["candidate_id"] for row in decisions if row["decision"] not in allowed]
    if unresolved:
        raise RuntimeError(f"Unresolved duplicate decisions: {unresolved}")
    return decisions, decisions_path


def stable_group_id(keys):
    payload = "\n".join(sorted(keys)).encode("utf-8")
    return "AG-" + hashlib.sha256(payload).hexdigest()[:16]


def feature_vector(row):
    return np.array(
        [int(row[label]) for label in TARGETS]
        + [int(row["source_dataset"] == source) for source in SOURCES],
        dtype=float,
    )


def assign_grouped_bins(rows, group_key, capacities, seed):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[group_key]].append(row)
    groups = []
    for key, members in grouped.items():
        groups.append(
            {
                "key": key,
                "members": members,
                "size": len(members),
                "features": sum((feature_vector(row) for row in members), start=np.zeros(len(TARGETS) + len(SOURCES))),
            }
        )
    total_features = sum((group["features"] for group in groups), start=np.zeros(len(TARGETS) + len(SOURCES)))
    total_size = sum(capacities)
    desired = np.outer(np.asarray(capacities, dtype=float) / total_size, total_features)
    rng = random.Random(seed)
    for group in groups:
        rarity = float(np.sum(group["features"] / np.maximum(total_features, 1)))
        group["tie"] = rng.random()
        group["rarity"] = rarity
    groups.sort(key=lambda group: (group["size"] == 1, -group["rarity"], group["tie"]))
    assigned_sizes = np.zeros(len(capacities), dtype=int)
    assigned_features = np.zeros_like(desired)
    assignments = {}
    for group in groups:
        choices = []
        for bin_index, capacity in enumerate(capacities):
            if assigned_sizes[bin_index] + group["size"] > capacity:
                continue
            before = assigned_features[bin_index]
            after = assigned_features[bin_index] + group["features"]
            scale = np.maximum(desired[bin_index], 1)
            feature_delta = float(
                np.mean(((after - desired[bin_index]) / scale) ** 2 - ((before - desired[bin_index]) / scale) ** 2)
            )
            size_before = assigned_sizes[bin_index] / capacity
            size_after = (assigned_sizes[bin_index] + group["size"]) / capacity
            fill_delta = (size_after - 1) ** 2 - (size_before - 1) ** 2
            choices.append((feature_delta + fill_delta, rng.random(), bin_index))
        if not choices:
            raise RuntimeError(f"Cannot place group {group['key']} into exact bin capacities")
        _, _, selected = min(choices)
        assignments[group["key"]] = selected
        assigned_sizes[selected] += group["size"]
        assigned_features[selected] += group["features"]
    if assigned_sizes.tolist() != list(capacities):
        raise RuntimeError(f"Exact bin sizes not reached: {assigned_sizes.tolist()} != {capacities}")
    return assignments


def validate_support(rows, context):
    for label in TARGETS:
        positives = sum(int(row[label]) for row in rows)
        if positives == 0 or positives == len(rows):
            raise RuntimeError(f"{context} lacks both values for {label}")


def stratified_order(rows, seed):
    rng = random.Random(seed)
    total = len(rows)
    features = np.stack([feature_vector(row) for row in rows])
    totals = features.sum(axis=0)
    tie_breaks = np.array([rng.random() for _ in rows])
    remaining = set(range(total))
    selected = []
    counts = np.zeros(features.shape[1])
    for target_label_index in np.argsort(totals[: len(TARGETS)]):
        candidates = [index for index in remaining if features[index, target_label_index] == 1]
        if candidates:
            pick = min(candidates, key=lambda index: tie_breaks[index])
            selected.append(pick)
            remaining.remove(pick)
            counts += features[pick]
    while remaining:
        next_size = len(selected) + 1
        desired = totals * next_size / total
        best = None
        for index in remaining:
            after = counts + features[index]
            cost = float(np.mean(((after - desired) / np.maximum(desired, 1)) ** 2))
            candidate = (cost, tie_breaks[index], index)
            if best is None or candidate < best:
                best = candidate
        pick = best[2]
        selected.append(pick)
        remaining.remove(pick)
        counts += features[pick]
    return [rows[index] for index in selected]


def add_groups(rows, decisions):
    ids = [row["image_id"] for row in rows]
    dsu = DisjointSet(ids)
    by_base_group = defaultdict(list)
    for row in rows:
        by_base_group[row["base_group_key"]].append(row["image_id"])
    for members in by_base_group.values():
        for image_id in members[1:]:
            dsu.union(members[0], image_id)
    for decision in decisions:
        if decision["decision"] == "duplicate":
            dsu.union(decision["image_id_a"], decision["image_id_b"])
    components = defaultdict(list)
    for image_id in ids:
        components[dsu.find(image_id)].append(image_id)
    group_ids = {}
    duplicate_ids = {}
    duplicate_counter = 0
    for members in sorted(components.values(), key=lambda values: sorted(values)):
        keys = {next(row["base_group_key"] for row in rows if row["image_id"] == image_id) for image_id in members}
        analysis_id = stable_group_id(keys)
        confirmed_duplicate = any(
            decision["decision"] == "duplicate"
            and decision["image_id_a"] in members
            and decision["image_id_b"] in members
            for decision in decisions
        )
        duplicate_cluster_id = ""
        if confirmed_duplicate:
            duplicate_counter += 1
            duplicate_cluster_id = f"DC-{duplicate_counter:04d}"
        for image_id in members:
            group_ids[image_id] = analysis_id
            duplicate_ids[image_id] = duplicate_cluster_id
    output = []
    for row in rows:
        updated = dict(row)
        updated["analysis_group_id"] = group_ids[row["image_id"]]
        updated["duplicate_cluster_id"] = duplicate_ids[row["image_id"]]
        output.append(updated)
    return output


def finalize(root):
    artifacts = root / "phase0" / "artifacts"
    reports = root / "phase0" / "reports"
    preliminary_path = artifacts / "cohort_preliminary.csv"
    if not preliminary_path.exists():
        raise RuntimeError("Run the audit stage before finalization")
    with preliminary_path.open(newline="", encoding="utf-8") as handle:
        preliminary = list(csv.DictReader(handle))
    candidates_path = reports / "perceptual_duplicate_candidates.csv"
    with candidates_path.open(newline="", encoding="utf-8") as handle:
        candidates = list(csv.DictReader(handle))
    decisions, decisions_path = load_duplicate_decisions(root, candidates)
    rows = add_groups(preliminary, decisions)
    cohort_fields = [
        "image_id",
        "relative_path",
        "source_dataset",
        "source_subject_id",
        "duplicate_cluster_id",
        "analysis_group_id",
        "official_split",
        *TARGETS,
        *NON_TARGETS,
        "sha256",
    ]
    cohort_path = artifacts / "cohort.csv"
    write_csv(cohort_path, rows, cohort_fields)
    outer_assignments = assign_grouped_bins(rows, "analysis_group_id", OUTER_TEST_SIZES, SPLIT_SEED)
    for row in rows:
        row["outer_fold"] = str(outer_assignments[row["analysis_group_id"]] + 1)
    write_csv(artifacts / "outer_folds.csv", rows, ["image_id", "analysis_group_id", "outer_fold", "source_dataset", *TARGETS])
    fold_summary = []
    subset_manifest = []
    for fold in range(1, 6):
        test_rows = [row for row in rows if int(row["outer_fold"]) == fold]
        train_rows = [row for row in rows if int(row["outer_fold"]) != fold]
        validate_support(test_rows, f"outer fold {fold} test")
        val_size = 148 if len(train_rows) == 1192 else 147
        inner_bins = assign_grouped_bins(train_rows, "analysis_group_id", [val_size, 1044], SPLIT_SEED)
        validation_rows = [row for row in train_rows if inner_bins[row["analysis_group_id"]] == 0]
        fit_rows = [row for row in train_rows if inner_bins[row["analysis_group_id"]] == 1]
        validate_support(validation_rows, f"outer fold {fold} inner validation")
        validate_support(fit_rows, f"outer fold {fold} fit pool")
        write_csv(artifacts / "folds" / f"outer_fold_{fold}_test.csv", test_rows, cohort_fields)
        inner_rows = []
        for row in train_rows:
            assignment = dict(row)
            assignment["inner_role"] = "inner_validation" if inner_bins[row["analysis_group_id"]] == 0 else "fit_pool"
            inner_rows.append(assignment)
        write_csv(
            artifacts / "inner" / f"outer_fold_{fold}_assignments.csv",
            inner_rows,
            ["image_id", "analysis_group_id", "inner_role", "source_dataset", *TARGETS],
        )
        for seed, sizes in SUBSET_SIZES.items():
            ordered = stratified_order(fit_rows, seed)
            for size in sizes:
                subset = []
                for rank, row in enumerate(ordered[:size], start=1):
                    item = dict(row)
                    item["subset_rank"] = rank
                    subset.append(item)
                validate_support(subset, f"fold {fold} seed {seed} n={size}")
                subset_path = artifacts / "subsets" / f"fold_{fold}_seed_{seed}_n_{size}.csv"
                write_csv(subset_path, subset, ["image_id", "analysis_group_id", "subset_rank", "source_dataset", *TARGETS])
                subset_manifest.append(
                    {
                        "fold": fold,
                        "seed": seed,
                        "subset_rng_seed": seed,
                        "training_images": size,
                        "relative_path": str(subset_path.relative_to(root)),
                        "sha256": sha256_file(subset_path),
                    }
                )
        for role, role_rows in (("test", test_rows), ("inner_validation", validation_rows), ("fit_pool", fit_rows)):
            fold_summary.append(
                {
                    "outer_fold": fold,
                    "role": role,
                    "images": len(role_rows),
                    "analysis_groups": len({row["analysis_group_id"] for row in role_rows}),
                    **{f"{label}_positive": sum(int(row[label]) for row in role_rows) for label in TARGETS},
                    **{f"{source}_images": sum(row["source_dataset"] == source for row in role_rows) for source in SOURCES},
                }
            )
    summary_fields = [
        "outer_fold",
        "role",
        "images",
        "analysis_groups",
        *[f"{label}_positive" for label in TARGETS],
        *[f"{source}_images" for source in SOURCES],
    ]
    write_csv(reports / "split_support.csv", fold_summary, summary_fields)
    write_csv(
        reports / "subset_manifest.csv",
        subset_manifest,
        ["fold", "seed", "subset_rng_seed", "training_images", "relative_path", "sha256"],
    )
    artifact_files = sorted(path for path in artifacts.rglob("*") if path.is_file())
    hashes = [
        {"relative_path": str(path.relative_to(root)), "size_bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in artifact_files
    ]
    write_csv(reports / "artifact_hashes.csv", hashes, ["relative_path", "size_bytes", "sha256"])
    packages = {}
    for package in ("numpy", "pandas", "pillow", "opencv-python", "scikit-learn", "iterative-stratification"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not installed"
    environment = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "split_seed": SPLIT_SEED,
        "inner_validation_split_seed": SPLIT_SEED,
        "subset_rng_seeds": sorted(SUBSET_SIZES),
        "script_sha256": sha256_file(Path(__file__)),
        "cohort_sha256": sha256_file(cohort_path),
        "duplicate_decisions_path": str(decisions_path.relative_to(root)) if decisions_path.exists() else None,
        "duplicate_decisions_sha256": sha256_file(decisions_path) if decisions_path.exists() else None,
    }
    write_json(reports / "environment.json", environment)
    source_counts = Counter(row["source_dataset"] for row in rows)
    report_lines = [
        "# Phase 0 provenance and acceptance report",
        "",
        f"Generated: {environment['created_utc']}",
        "",
        "## Cohort",
        "",
        f"- Official cleaned rows: 2,208",
        f"- Eligible study rows: {len(rows):,}",
        f"- Analysis groups: {len({row['analysis_group_id'] for row in rows}):,}",
        f"- Confirmed duplicate clusters: {len({row['duplicate_cluster_id'] for row in rows if row['duplicate_cluster_id']}):,}",
        f"- Sources: " + ", ".join(f"{key}={value}" for key, value in sorted(source_counts.items())),
        f"- Target positives: " + ", ".join(f"{label}={sum(int(row[label]) for row in rows)}" for label in TARGETS),
        "",
        "## Acceptance checks",
        "",
        "- PASS: Cohort contains exactly 1,489 images.",
        "- PASS: Every cohort path resolves to exactly one local image.",
        "- PASS: Image IDs and SHA-256 values are unique.",
        "- PASS: Every target value is binary and every cohort row has a positive target.",
        "- PASS: Every outer test, inner-validation, fit, and training subset has both target values.",
        "- PASS: Analysis groups do not cross outer or inner split boundaries.",
        "- PASS: Every fold contains exactly 1,044 fit-eligible images.",
        "- PASS: Nested subset files follow the experiment sizes and seeds.",
        "",
        "## Important provenance limitation",
        "",
        "The official MuReD CSV files provide image IDs and labels but no subject field. ARIA subject IDs are derived from the documented filename structure. STARE and RFMiD use the image ID as the base group key, as required when a source subject identifier is unavailable.",
        "",
    ]
    (reports / "provenance_report.md").write_text("\n".join(report_lines), encoding="utf-8")


def clean_generated(root):
    for path in (root / "phase0" / "artifacts", root / "phase0" / "reports"):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--stage", choices=("audit", "finalize", "all"), default="all")
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.clean:
        clean_generated(root)
    candidates = None
    if args.stage in {"audit", "all"}:
        candidates = audit_cohort(root)
        print(f"Audit complete: {len(candidates)} perceptual duplicate candidates")
    if args.stage in {"finalize", "all"}:
        if candidates is None:
            candidates_path = root / "phase0" / "reports" / "perceptual_duplicate_candidates.csv"
            if not candidates_path.exists():
                raise RuntimeError("Run the audit stage first")
        finalize(root)
        print("Phase 0 finalization complete")


if __name__ == "__main__":
    main()

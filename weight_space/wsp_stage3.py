"""Stage 3 (final exam): score the unedited model and the frozen edits A, D, E once on every fold's test images.

Edits are built from training images only, exactly as in stage 2. Writes outputs/stage3/.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import wsp_lib as W

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--weights", required=True)
parser.add_argument("--out", default=str(W.HERE / "outputs" / "stage3"))
args = parser.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
start = time.time()

rows, predictions = [], []
for fold in range(1, 6):
    train_images, train_labels = W.load_split_images(Path(args.data), fold, splits=("train",))["train"]
    model = W.load_model(Path(args.weights), fold, device)
    edits = {"unedited": model}
    edits.update({name: program(model, train_images, train_labels, device)
                  for name, program in W.FINAL_PROGRAMS.items()})
    test_images, test_labels, frame = W.load_test_images(Path(args.data), fold)
    for name, edited in edits.items():
        logits = W.run(edited, test_images, device, capture=None)[0]
        macro, per = W.auc(test_labels, logits)
        rows.append({"fold": fold, "edit": name, "test_auc": macro, **{f"test_{k}": v for k, v in per.items()},
                     **W.weight_diff(model, edited)})
        predictions.append(pd.DataFrame({"fold": fold, "edit": name, "image_id": frame["image_id"],
                                         **{f"label_{t}": test_labels[:, i] for i, t in enumerate(W.TARGETS)},
                                         **{f"logit_{t}": logits[:, i] for i, t in enumerate(W.TARGETS)}}))
        print(f"[{time.time() - start:5.1f}s] fold {fold} {name:26s} test {macro:.4f} DN {per['DN']:.4f}", flush=True)
    del edits, model, train_images, test_images

frame = pd.DataFrame(rows)
base = frame[frame.edit == "unedited"].set_index("fold")
frame["change"] = frame.test_auc - frame.fold.map(base.test_auc)
frame["dn_change"] = frame.test_DN - frame.fold.map(base.test_DN)
frame.to_csv(OUT / "test.csv", index=False)
pd.concat(predictions).to_csv(OUT / "test_predictions.csv", index=False)
summary = frame.groupby("edit", sort=False).agg(
    mean_test=("test_auc", "mean"), sd=("test_auc", "std"), mean_change=("change", "mean"),
    folds_better=("change", lambda c: int((c > 0).sum())), folds_worse=("change", lambda c: int((c < 0).sum())),
    mean_DN=("test_DN", "mean"), folds_dn_better=("dn_change", lambda c: int((c > 0).sum())),
    **{f"mean_{t}": (f"test_{t}", "mean") for t in W.TARGETS if t != "DN"})
summary.to_csv(OUT / "summary.csv")
print("\n" + summary.round(4).to_string(), flush=True)

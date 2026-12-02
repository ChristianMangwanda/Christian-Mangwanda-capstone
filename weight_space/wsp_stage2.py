"""Stage 2: apply the five fixed edit programs to every fold's own weights and score validation only.

Settings were frozen after stage 1 (fold 1). Folds 2-5 are the check; fold 1 is shown for reference.
No gradients and no test images. Writes outputs/stage2/validation.csv.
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
parser.add_argument("--out", default=str(W.HERE / "outputs" / "stage2"))
args = parser.parse_args()
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
start = time.time()


def augmented_features(model, images, labels):
    torch.manual_seed(W.SEED)
    views = [W.run(model, images, device, augment=True)[1] for _ in range(4)]
    return np.concatenate(views), np.tile(labels, (4, 1))


def head_refit(model, images, labels):
    """Edit A: ridge regression on augmented training features (strength 0.1), mixed 50/50 with the learned head."""
    X, Y = augmented_features(model, images, labels)
    Wr, br = W.ridge_fit(X, Y, 0.1)
    return W.blend_head(model, X, Wr, br, 0.5)


PROGRAMS = {
    "A: head refit": lambda m, im, lab: head_refit(m, im, lab),
    "B: mHC update x0.5": lambda m, im, lab: W.mhc_update_scale(m, 0.5),
    "C: mHC x0.5 + head refit": lambda m, im, lab: head_refit(W.mhc_update_scale(m, 0.5), im, lab),
    "D: mHC update x1.5": lambda m, im, lab: W.mhc_update_scale(m, 1.5),
    "E: trim DKA + prune 10%": lambda m, im, lab: W.prune_backbone(W.dka_trim(m, 27), 0.1),
}

rows = []
for fold in range(1, 6):
    data = W.load_split_images(Path(args.data), fold)
    train_images, train_labels = data["train"]
    val_images, val_labels = data["validation"]
    model = W.load_model(Path(args.weights), fold, device)
    edits = {"unedited": model}
    edits.update({name: program(model, train_images, train_labels) for name, program in PROGRAMS.items()})
    for name, edited in edits.items():
        macro, per = W.auc(val_labels, W.run(edited, val_images, device, capture=None)[0])
        rows.append({"fold": fold, "edit": name, "validation_auc": macro, **{f"val_{k}": v for k, v in per.items()},
                     **W.weight_diff(model, edited)})
        print(f"[{time.time() - start:5.1f}s] fold {fold} {name:26s} val {macro:.4f} DN {per['DN']:.4f}", flush=True)
    del data, edits, model

frame = pd.DataFrame(rows)
base = frame[frame.edit == "unedited"].set_index("fold")
frame["change"] = frame.validation_auc - frame.fold.map(base.validation_auc)
frame["dn_change"] = frame.val_DN - frame.fold.map(base.val_DN)
frame.to_csv(OUT / "validation.csv", index=False)

check = frame[frame.fold > 1]
summary = check.groupby("edit", sort=False).agg(
    mean_val=("validation_auc", "mean"), mean_change=("change", "mean"),
    folds_better=("change", lambda c: int((c > 0).sum())), mean_dn_change=("dn_change", "mean"))
summary.to_csv(OUT / "summary_folds2to5.csv")
print("\nFolds 2-5 (the check):\n" + summary.round(4).to_string(), flush=True)

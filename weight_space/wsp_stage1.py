"""Stage 1: read the fold 1 CNN + DKA + mHC weights, then score every edit program on fold 1 validation.

No gradients and no test images. Writes outputs/stage1/: reading.json, edits.csv and kernel/head arrays.
Usage: python wsp_stage1.py --data DIR --weights DIR [--out DIR]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import wsp_lib as W

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--weights", required=True)
parser.add_argument("--out", default=str(W.HERE / "outputs" / "stage1"))
parser.add_argument("--fold", type=int, default=1)
args = parser.parse_args()

OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = False
start = time.time()


def log(message):
    print(f"[{time.time() - start:6.1f}s] {message}", flush=True)


data = W.load_split_images(Path(args.data), args.fold)
train_images, train_labels = data["train"]
val_images, val_labels = data["validation"]
model = W.load_model(Path(args.weights), args.fold, device)
log(f"fold {args.fold}: {len(train_labels)} train, {len(val_labels)} validation images on {device}")

# ---------------------------------------------------------------- reading
reading = {"fold": args.fold, "validation_positives": dict(zip(W.TARGETS, val_labels.sum(0).astype(int).tolist())),
           "weight_table": W.weight_table(model), "total_weights": W.count_params(model)}

train_logits, train_feats = W.run(model, train_images, device)
val_logits, val_feats = W.run(model, val_images, device)
reading["train_auc_clean"], reading["train_auc_clean_per_class"] = W.auc(train_labels, train_logits)
reading["validation_auc"], reading["validation_auc_per_class"] = W.auc(val_labels, val_logits)
log(f"unedited: train {reading['train_auc_clean']:.4f}, validation {reading['validation_auc']:.4f}")

# Four augmented views of every training image, for closed-form fits that should not lean on memorized images.
torch.manual_seed(W.SEED)
aug = [W.run(model, train_images, device, augment=True) for _ in range(4)]
aug_logits = np.concatenate([a[0] for a in aug])
aug_feats = np.concatenate([a[1] for a in aug])
aug_labels = np.tile(train_labels, (4, 1))
reading["train_auc_augmented"], _ = W.auc(aug_labels, aug_logits)
log(f"augmented train AUC {reading['train_auc_augmented']:.4f}")

# DKA: map size, the part of the 51x51 kernel that can ever touch a real pixel, and how much each channel writes.
height, width = W.adapter_map_size(model, device)
used = 2 * max(height, width) - 1
large = model.adapter.large.weight.detach().float().cpu().numpy()[:, 0]
cut = (large.shape[-1] - used) // 2
inside = (large[:, cut:cut + used, cut:cut + used] ** 2).sum()
reading["dka"] = {
    "map_size": [height, width], "large_kernel": large.shape[-1], "used_window": used,
    "large_kernel_weights": int(large.size), "used_weights": int(large.shape[0] * used * used),
    "dead_share": 1 - used * used / large.shape[-1] ** 2,
    "energy_share_inside_used_window": float(inside / (large ** 2).sum()),
    **W.adapter_stats(model, train_images, device),
}
np.save(OUT / "dka_large_kernels.npy", large)
np.save(OUT / "dka_small_kernels.npy", model.adapter.small.weight.detach().float().cpu().numpy()[:, 0])
log(f"DKA map {height}x{width}: only the central {used}x{used} of {large.shape[-1]}x{large.shape[-1]} is used "
    f"({reading['dka']['dead_share']:.0%} dead); DKA changes its input by {reading['dka']['relative_change']:.3%}")

reading["mhc"] = W.mhc_stats(model, train_images, device)

# Head: its weights and how each final feature relates to DN in training images.
head = model.head.weight.detach().float().cpu().numpy()
np.save(OUT / "head_weights.npy", head)
dn = W.TARGETS.index("DN")
corr = np.array([np.corrcoef(train_feats[:, j], train_labels[:, dn])[0, 1] if train_feats[:, j].std() > 0 else 0
                 for j in range(train_feats.shape[1])])
np.save(OUT / "dn_feature_correlation.npy", corr)
reading["head"] = {"dead_features": int((train_feats.std(0) < 1e-6).sum()),
                   "dn_weight_vs_correlation": float(np.corrcoef(head[dn], np.nan_to_num(corr))[0, 1])}
(OUT / "reading.json").write_text(json.dumps(reading, indent=1))
log("reading saved")

# ---------------------------------------------------------------- edits
rows = []


def score(family, name, edited, note=""):
    logits, _ = W.run(edited, val_images, device, capture=None)
    macro, per = W.auc(val_labels, logits)
    diff = W.weight_diff(model, edited)
    gap = float(np.abs(logits - val_logits).max())
    rows.append({"family": family, "edit": name, "validation_auc": macro,
                 "change": macro - reading["validation_auc"], **{f"val_{k}": v for k, v in per.items()},
                 **diff, "max_logit_change": gap, "note": note})
    log(f"{family:12s} {name:34s} val {macro:.4f} ({macro - reading['validation_auc']:+.4f}) "
        f"DN {per['DN']:.4f} changed {diff['weights_changed']:>8d} params {diff['params_after']}")


score("unedited", "as learned", model)

# Reading checks: trimming the dead kernel area must change nothing.
score("DKA", f"trim kernels to {used}x{used}", W.dka_trim(model, used), "exactness check")
score("DKA", f"trim kernels to {used - 8}x{used - 8}", W.dka_trim(model, used - 8))
score("DKA", "trim kernels to 15x15", W.dka_trim(model, 15))
for s in (0.0, 0.5, 1.5, 2.0, 3.0):
    score("DKA", f"strength x{s}", W.dka_scale(model, s))
order = np.argsort(reading["dka"]["channel_energy_share"])  # weakest first, no labels used
for k in (4, 8, 12):
    score("DKA", f"drop {k} weakest channels", W.dka_drop_channels(model, order[:k].tolist()))
for c in range(16):  # reading: one channel at a time
    score("DKA channel", f"drop channel {c}", W.dka_drop_channels(model, [c]))

for s in (0.0, 0.5, 0.75, 1.25, 1.5, 2.0):
    score("mHC", f"update x{s}", W.mhc_update_scale(model, s), "x0 = neck does nothing" if s == 0 else "")
score("mHC", "fixed average matrices (router deleted)", W.mhc_fixed(model, reading["mhc"]))

score("closed-form", "BatchNorm averages from clean train", W.bn_recalibrate(model, train_images, device, False))
score("closed-form", "BatchNorm averages from augmented train", W.bn_recalibrate(model, train_images, device, True))

for source, X, Y in (("clean", train_feats, train_labels), ("augmented", aug_feats, aug_labels)):
    for strength in (1e-3, 1e-2, 1e-1, 1.0):
        Wr, br = W.ridge_fit(X, Y, strength)
        for mix in (0.5, 1.0):
            score("closed-form", f"ridge head ({source}, {strength:g}, mix {mix})",
                  W.blend_head(model, X, Wr, br, mix))

for scope in ("DN only", "all classes"):
    classes = [dn] if scope == "DN only" else list(range(len(W.TARGETS)))
    for shrink in (0.1, 0.5):
        Wl = np.zeros((aug_feats.shape[1], len(W.TARGETS)))
        for c in classes:
            Wl[:, c] = W.lda_direction(aug_feats, aug_labels[:, c], shrink)
        for mix in (0.2, 0.5):
            score("closed-form", f"LDA {scope} (shrink {shrink}, mix {mix})",
                  W.blend_head(model, aug_feats, Wl, np.zeros(len(W.TARGETS)), mix, classes))

for fraction in (0.1, 0.3, 0.5, 0.7, 0.9):
    score("compression", f"prune {fraction:.0%} of backbone conv weights", W.prune_backbone(model, fraction))
both = W.mhc_fixed(W.dka_trim(model, used), reading["mhc"])
score("compression", "trim DKA + fixed mHC", both)

frame = pd.DataFrame(rows)
frame.to_csv(OUT / "edits.csv", index=False)
log(f"{len(frame) - 1} edits scored; saved {OUT / 'edits.csv'}")

"""Prototype three chart styles for the story notebook. Run from resnet50/."""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.cwd().parent / "baseline_cnn"))
from plots import REFERENCE, SURFACE, TEST_COLOR, TEXT_PRIMARY, TEXT_SECONDARY, apply_style  # noqa: E402

HERE = Path.cwd()
CNN, RES = HERE.parent / "baseline_cnn" / "outputs", HERE / "outputs"
OUT = HERE / "figures" / "chart_options"
OUT.mkdir(parents=True, exist_ok=True)

STEPS = [  # (step title, [(label, folder, chosen?)])
    ("1. The CNN", [("Tuned CNN", CNN / "finetune/base/tuned_cnn", False),
                    ("Tuned CNN + DKA + mHC", CNN / "finetune/saved/ft_dka_mhc", True)]),
    ("2. ResNet50 as it is", [("ResNet50 as it is", RES / "baseline/resnet50", True)]),
    ("3. Tuning round 1", [("lower learning rate", RES / "round1/lr_3e-5", False),
                           ("stronger augmentation", RES / "round1/strong_aug", False),
                           ("more regularization", RES / "round1/regularized", False),
                           ("freeze first two stages", RES / "round1/freeze_2", True),
                           ("class weighting", RES / "round1/class_weighted", False)]),
    ("4. Tuning round 2", [("frozen + stronger augmentation", RES / "round2/freeze_2_strong_aug", True),
                           ("frozen + 384 px images", RES / "round2/freeze_2_384", False)]),
    ("5. Add DKA / mHC", [("+ extra training only (control)", RES / "addons/ft_control", False),
                          ("+ DKA", RES / "addons/ft_dka", False),
                          ("+ mHC", RES / "addons/ft_mhc", False),
                          ("+ DKA + mHC", RES / "addons/ft_dka_mhc", False)]),
    ("6. Tune DKA + mHC", [("narrower mHC", RES / "addon_round1/ft_dka_mhc_w64", False),
                           ("lower add-on learning rate", RES / "addon_round1/ft_dka_mhc_lr1e-4", False),
                           ("frozen ResNet", RES / "addon_round1/ft_dka_mhc_frozen", False),
                           ("from the ImageNet start", RES / "addon_round1/dka_mhc_imagenet", False),
                           ("frozen ResNet + narrower mHC", RES / "addon_round2/ft_dka_mhc_frozen_w64", False)]),
]


def mean_test(folder, key="test_macro_auc"):
    return float(np.mean([json.loads((Path(f"{folder}_fold{f}_seed42") / "metrics.json").read_text())[key]
                          for f in range(1, 6)]))


rows = [{"step": s, "label": l, "test": mean_test(p), "chosen": c} for s, items in STEPS for l, p, c in items]
table = pd.DataFrame(rows)
BEST_CNN, TUNED = 0.9097, table.loc[table["label"] == "frozen + stronger augmentation", "test"].iloc[0]

# ---------------------------------------------------------------- A: progress line
apply_style()
milestones = [("Tuned CNN", 0.9036, "CNN"), ("Tuned CNN\n+ DKA + mHC", BEST_CNN, "CNN"),
              ("ResNet50\nas it is", table.loc[table["label"] == "ResNet50 as it is", "test"].iloc[0], "ResNet"),
              ("Tuned\nResNet50", TUNED, "ResNet"),
              ("Tuned ResNet50\n+ DKA + mHC", table.loc[table["label"] == "+ DKA + mHC", "test"].iloc[0], "ResNet")]
fig, ax = plt.subplots(figsize=(9, 4.2))
x = np.arange(len(milestones))
ys = [m[1] for m in milestones]
ax.plot(x, ys, color="#c9c8c3", linewidth=2, zorder=1)
for xi, (name, y, kind) in zip(x, milestones):
    ax.plot(xi, y, "o", markersize=14, color=TEST_COLOR if kind == "ResNet" else REFERENCE,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=2)
    ax.annotate(f"{y:.3f}", (xi, y), xytext=(0, 14), textcoords="offset points", ha="center",
                fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
ax.axhline(BEST_CNN, color=REFERENCE, linestyle="--", linewidth=1)
ax.text(len(x) - 0.5, BEST_CNN - 0.0015, "best CNN", color=TEXT_SECONDARY, fontsize=9, ha="right", va="top")
ax.set_xticks(x, [m[0] for m in milestones])
ax.set_xlim(-0.5, len(x) - 0.5)
ax.set_ylim(0.895, 0.932)
ax.set_ylabel("Test AUC (average of 5 folds)")
ax.set_title("A. Progress: test AUC at each milestone (grey = CNN, green = ResNet50)")
fig.tight_layout()
fig.savefig(OUT / "A_progress_line.png", dpi=170)

# ---------------------------------------------------------------- B: did it help? (difference from the reference)
apply_style()
part = table[table["step"] == "6. Tune DKA + mHC"].copy()
part = pd.concat([table[table["label"] == "+ DKA + mHC"].assign(label="DKA + mHC as it was"), part])
part["diff"] = part["test"] - TUNED
part = part.iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 3.8))
y = np.arange(len(part))
ax.axvline(0, color=TEXT_SECONDARY, linewidth=1.2)
ax.hlines(y, 0, part["diff"], color="#d9d8d3", linewidth=3, zorder=1)
for yi, d in zip(y, part["diff"]):
    ax.plot(d, yi, "o", markersize=11, color=TEST_COLOR if d > 0.0005 else REFERENCE,
            markeredgecolor=SURFACE, markeredgewidth=2, zorder=2)
    ax.annotate("0.000 (tie)" if abs(d) < 0.0005 else f"{d:+.3f}", (d, yi), xytext=(-10 if d < 0 else 10, 0), textcoords="offset points",
                ha="right" if d < 0 else "left", va="center", fontsize=10, color=TEXT_PRIMARY)
ax.set_yticks(y, part["label"])
ax.set_xlim(-0.022, 0.012)
ax.text(0.0005, len(part) - 0.35, "better →", color=TEST_COLOR, fontsize=9)
ax.text(-0.0005, len(part) - 0.35, "← worse", color=TEXT_SECONDARY, fontsize=9, ha="right")
ax.set_xlabel(f"Change in test AUC vs. the tuned ResNet50 ({TUNED:.3f})")
ax.set_title("B. Did it help? ResNet50 + DKA + mHC versions vs. the tuned ResNet50")
ax.set_ylim(-0.6, len(part) - 0.1)
fig.tight_layout()
fig.savefig(OUT / "B_did_it_help.png", dpi=170)

# ---------------------------------------------------------------- C: one scoreboard of every version
apply_style()
order = table.copy()
fig, ax = plt.subplots(figsize=(9.5, 8.6))
ypos, labels, y = [], [], 0
step_bands = []
for step, group in order.groupby("step", sort=False):
    start = y
    for _, r in group.iterrows():
        ypos.append(y)
        labels.append(r["label"])
        y += 1
    step_bands.append((step, start, y - 1))
    y += 0.8
ypos = np.array(ypos)
ax.axvline(TUNED, color=TEST_COLOR, linestyle="--", linewidth=1)
ax.axvline(BEST_CNN, color=REFERENCE, linestyle=":", linewidth=1.2)
for yi, (_, r) in zip(ypos, order.iterrows()):
    filled = r["chosen"]
    ax.plot(r["test"], yi, "o", markersize=11, markerfacecolor=TEST_COLOR if filled else SURFACE,
            markeredgecolor=TEST_COLOR if filled else REFERENCE, markeredgewidth=2)
    ax.annotate(f"{r['test']:.3f}", (r["test"], yi), xytext=(10, 0), textcoords="offset points", va="center",
                fontsize=9, color=TEXT_PRIMARY if filled else TEXT_SECONDARY,
                fontweight="bold" if filled else "normal")
for step, a, b in step_bands:
    ax.text(0.8925, a - 0.75, step, fontsize=10, fontweight="bold", color=TEXT_PRIMARY)
ax.set_yticks(ypos, labels)
ax.invert_yaxis()
ax.set_xlim(0.892, 0.94)
ax.text(TUNED, -1.6, " tuned ResNet50", color=TEST_COLOR, fontsize=9)
ax.text(BEST_CNN, -1.6, "best CNN ", color=TEXT_SECONDARY, fontsize=9, ha="right")
ax.set_ylim(ypos.max() + 0.8, -2.0)
ax.set_xlabel("Test AUC (average of 5 folds).  Filled = the version we chose at that step")
ax.set_title("C. Everything we tried, in order")
fig.tight_layout()
fig.savefig(OUT / "C_scoreboard.png", dpi=170)
print("saved to", OUT)

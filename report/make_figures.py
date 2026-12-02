"""Draw the three figures for the two-page project report.

Reads saved metrics only (no training). Run from the repository root:
    python report/make_figures.py
"""
import glob
import json
import statistics as st
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path("report/figures")
OUT.mkdir(parents=True, exist_ok=True)

TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
TEST = "#1baf7a"        # test green, same as the notebooks
TEST_LIGHT = "#9fdcc4"  # per-fold dots
BOX = "#eef2f7"
DKA_FILL = "#fdebd9"
MHC_FILL = "#ece6f6"
FROZEN_FILL = "#dcdcd8"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "text.color": TEXT,
    "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "figure.dpi": 100,
})


def folds(pattern):
    files = sorted(glob.glob(pattern + "/metrics.json"))
    assert len(files) == 5, (pattern, len(files))
    return [json.load(open(f))["test_macro_auc"] for f in files]


# ---------------------------------------------------------------- figure 1: architectures
def box(ax, x, y, w, h, text, fill=BOX, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=fill, edgecolor="#5b6b80", linewidth=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.6,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y),
                arrowprops=dict(arrowstyle="-|>", color="#5b6b80", lw=0.9, mutation_scale=8))


def row(ax, y, items):
    w, gap, h = 1.30, 0.17, 0.62
    x = 0.0
    for i, (text, fill) in enumerate(items):
        box(ax, x, y, w, h, text, fill)
        if i < len(items) - 1:
            arrow(ax, x + w, x + w + gap, y + h / 2)
        x += w + gap


fig, ax = plt.subplots(figsize=(7.5, 1.85))
ax.set_xlim(-0.05, 14.6)
ax.set_ylim(-0.1, 2.25)
ax.axis("off")
ax.text(0, 2.12, "From-scratch CNN  (2.36M weights, all trained)", fontsize=9, fontweight="bold")
row(ax, 1.2, [
    ("Image\n224×224", BOX), ("Block 1\n32 ch", BOX), ("Block 2\n64 ch", BOX),
    ("Block 3\n128 ch", BOX), ("Block 4\n256 ch", BOX), ("DKA\nadapter", DKA_FILL),
    ("Block 5\n256 ch", BOX), ("Pool\n256", BOX), ("mHC\nneck", MHC_FILL), ("Classifier\n5 labels", BOX),
])
ax.text(0, 0.92, "Pretrained ResNet50  (23.5M weights, ImageNet start)", fontsize=9, fontweight="bold")
row(ax, 0.0, [
    ("Image\n224×224", BOX), ("Stem\n(frozen)", FROZEN_FILL), ("Layer 1\n(frozen)", FROZEN_FILL),
    ("Layer 2\n512 ch", BOX), ("Layer 3\n1024 ch", BOX), ("DKA\nadapter", DKA_FILL),
    ("Layer 4\n2048 ch", BOX), ("Pool\n2048", BOX), ("mHC\nneck", MHC_FILL), ("Classifier\n5 labels", BOX),
])
fig.savefig(OUT / "fig1_architectures.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)


# ---------------------------------------------------------------- figure 2: progress line
milestones = [
    ("CNN\nbaseline*", 0.878),
    ("CNN 5-fold\n(3×3, ↑filters)", 0.882),
    ("+ strong\naugmentation", 0.899),
    ("+ DKA + mHC\n(fine-tuned)†", None),
    ("ResNet50\nas it is", None),
    ("Tuned\nResNet50", None),
]
models = {
    "Tuned CNN (retrained base)": folds("baseline_cnn/outputs/finetune/base/tuned_cnn_fold*_seed42"),
    "Tuned CNN + DKA + mHC": folds("baseline_cnn/outputs/finetune/finetuned/ft_dka_mhc_fold*_seed42"),
    "ResNet50 as it is": folds("resnet50/outputs/baseline/*fold*"),
    "Tuned ResNet50": folds("resnet50/outputs/round2/freeze_2_strong_aug_fold*"),
    "Tuned ResNet50 + DKA + mHC": folds("resnet50/outputs/addons/ft_dka_mhc_fold*"),
}
means = {k: st.mean(v) for k, v in models.items()}
sds = {k: st.stdev(v) for k, v in models.items()}
milestones[3] = (milestones[3][0], means["Tuned CNN + DKA + mHC"])
milestones[4] = (milestones[4][0], means["ResNet50 as it is"])
milestones[5] = (milestones[5][0], means["Tuned ResNet50"])

fig, ax = plt.subplots(figsize=(7.2, 2.15))
xs = range(len(milestones))
ys = [v for _, v in milestones]
ax.axvspan(-0.5, 3.5, color="#f6f6f4", zorder=0)
ax.plot(xs, ys, color="#c9c8c3", lw=2, zorder=1)
ax.scatter(xs, ys, s=46, color=TEST, edgecolor="white", linewidth=1.5, zorder=3)
for x, y in zip(xs, ys):
    ax.text(x, y + 0.0035, f"{y:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
ax.set_xticks(list(xs), [m for m, _ in milestones], fontsize=8)
ax.set_xlim(-0.5, len(milestones) - 0.5)
ax.set_ylim(0.870, 0.942)
ax.set_ylabel("Test macro AUC")
ax.text(1.5, 0.937, "From-scratch CNN", ha="center", fontsize=8.5, color=MUTED)
ax.text(4.5, 0.937, "Pretrained ResNet50", ha="center", fontsize=8.5, color=MUTED)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=0)
fig.savefig(OUT / "fig2_progress.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)


# ---------------------------------------------------------------- figure 3: final comparison
order = list(models)
fig, ax = plt.subplots(figsize=(7.2, 1.95))
for i, name in enumerate(order):
    y = len(order) - 1 - i
    ax.scatter(models[name], [y] * 5, s=26, color=TEST_LIGHT, edgecolor="white", linewidth=0.8, zorder=2)
    ax.scatter([means[name]], [y], s=70, color=TEST, edgecolor="white", linewidth=1.5, zorder=3)
    ax.text(0.947, y, f"{means[name]:.3f} ± {sds[name]:.3f}", va="center", fontsize=8.5)
ax.set_yticks(range(len(order)), list(reversed(order)), fontsize=8.5)
ax.set_xlim(0.872, 0.968)
ax.set_xticks([0.88, 0.90, 0.92, 0.94])
ax.set_xlabel("Test macro AUC   (small dots = the 5 folds, large dot = mean; text = mean ± SD across folds)")
ax.axhline(2.5, color="#bdbcb7", lw=0.8)
ax.grid(axis="x", color=GRID, lw=0.8)
ax.set_axisbelow(True)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.tick_params(length=0)
fig.savefig(OUT / "fig3_final_comparison.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

for k in order:
    print(f"{k:30s} mean {means[k]:.4f}  sd {sds[k]:.4f}  folds {[round(v, 3) for v in models[k]]}")

"""Build resnet50/resnet50_dka_mhc.ipynb. Usage: python build_addons_nb.py OUT.ipynb [--run]"""
import sys

import nbformat as nbf

out, run = sys.argv[1], "--run" in sys.argv
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# Fine-tuning DKA and mHC onto the tuned ResNet50

**Starting point.** The tuned ResNet50 from round 2. Its first two stages (the stem and layer1) are frozen, and it uses
stronger augmentation. It scored 0.924 test macro AUC over 5 folds, with DN at 0.889. Its trained weights are saved
for each fold.

**What we test.** We use the same two-stage method that worked for the CNN (`baseline_cnn/finetune_dka_mhc.ipynb`),
where DKA + mHC raised the tuned CNN from 0.904 to 0.910:

1. **Start from the trained ResNet** of each fold. Nothing is trained again from ImageNet.
2. **Insert an add-on.** Each add-on's last layer starts at zero, so at first the model predicts **exactly like the
   tuned ResNet**.
3. **Train up to 40 more epochs** (stop after 15 without a validation gain). The add-on learns at 0.001, like a new
   layer. The trained ResNet learns at 0.00001, 10× slower than it was trained, so it adjusts without forgetting.
4. **Validation picks the best epoch, including epoch 0** (the tuned ResNet before any extra training). If no epoch
   beats it, the tuned ResNet is kept unchanged. That means the add-on did not help.

| Model | Added part | Where | Added weights |
|---|---|---|---|
| Tuned ResNet50 | none | — | — |
| + extra training *(control)* | none | — | 0 |
| + DKA | 51×51 and 5×5 depthwise filters, width 64 | between layer3 and layer4 (1024 channels) | 0.3M |
| + mHC | 4-stream neck, 4 blocks, width 512 | after pooling (2048 features), before the head | 9.2M |
| + DKA + mHC | both | both | 9.5M |

DKA and mHC are the same parts as in the CNN. The widths are scaled to the ResNet in the same ratio (DKA:
channels / 16; mHC: features / 4). The frozen stages and stronger augmentation stay as in the tuned ResNet.

**The control.** Training 40 more epochs might help on its own, with no add-on. So the plain ResNet gets the same
extra training. An add-on counts as helping only if it beats **both** the tuned ResNet and the control.

**How we judge.** As before, validation chooses and test is the final exam. Validation can never fall below the
tuned ResNet here, because epoch 0 is always an option. So the fair validation comparison is with the control,
which has the same option."""),
code("""from pathlib import Path
import dataclasses
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display

from resnet_lib import ResNetConfig, TARGETS, load_data, train_resnet
from resnet_plots import plot_class_comparison
from plots import (TEST_COLOR, TRAIN_COLOR, VALIDATION_COLOR, apply_style, plot_cv_folds, plot_metric_dots,
                   plot_overfitting, save)

HERE = Path.cwd()
DATA_DIR = next(p for p in [Path.home() / "capstone_baseline" / "data", Path.home() / "capstone_data" / "baseline_cnn_fold1"]
                if (p / "fold1_split.csv").exists())
CNN_DIR = next(p for p in [HERE.parent / "baseline_cnn" / "outputs", HERE / "cnn_reference"] if p.exists())
BASE_DIR = HERE / "outputs" / "round2"
OUTPUT_DIR = HERE / "outputs" / "addons"
FIGURES = HERE / "figures" / "addons"
FOLDS, SEED = [1, 2, 3, 4, 5], 42

TUNED = ResNetConfig(name="freeze_2_strong_aug", frozen_stages=2, augmentation="strong")
STAGE_B = dict(learning_rate=1e-3, backbone_lr_scale=0.01, max_epochs=40, patience=15, save_weights=False)
VARIANTS = {
    "+ extra training (control)": dataclasses.replace(TUNED, name="ft_control", **STAGE_B),
    "+ DKA": dataclasses.replace(TUNED, name="ft_dka", adapter="dka", **STAGE_B),
    "+ mHC": dataclasses.replace(TUNED, name="ft_mhc", neck="mhc", **STAGE_B),
    "+ DKA + mHC": dataclasses.replace(TUNED, name="ft_dka_mhc", adapter="dka", neck="mhc", **STAGE_B),
}
BASE_LABEL, CONTROL = "Tuned ResNet50", "+ extra training (control)"
ORDER = [BASE_LABEL, *VARIANTS]
ADDONS = [label for label in VARIANTS if label != CONTROL]


def base_dir(fold):
    return BASE_DIR / f"{TUNED.name}_fold{fold}_seed{SEED}"


def run_dir(label, fold):
    return base_dir(fold) if label == BASE_LABEL else OUTPUT_DIR / f"{VARIANTS[label].name}_fold{fold}_seed{SEED}"


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pd.set_option("display.precision", 3)
print("device:", device, "| data:", DATA_DIR)"""),
md("""## Training

20 runs: 4 models × 5 folds. Every run of a fold starts from that fold's saved tuned ResNet. Finished runs are
loaded, not retrained."""),
code(f"""RUN = {run}  # True only on the GPU server
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = OUTPUT_DIR / "training.log"

def log(line):
    with LOG.open("a") as handle:
        handle.write(line + "\\n")

for fold in FOLDS:
    data = None
    for label, config in VARIANTS.items():
        if (run_dir(label, fold) / "metrics.json").exists():
            continue
        if not RUN:
            print(f"{{label}}, fold {{fold}}: not trained yet (RUN is False)")
            continue
        data = data if data is not None else load_data(DATA_DIR, fold)
        config = dataclasses.replace(config, init_weights=str(base_dir(fold) / "best_model.pt"))
        m = train_resnet(config, SEED, data, device, run_dir(label, fold), log=log, log_every=5)
        line = (f"{{label}}, fold {{fold}}: validation {{m['best_validation_macro_auc']:.4f}}  test {{m['test_macro_auc']:.4f}}  "
                f"kept epoch {{m['best_epoch']}}  ({{m['runtime_seconds'] / 60:.1f}} min)")
        print(line, flush=True)
        log(line)
print("all runs present:", all((run_dir(label, f) / "metrics.json").exists() for label in VARIANTS for f in FOLDS))"""),
md("""## Check: every run starts from the tuned ResNet

Epoch 0 is scored before any extra training. Its validation AUC must equal the tuned ResNet's on the same fold.
mHC can differ by about 1e-5, from rounding in its matrix step."""),
code("""rows = []
for label in VARIANTS:
    for fold in FOLDS:
        tuned = json.loads((base_dir(fold) / "metrics.json").read_text())
        history = pd.read_csv(run_dir(label, fold) / "history.csv")
        saved = json.loads((run_dir(label, fold) / "metrics.json").read_text())["run_config"]
        assert saved["init_weights"].endswith(f"{TUNED.name}_fold{fold}_seed{SEED}/best_model.pt")
        assert saved["frozen_stages"] == 2 and saved["augmentation"] == "strong"
        epoch0 = history.loc[history["epoch"] == 0, "validation_macro_auc"].iloc[0]
        rows.append({"model": label, "fold": fold, "difference": epoch0 - tuned["best_validation_macro_auc"]})
starts = pd.DataFrame(rows)
print(f"largest start difference: {starts['difference'].abs().max():.1e}")
assert starts["difference"].abs().max() < 1e-3"""),
md("""## Results"""),
code("""def load(label, fold):
    m = json.loads((run_dir(label, fold) / "metrics.json").read_text())
    return {"config": label, "fold": fold, "validation_auc": m["best_validation_macro_auc"],
            "test_auc": m["test_macro_auc"], "train_auc": m["train_macro_auc_at_best_epoch"],
            "kept_epoch": m["best_epoch"], "minutes": m["runtime_seconds"] / 60, **m["test_auc_by_class"]}

runs = pd.DataFrame([load(label, f) for label in ORDER for f in FOLDS])
by_fold = {name: runs.pivot(index="fold", columns="config", values=name) for name in ["validation_auc", "test_auc"]}

def folds_better(name, reference):
    table = by_fold[name]
    return {label: "—" if label == reference else f"{int((table[label] > table[reference]).sum())} of 5" for label in ORDER}

summary = runs.groupby("config", sort=False).agg(
    validation_auc=("validation_auc", "mean"), test_auc=("test_auc", "mean"), test_sd=("test_auc", "std"),
    train_auc=("train_auc", "mean"), DN=("DN", "mean"), minutes=("minutes", "mean"),
    kept_epoch_0=("kept_epoch", lambda e: f"{int((e == 0).sum())} of 5")).reindex(ORDER).reset_index()
summary["validation: better than control"] = summary["config"].map(folds_better("validation_auc", CONTROL))
summary["test: better than tuned"] = summary["config"].map(folds_better("test_auc", BASE_LABEL))
summary["test: better than control"] = summary["config"].map(folds_better("test_auc", CONTROL))
summary.loc[0, ["kept_epoch_0", "validation: better than control", "test: better than control"]] = ["—", "—", "—"]
summary.loc[summary["config"] == CONTROL, "validation: better than control"] = "—"
display(summary[["config", "validation_auc", "validation: better than control", "test_auc", "test_sd",
                 "test: better than tuned", "test: better than control", "DN", "kept_epoch_0", "minutes"]]
        .rename(columns={"validation_auc": "validation AUC (mean)", "test_auc": "test AUC (mean)", "test_sd": "test SD",
                         "DN": "test DN", "kept_epoch_0": "folds kept at epoch 0", "minutes": "minutes per fold"})
        .style.format(precision=3).format(precision=1, subset=["minutes per fold"]).hide(axis="index"))"""),
md("""**Folds kept at epoch 0** counts the folds where no extra epoch beat the tuned ResNet on validation, so the tuned
ResNet was kept unchanged.

### Validation AUC: the measure we choose by

The dashed line marks the control. Validation cannot fall below the tuned ResNet, because epoch 0 is always an option."""),
code("""val = runs.groupby("config", sort=False)["validation_auc"].agg(validation_auc="mean", low="min", high="max").reset_index()
plot_metric_dots(val, "validation_auc", "config", "Validation macro AUC (mean of 5 folds)",
                 "Validation macro AUC  (dot = mean, line = lowest to highest fold)", highlight=CONTROL,
                 low="low", high="high", color=VALIDATION_COLOR, path=FIGURES / "validation_auc.png");"""),
md("""### Test AUC

Small dots are single folds; the large dot is the mean. The dashed line marks the tuned ResNet."""),
code("""plot_cv_folds(runs, "Test macro AUC", highlight=BASE_LABEL, path=FIGURES / "test_auc.png");"""),
md("""### Test AUC per fold, relative to the tuned ResNet and the control

Positive means better on that fold."""),
code("""def differences(reference, labels):
    table = (by_fold["test_auc"][labels].sub(by_fold["test_auc"][reference], axis=0)).T
    table.columns = [f"fold {f}" for f in table.columns]
    table["mean"] = table.mean(axis=1)
    return table

print("Minus the tuned ResNet:")
display(differences(BASE_LABEL, list(VARIANTS)).style.format("{:+.3f}"))
print("Minus the control:")
display(differences(CONTROL, ADDONS).style.format("{:+.3f}"))"""),
md("""### Per-label test AUC

The best add-on by validation (green) against the tuned ResNet (grey)."""),
code("""best_addon = summary[summary["config"].isin(ADDONS)].sort_values("validation_auc").iloc[-1]["config"]
by_class = runs.groupby("config")[TARGETS].mean().T
plot_class_comparison(by_class, model=best_addon, reference=BASE_LABEL,
                      title=f"Per-label test AUC: {best_addon} vs. tuned ResNet50", path=FIGURES / "per_label.png")
display(runs.groupby("config", sort=False)[TARGETS].mean().reindex(ORDER).style.format(precision=3))"""),
md("""### Memorization

Train vs. validation AUC at the kept epoch. A smaller gap means less memorization."""),
code("""plot_overfitting(summary, "config", "Train vs. validation AUC at the kept epoch (mean of 5 folds)",
                 highlight=BASE_LABEL, path=FIGURES / "memorization.png");"""),
md("""### Extra-training curves

Mean of the 5 folds at each epoch. Epoch 0 is the tuned ResNet before any extra training. Each curve ends at that
model's shortest run, so every point averages all 5 folds."""),
code("""apply_style()
figure, axes = plt.subplots(1, len(VARIANTS), figsize=(17, 3.6), sharey=True)
for axis, label in zip(axes, VARIANTS):
    histories = [pd.read_csv(run_dir(label, f) / "history.csv") for f in FOLDS]
    last = min(int(h["epoch"].max()) for h in histories)
    mean = pd.concat([h[h["epoch"] <= last] for h in histories]).groupby("epoch").mean(numeric_only=True)
    axis.plot(mean.index, mean["train_macro_auc"], color=TRAIN_COLOR, label="Train")
    axis.plot(mean.index, mean["validation_macro_auc"], color=VALIDATION_COLOR, label="Validation")
    axis.set_title(label, fontsize=11)
    axis.set_xlabel("Extra-training epoch")
axes[0].set_ylabel("Macro AUC")
axes[0].legend(loc="lower right")
figure.suptitle("Macro AUC per epoch during extra training (mean of 5 folds)", x=0.01, ha="left", fontweight="bold")
figure.tight_layout()
save(figure, FIGURES / "training_curves.png")"""),
md("""## ResNet50 vs. the CNN

Test macro AUC over the same 5 folds and test images. Each model is shown before and after fine-tuning DKA + mHC."""),
code("""CNN_RUNS = {"Tuned CNN": "finetune/base/tuned_cnn_fold{fold}_seed42",
            "Tuned CNN + DKA + mHC": "finetune/saved/ft_dka_mhc_fold{fold}_seed42"}
rows = []
for label, pattern in CNN_RUNS.items():
    for fold in FOLDS:
        m = json.loads((CNN_DIR / pattern.format(fold=fold) / "metrics.json").read_text())
        rows.append({"config": label, "fold": fold, "test_auc": m["test_macro_auc"], "DN": m["test_auc_by_class"]["DN"]})
both = pd.concat([pd.DataFrame(rows), runs[runs["config"].isin([BASE_LABEL, "+ DKA + mHC"])]
                  .replace({"config": {"+ DKA + mHC": "Tuned ResNet50 + DKA + mHC"}})[["config", "fold", "test_auc", "DN"]]])
plot_cv_folds(both, "Test macro AUC: CNN vs. ResNet50", highlight="Tuned CNN", path=FIGURES / "cnn_vs_resnet.png")
display(both.groupby("config")[["test_auc", "DN"]].mean().sort_values("test_auc", ascending=False)
        .rename(columns={"test_auc": "test AUC (mean)", "DN": "test DN"}).style.format(precision=3))"""),
md("""## Summary

*Filled in after the run.*"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
nbf.write(nb, out)
print("wrote", out, "RUN =", run)

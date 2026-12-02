"""Build resnet50/resnet50_dka_mhc_tuning_round1.ipynb. Usage: python build_addon_round1_nb.py OUT.ipynb [--run]"""
import sys

import nbformat as nbf

out, run = sys.argv[1], "--run" in sys.argv
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# ResNet50 + DKA + mHC tuning, round 1

**Starting point.** In `resnet50_dka_mhc.ipynb`, DKA + mHC were fine-tuned onto the tuned ResNet50 (frozen first two
stages, stronger augmentation). They reached 0.919 test macro AUC, below the tuned ResNet (0.924) and below a
no-add-on control (0.929). The likely problem is that **mHC memorizes**. It adds 9.2M new weights. It looked best on
validation (0.943) but was worst on test.

**What we test.** Four single changes to ResNet + DKA + mHC, each on all 5 folds:

| Change | What it does | Why it could help |
|---|---|---|
| Narrower mHC | mHC width 512 → 64 (9.2M → about 1.9M new weights), the CNN's width | less room to memorize |
| Lower add-on learning rate | add-ons learn at 0.0001 instead of 0.001; the ResNet stays at 0.00001 | slower to fit the training images |
| Frozen ResNet | only the add-ons learn; the trained ResNet, head included, stays fixed | add-ons must use the ResNet's features, as in the DKA paper |
| Add-ons from the ImageNet start | one stage: ImageNet ResNet with DKA + mHC built in, trained with the tuned recipe (lr 0.0001, ≤50 epochs, patience 10) | add-ons grow with the ResNet instead of being added afterward |

The first three start from each fold's saved tuned ResNet. Epoch 0 is the tuned ResNet itself, as before. The fourth
starts from ImageNet, so it has no epoch-0 option.

**How we choose.** By mean validation AUC over the 5 folds, compared fold by fold with ResNet + DKA + mHC as it is.
Last time, validation could not separate the models (0.941–0.943), so test is also shown fold by fold, against the
tuned ResNet and the control. Test is not used to choose."""),
code("""from pathlib import Path
import dataclasses
import json

import numpy as np
import pandas as pd
import torch
from IPython.display import display

from resnet_lib import ResNetConfig, TARGETS, load_data, train_resnet
from plots import VALIDATION_COLOR, plot_cv_folds, plot_metric_dots, plot_overfitting

HERE = Path.cwd()
DATA_DIR = next(p for p in [Path.home() / "capstone_baseline" / "data", Path.home() / "capstone_data" / "baseline_cnn_fold1"]
                if (p / "fold1_split.csv").exists())
OUTPUT_DIR = HERE / "outputs" / "addon_round1"
FIGURES = HERE / "figures" / "addon_round1"
FOLDS, SEED = [1, 2, 3, 4, 5], 42

TUNED = ResNetConfig(name="freeze_2_strong_aug", frozen_stages=2, augmentation="strong")
AS_IS = dataclasses.replace(TUNED, name="ft_dka_mhc", adapter="dka", neck="mhc", learning_rate=1e-3,
                            backbone_lr_scale=0.01, max_epochs=40, patience=15, save_weights=False)
VARIANTS = {
    "narrower mHC": dataclasses.replace(AS_IS, name="ft_dka_mhc_w64", neck_width=64),
    "lower add-on lr": dataclasses.replace(AS_IS, name="ft_dka_mhc_lr1e-4", learning_rate=1e-4, backbone_lr_scale=0.1),
    "frozen ResNet": dataclasses.replace(AS_IS, name="ft_dka_mhc_frozen", freeze_resnet=True),
    "from the ImageNet start": dataclasses.replace(TUNED, name="dka_mhc_imagenet", adapter="dka", neck="mhc"),
}
AS_IS_LABEL, BASE_LABEL, CONTROL = "DKA + mHC as it is", "Tuned ResNet50", "extra training (control)"
EARLIER = {  # loaded, not retrained
    BASE_LABEL: HERE / "outputs" / "round2" / "freeze_2_strong_aug_fold{fold}_seed42",
    CONTROL: HERE / "outputs" / "addons" / "ft_control_fold{fold}_seed42",
    AS_IS_LABEL: HERE / "outputs" / "addons" / "ft_dka_mhc_fold{fold}_seed42",
}
ORDER = [*EARLIER, *VARIANTS]


def base_weights(fold):
    return str(Path(str(EARLIER[BASE_LABEL]).format(fold=fold)) / "best_model.pt")


def run_dir(label, fold):
    if label in EARLIER:
        return Path(str(EARLIER[label]).format(fold=fold))
    return OUTPUT_DIR / f"{VARIANTS[label].name}_fold{fold}_seed{SEED}"


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pd.set_option("display.precision", 3)
print("device:", device, "| data:", DATA_DIR)
display(pd.DataFrame([{"change": label, "setting changed from DKA + mHC as it is": ", ".join(
    f"{k} = {v} (was {getattr(AS_IS, k)})" for k, v in dataclasses.asdict(c).items()
    if k != "name" and v != getattr(AS_IS, k))} for label, c in VARIANTS.items()]).style.hide(axis="index"))"""),
md("""## Training

20 runs: 4 changes × 5 folds. Finished runs are loaded, not retrained."""),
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
        if label != "from the ImageNet start":  # the other three start from the saved tuned ResNet
            config = dataclasses.replace(config, init_weights=base_weights(fold))
        m = train_resnet(config, SEED, data, device, run_dir(label, fold), log=log, log_every=5)
        line = (f"{{label}}, fold {{fold}}: validation {{m['best_validation_macro_auc']:.4f}}  test {{m['test_macro_auc']:.4f}}  "
                f"kept epoch {{m['best_epoch']}}  ({{m['runtime_seconds'] / 60:.1f}} min)")
        print(line, flush=True)
        log(line)
print("all runs present:", all((run_dir(label, f) / "metrics.json").exists() for label in VARIANTS for f in FOLDS))"""),
md("""## Check: the fine-tuned runs start from the tuned ResNet

Epoch 0 must match the tuned ResNet's validation AUC on the same fold (mHC rounding is about 1e-5).
The ImageNet-start runs have no epoch 0."""),
code("""diffs = []
for label, config in VARIANTS.items():
    for fold in FOLDS:
        saved = json.loads((run_dir(label, fold) / "metrics.json").read_text())["run_config"]
        assert saved["frozen_stages"] == 2 and saved["augmentation"] == "strong"
        if config.name == "dka_mhc_imagenet":
            assert saved["init_weights"] is None and saved["weights"] == "IMAGENET1K_V2"
            continue
        assert saved["init_weights"] == base_weights(fold) or saved["init_weights"].endswith(
            f"freeze_2_strong_aug_fold{fold}_seed42/best_model.pt")
        tuned = json.loads((run_dir(BASE_LABEL, fold) / "metrics.json").read_text())["best_validation_macro_auc"]
        history = pd.read_csv(run_dir(label, fold) / "history.csv")
        diffs.append(abs(history.loc[history["epoch"] == 0, "validation_macro_auc"].iloc[0] - tuned))
print(f"largest start difference: {max(diffs):.1e}")
assert max(diffs) < 1e-3"""),
md("""## Results"""),
code("""def load(label, fold):
    m = json.loads((run_dir(label, fold) / "metrics.json").read_text())
    return {"config": label, "fold": fold, "validation_auc": m["best_validation_macro_auc"],
            "test_auc": m["test_macro_auc"], "train_auc": m["train_macro_auc_at_best_epoch"],
            "kept_epoch": m["best_epoch"], "minutes": m["runtime_seconds"] / 60, **m["test_auc_by_class"]}

runs = pd.DataFrame([load(label, f) for label in ORDER for f in FOLDS])
val = runs.pivot(index="fold", columns="config", values="validation_auc")
test = runs.pivot(index="fold", columns="config", values="test_auc")

def count(table, label, reference):
    return "—" if label == reference else f"{int((table[label] > table[reference]).sum())} of 5"

summary = runs.groupby("config", sort=False).agg(
    validation_auc=("validation_auc", "mean"), val_min=("validation_auc", "min"), val_max=("validation_auc", "max"),
    test_auc=("test_auc", "mean"), test_sd=("test_auc", "std"), train_auc=("train_auc", "mean"), DN=("DN", "mean"),
    minutes=("minutes", "mean")).reindex(ORDER).reset_index()
summary["val: better than as-is"] = [count(val, c, AS_IS_LABEL) if c in VARIANTS else "—" for c in summary["config"]]
summary["test: better than tuned"] = [count(test, c, BASE_LABEL) for c in summary["config"]]
summary["test: better than control"] = [count(test, c, CONTROL) if c != BASE_LABEL else "—" for c in summary["config"]]
display(summary.sort_values("validation_auc", ascending=False)
        [["config", "validation_auc", "val: better than as-is", "test_auc", "test_sd", "test: better than tuned",
          "test: better than control", "DN", "minutes"]]
        .rename(columns={"validation_auc": "validation AUC (mean)", "test_auc": "test AUC (mean)", "test_sd": "test SD",
                         "DN": "test DN", "minutes": "minutes per fold"})
        .style.format(precision=3).format(precision=1, subset=["minutes per fold"]).hide(axis="index"))"""),
md("""### Validation AUC: the measure we choose by

The line shows the range over the 5 folds. The dashed line marks DKA + mHC as it is."""),
code("""plot_metric_dots(summary, "validation_auc", "config", "Validation macro AUC (mean of 5 folds)",
                 "Validation macro AUC  (dot = mean, line = lowest to highest fold)", highlight=AS_IS_LABEL,
                 low="val_min", high="val_max", color=VALIDATION_COLOR, path=FIGURES / "validation_auc.png");"""),
md("""### Test AUC

Shown for completeness; it is not used to choose. The dashed line marks the tuned ResNet."""),
code("""plot_cv_folds(runs, "Test macro AUC", highlight=BASE_LABEL, path=FIGURES / "test_auc.png");"""),
md("""Test AUC minus the tuned ResNet's on the same fold (positive means better):"""),
code("""diff = test[list(VARIANTS) + [AS_IS_LABEL, CONTROL]].sub(test[BASE_LABEL], axis=0).T
diff.columns = [f"fold {f}" for f in diff.columns]
diff["mean"] = diff.mean(axis=1)
display(diff.style.format("{:+.3f}"))"""),
md("""### Per-label test AUC (mean of 5 folds)"""),
code("""display(runs.groupby("config", sort=False)[TARGETS].mean().reindex(ORDER).style.format(precision=3))"""),
md("""### Memorization

Train vs. validation AUC at the kept epoch. A smaller gap means less memorization."""),
code("""plot_overfitting(summary, "config", "Train vs. validation AUC at the kept epoch (mean of 5 folds)",
                 highlight=AS_IS_LABEL, path=FIGURES / "memorization.png");"""),
md("""## Summary

*Filled in after the run.*"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
nbf.write(nb, out)
print("wrote", out, "RUN =", run)

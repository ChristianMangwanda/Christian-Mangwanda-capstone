"""Build resnet50/resnet50_tuning_round1.ipynb. Usage: python build_round1_nb.py OUT.ipynb [--run]"""
import sys

import nbformat as nbf

out, run = sys.argv[1], "--run" in sys.argv
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# ResNet50 tuning, round 1

**Starting point.** ResNet50 as it is: 0.919 ± 0.014 test macro AUC over 5 folds. Its weakness is
memorization. Training AUC reaches about 1.00 by epoch 10–15, while validation levels off near 0.91.

**What we tested.** Five single changes. Each one changes only one thing from the as-is model, and each runs
on all 5 folds.

| Change | What it does | Why it could help |
|---|---|---|
| Lower learning rate (3e-5) | smaller weight updates | keeps more of what ImageNet taught; slower to memorize |
| Stronger augmentation | rotation ±30°, crop 70–100%, stronger colour change | the training images look different every epoch, so they are harder to memorize |
| More regularization | dropout 0.3 before the output, weight decay 0.05 | penalizes over-confident, overly large weights |
| Freeze the first two stages | the stem and layer1 stay at their ImageNet weights | the general edge and texture filters cannot overfit |
| Class weighting | rare labels count more in the loss | could help DN and the other rare labels |

**How we choose.** We choose by **mean validation AUC over the 5 folds**. Test AUC is shown too, but it is
not used to pick the winner, so the test images stay a fair final exam. A change counts as helpful only if
it also beats the as-is model on most folds."""),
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
BASELINE_DIR = HERE / "outputs" / "baseline"
OUTPUT_DIR = HERE / "outputs" / "round1"
FIGURES = HERE / "figures" / "round1"
FOLDS, SEED = [1, 2, 3, 4, 5], 42
BASE = ResNetConfig()
VARIANTS = {
    "lower learning rate": dataclasses.replace(BASE, name="lr_3e-5", learning_rate=3e-5),
    "stronger augmentation": dataclasses.replace(BASE, name="strong_aug", augmentation="strong"),
    "more regularization": dataclasses.replace(BASE, name="regularized", dropout=0.3, weight_decay=0.05),
    "freeze first two stages": dataclasses.replace(BASE, name="freeze_2", frozen_stages=2),
    "class weighting": dataclasses.replace(BASE, name="class_weighted", class_weighting=True),
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pd.set_option("display.precision", 3)
print("device:", device, "| data:", DATA_DIR)
display(pd.DataFrame([{"change": label, "setting changed from as-is": ", ".join(
    f"{k} = {v} (was {getattr(BASE, k)})" for k, v in dataclasses.asdict(c).items() if k != "name" and v != getattr(BASE, k))}
    for label, c in VARIANTS.items()]).style.hide(axis="index"))"""),
md("""## Training

25 runs: 5 changes × 5 folds. Finished runs are loaded, not retrained. The as-is model is loaded from the
earlier notebook (`resnet50_baseline.ipynb`)."""),
code(f"""RUN = {run}  # True only on the GPU server
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = OUTPUT_DIR / "training.log"

def log(line):
    with LOG.open("a") as handle:
        handle.write(line + "\\n")

for fold in FOLDS:
    data = None
    for label, config in VARIANTS.items():
        run_dir = OUTPUT_DIR / f"{{config.name}}_fold{{fold}}_seed{{SEED}}"
        if (run_dir / "metrics.json").exists():
            continue
        if not RUN:
            print(f"{{label}}, fold {{fold}}: not trained yet (RUN is False)")
            continue
        data = data if data is not None else load_data(DATA_DIR, fold)
        m = train_resnet(config, SEED, data, device, run_dir, log=log, log_every=5)
        line = (f"{{label}}, fold {{fold}}: validation {{m['best_validation_macro_auc']:.4f}}  test {{m['test_macro_auc']:.4f}}  "
                f"kept epoch {{m['best_epoch']}}  ({{m['runtime_seconds'] / 60:.1f}} min)")
        print(line, flush=True)
        log(line)
print("all runs present:", all((OUTPUT_DIR / f"{{c.name}}_fold{{f}}_seed{{SEED}}" / "metrics.json").exists()
                               for c in VARIANTS.values() for f in FOLDS))"""),
md("""## Results"""),
code("""def load(run_dir, label, fold):
    m = json.loads((run_dir / "metrics.json").read_text())
    return {"config": label, "fold": fold, "validation_auc": m["best_validation_macro_auc"],
            "test_auc": m["test_macro_auc"], "train_auc": m["train_macro_auc_at_best_epoch"],
            "kept_epoch": m["best_epoch"], "DN": m["test_auc_by_class"]["DN"]}

rows = [load(BASELINE_DIR / f"resnet50_fold{f}_seed{SEED}", "as it is", f) for f in FOLDS]
rows += [load(OUTPUT_DIR / f"{c.name}_fold{f}_seed{SEED}", label, f) for label, c in VARIANTS.items() for f in FOLDS]
runs = pd.DataFrame(rows)
base = runs[runs["config"] == "as it is"].set_index("fold")
runs["beats as-is (validation)"] = [v > base.loc[f, "validation_auc"] for f, v in zip(runs["fold"], runs["validation_auc"])]

summary = runs.groupby("config", sort=False).agg(
    validation_auc=("validation_auc", "mean"), val_min=("validation_auc", "min"), val_max=("validation_auc", "max"),
    test_auc=("test_auc", "mean"), test_sd=("test_auc", "std"), train_auc=("train_auc", "mean"),
    kept_epoch=("kept_epoch", "mean"), DN=("DN", "mean"), folds_better=("beats as-is (validation)", "sum")).reset_index()
summary["gap"] = summary["train_auc"] - summary["validation_auc"]
summary.loc[summary["config"] == "as it is", "folds_better"] = np.nan
display(summary.sort_values("validation_auc", ascending=False)
        [["config", "validation_auc", "folds_better", "test_auc", "test_sd", "train_auc", "gap", "kept_epoch", "DN"]]
        .rename(columns={"validation_auc": "validation AUC (mean)", "folds_better": "folds better than as-is",
                         "test_auc": "test AUC (mean)", "test_sd": "test SD", "train_auc": "train AUC at kept epoch",
                         "gap": "train − validation", "kept_epoch": "kept epoch (mean)", "DN": "test DN"})
        .style.format(precision=3).format(precision=1, subset=["kept epoch (mean)"])
        .format(lambda v: "—" if pd.isna(v) else f"{int(v)} of 5", subset=["folds better than as-is"]).hide(axis="index"))"""),
md("""### Validation AUC: the measure we choose by

The line shows the range over the 5 folds. The dashed line marks the as-is model."""),
code("""plot_metric_dots(summary, "validation_auc", "config", "Validation macro AUC by change (mean of 5 folds)",
                 "Validation macro AUC  (dot = mean, line = lowest to highest fold)", highlight="as it is",
                 low="val_min", high="val_max", color=VALIDATION_COLOR, path=FIGURES / "validation_auc.png");"""),
md("""### Test AUC

Shown for completeness. It is not used to pick the winner."""),
code("""plot_cv_folds(runs, "Test macro AUC by change", highlight="as it is", path=FIGURES / "test_auc.png");"""),
md("""### Memorization

Train vs. validation AUC at the kept epoch. A smaller gap means less memorization."""),
code("""plot_overfitting(summary, "config", "Train vs. validation AUC at the kept epoch (mean of 5 folds)",
                 train="train_auc", validation="validation_auc", highlight="as it is", path=FIGURES / "memorization.png");"""),
md("""## Summary

*Filled in after the run.*"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
nbf.write(nb, out)
print("wrote", out, "RUN =", run)

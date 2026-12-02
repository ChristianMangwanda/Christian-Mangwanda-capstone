"""Build resnet50/resnet50_tuning_round2.ipynb. Usage: python build_round2_nb.py OUT.ipynb [--run]"""
import sys

import nbformat as nbf

out, run = sys.argv[1], "--run" in sys.argv
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# ResNet50 tuning, round 2

**Starting point.** Round 1 winner: ResNet50 with its **first two stages frozen** (the stem and layer1 keep
their ImageNet weights). Validation AUC 0.939, better than the as-is model on all 5 folds. Test AUC 0.919,
the same as the as-is model.

**What we tested.** Two changes on top of the frozen model, each on all 5 folds:

| Change | What it does | Why it could help |
|---|---|---|
| + Stronger augmentation | rotation ±30°, crop 70–100%, stronger colour change | second-best in round 1 and best on DN; it may add to freezing |
| + 384 × 384 images | larger crops from the raw images (same crop steps, only the final size changes) | small lesions keep more detail; the MuReD paper used 384 |

The 384 crops were made by `make_crops.py`. It first checked that the same steps at 224 reproduce all
1,489 existing crops pixel for pixel.

**How we choose.** As in round 1, we choose by mean validation AUC over the 5 folds, compared with the frozen
model fold by fold. Test AUC is shown but not used to choose."""),
code("""from pathlib import Path
import dataclasses
import json

import numpy as np
import pandas as pd
import torch
from IPython.display import display

from resnet_lib import ResNetConfig, load_data, train_resnet
from plots import VALIDATION_COLOR, plot_cv_folds, plot_metric_dots, plot_overfitting

HERE = Path.cwd()
HOME = Path.home()
DATA = {
    224: next(p for p in [HOME / "capstone_baseline" / "data", HOME / "capstone_data" / "baseline_cnn_fold1"]
              if (p / "fold1_split.csv").exists()),
    384: next(p for p in [HOME / "capstone_baseline" / "data384", HOME / "capstone_data" / "resnet384"]
              if (p / "fold1_split.csv").exists()),
}
OUTPUT_DIR = HERE / "outputs" / "round2"
FIGURES = HERE / "figures" / "round2"
FOLDS, SEED = [1, 2, 3, 4, 5], 42
FROZEN = ResNetConfig(name="freeze_2", frozen_stages=2)
VARIANTS = {
    "frozen + stronger augmentation": dataclasses.replace(FROZEN, name="freeze_2_strong_aug", augmentation="strong"),
    "frozen + 384 px": dataclasses.replace(FROZEN, name="freeze_2_384", image_size=384),
}
EARLIER = {  # loaded, not retrained
    "as it is": HERE / "outputs" / "baseline" / "resnet50_fold{fold}_seed42",
    "frozen (round 1 winner)": HERE / "outputs" / "round1" / "freeze_2_fold{fold}_seed42",
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pd.set_option("display.precision", 3)
print("device:", device)
for size, path in DATA.items():
    print(f"{size} px data: {path}")"""),
md("""## Training

10 runs: 2 changes × 5 folds. Finished runs are loaded, not retrained."""),
code(f"""RUN = {run}  # True only on the GPU server
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = OUTPUT_DIR / "training.log"

def log(line):
    with LOG.open("a") as handle:
        handle.write(line + "\\n")

for label, config in VARIANTS.items():
    for fold in FOLDS:
        run_dir = OUTPUT_DIR / f"{{config.name}}_fold{{fold}}_seed{{SEED}}"
        if (run_dir / "metrics.json").exists():
            continue
        if not RUN:
            print(f"{{label}}, fold {{fold}}: not trained yet (RUN is False)")
            continue
        data = load_data(DATA[config.image_size], fold)
        assert data["train"].images.shape[-1] == config.image_size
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
            "kept_epoch": m["best_epoch"], "minutes": m["runtime_seconds"] / 60, "DN": m["test_auc_by_class"]["DN"]}

rows = [load(Path(str(pattern).format(fold=f)), label, f) for label, pattern in EARLIER.items() for f in FOLDS]
rows += [load(OUTPUT_DIR / f"{c.name}_fold{f}_seed{SEED}", label, f) for label, c in VARIANTS.items() for f in FOLDS]
runs = pd.DataFrame(rows)
frozen = runs[runs["config"] == "frozen (round 1 winner)"].set_index("fold")
runs["beats frozen (validation)"] = [v > frozen.loc[f, "validation_auc"] for f, v in zip(runs["fold"], runs["validation_auc"])]

summary = runs.groupby("config", sort=False).agg(
    validation_auc=("validation_auc", "mean"), val_min=("validation_auc", "min"), val_max=("validation_auc", "max"),
    test_auc=("test_auc", "mean"), test_sd=("test_auc", "std"), train_auc=("train_auc", "mean"),
    kept_epoch=("kept_epoch", "mean"), minutes=("minutes", "mean"), DN=("DN", "mean"),
    folds_better=("beats frozen (validation)", "sum")).reset_index()
summary["gap"] = summary["train_auc"] - summary["validation_auc"]
summary.loc[~summary["config"].isin(VARIANTS), "folds_better"] = np.nan
display(summary.sort_values("validation_auc", ascending=False)
        [["config", "validation_auc", "folds_better", "test_auc", "test_sd", "gap", "kept_epoch", "minutes", "DN"]]
        .rename(columns={"validation_auc": "validation AUC (mean)", "folds_better": "folds better than frozen",
                         "test_auc": "test AUC (mean)", "test_sd": "test SD", "gap": "train − validation",
                         "kept_epoch": "kept epoch (mean)", "minutes": "minutes per fold", "DN": "test DN"})
        .style.format(precision=3).format(precision=1, subset=["kept epoch (mean)", "minutes per fold"])
        .format(lambda v: "—" if pd.isna(v) else f"{int(v)} of 5", subset=["folds better than frozen"]).hide(axis="index"))"""),
md("""### Validation AUC: the measure we choose by

The line shows the range over the 5 folds. The dashed line marks the frozen model from round 1."""),
code("""plot_metric_dots(summary, "validation_auc", "config", "Validation macro AUC (mean of 5 folds)",
                 "Validation macro AUC  (dot = mean, line = lowest to highest fold)", highlight="frozen (round 1 winner)",
                 low="val_min", high="val_max", color=VALIDATION_COLOR, path=FIGURES / "validation_auc.png");"""),
md("""### Test AUC

Shown for completeness. It is not used to choose."""),
code("""plot_cv_folds(runs, "Test macro AUC", highlight="frozen (round 1 winner)", path=FIGURES / "test_auc.png");"""),
md("""### Memorization

Train vs. validation AUC at the kept epoch. A smaller gap means less memorization."""),
code("""plot_overfitting(summary, "config", "Train vs. validation AUC at the kept epoch (mean of 5 folds)",
                 train="train_auc", validation="validation_auc", highlight="frozen (round 1 winner)",
                 path=FIGURES / "memorization.png");"""),
md("""## Summary

*Filled in after the run.*"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
nbf.write(nb, out)
print("wrote", out, "RUN =", run)

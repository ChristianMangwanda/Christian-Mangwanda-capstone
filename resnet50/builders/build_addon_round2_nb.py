"""Build resnet50/resnet50_dka_mhc_tuning_round2.ipynb. Usage: python build_addon_round2_nb.py OUT.ipynb [--run]"""
import sys

import nbformat as nbf

out, run = sys.argv[1], "--run" in sys.argv
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# ResNet50 + DKA + mHC tuning, round 2

**The question.** Can DKA + mHC make the tuned ResNet50 better on the final exam (test AUC)?

**How to read the scores.** AUC is the one score we use (0.5 = guessing, 1.0 = perfect). Each fold splits the images
three ways:

| Group | Images | Role |
|---|---|---|
| Training | 1,044 | the model learns from these |
| Validation | 147 | the **practice exam**: used to pick the epoch and the setting |
| Test | 298 | the **final exam**: never seen until the end. **This is the score we report.** |

**So far.** No version of ResNet + DKA + mHC has beaten the tuned ResNet on test (0.924). In round 1, two changes
limited memorization best: freezing the ResNet so only the add-ons learn, and a narrower mHC (width 64). Each scored
best on the practice exam, but neither beat 0.924 on the final exam.

**This round.** Both changes together: frozen ResNet + narrower mHC. Only about 2.2M add-on weights learn, the
fewest of any version so far. 5 runs, one per fold."""),
code("""from pathlib import Path
import dataclasses
import json

import pandas as pd
import torch
from IPython.display import display

from resnet_lib import ResNetConfig, TARGETS, load_data, train_resnet
from plots import VALIDATION_COLOR, plot_cv_folds, plot_metric_dots

HERE = Path.cwd()
DATA_DIR = next(p for p in [Path.home() / "capstone_baseline" / "data", Path.home() / "capstone_data" / "baseline_cnn_fold1"]
                if (p / "fold1_split.csv").exists())
OUTPUT_DIR = HERE / "outputs" / "addon_round2"
FIGURES = HERE / "figures" / "addon_round2"
FOLDS, SEED = [1, 2, 3, 4, 5], 42

TUNED = ResNetConfig(name="freeze_2_strong_aug", frozen_stages=2, augmentation="strong")
NEW_LABEL = "+ DKA + mHC, frozen ResNet + narrower mHC"
NEW = dataclasses.replace(TUNED, name="ft_dka_mhc_frozen_w64", adapter="dka", neck="mhc", neck_width=64,
                          freeze_resnet=True, learning_rate=1e-3, backbone_lr_scale=0.01, max_epochs=40, patience=15,
                          save_weights=False)
BASE_LABEL = "Tuned ResNet50 (no add-ons)"
EARLIER = {  # loaded, not retrained
    BASE_LABEL: "round2/freeze_2_strong_aug",
    "Tuned ResNet50 + extra training (control)": "addons/ft_control",
    "+ DKA + mHC, as it was": "addons/ft_dka_mhc",
    "+ DKA + mHC, frozen ResNet (round 1)": "addon_round1/ft_dka_mhc_frozen",
    "+ DKA + mHC, narrower mHC (round 1)": "addon_round1/ft_dka_mhc_w64",
}


def run_dir(label, fold):
    stem = EARLIER.get(label, f"addon_round2/{NEW.name}")
    return HERE / "outputs" / f"{stem}_fold{fold}_seed{SEED}"


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "| data:", DATA_DIR)"""),
md("""## Training

Each fold starts from that fold's saved tuned ResNet. Finished runs are loaded, not retrained."""),
code(f"""RUN = {run}  # True only on the GPU server
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = OUTPUT_DIR / "training.log"

def log(line):
    with LOG.open("a") as handle:
        handle.write(line + "\\n")

for fold in FOLDS:
    if (run_dir(NEW_LABEL, fold) / "metrics.json").exists():
        continue
    if not RUN:
        print(f"fold {{fold}}: not trained yet (RUN is False)")
        continue
    config = dataclasses.replace(NEW, init_weights=str(run_dir(BASE_LABEL, fold) / "best_model.pt"))
    m = train_resnet(config, SEED, load_data(DATA_DIR, fold), device, run_dir(NEW_LABEL, fold), log=log, log_every=5)
    line = (f"fold {{fold}}: validation {{m['best_validation_macro_auc']:.4f}}  test {{m['test_macro_auc']:.4f}}  "
            f"kept epoch {{m['best_epoch']}}  ({{m['runtime_seconds'] / 60:.1f}} min)")
    print(line, flush=True)
    log(line)

# Check: before any extra training (epoch 0), each run must score exactly like the tuned ResNet on the practice exam.
for fold in FOLDS:
    history = pd.read_csv(run_dir(NEW_LABEL, fold) / "history.csv")
    tuned = json.loads((run_dir(BASE_LABEL, fold) / "metrics.json").read_text())["best_validation_macro_auc"]
    assert abs(history.loc[history["epoch"] == 0, "validation_macro_auc"].iloc[0] - tuned) < 1e-3
print("all 5 runs present and all start from the tuned ResNet")"""),
md("""## Results: the final exam (test AUC)

Mean over the 5 folds. "Folds better than the tuned ResNet" counts how many of the 5 folds beat the tuned ResNet
on the final exam."""),
code("""def load(label, fold):
    m = json.loads((run_dir(label, fold) / "metrics.json").read_text())
    return {"config": label, "fold": fold, "validation_auc": m["best_validation_macro_auc"],
            "test_auc": m["test_macro_auc"], **m["test_auc_by_class"]}

runs = pd.DataFrame([load(label, f) for label in [*EARLIER, NEW_LABEL] for f in FOLDS])
test = runs.pivot(index="fold", columns="config", values="test_auc")
table = runs.groupby("config").agg(test_auc=("test_auc", "mean"), DN=("DN", "mean"),
                                   validation_auc=("validation_auc", "mean"))
table["folds better than the tuned ResNet (test)"] = [
    "—" if c == BASE_LABEL else f"{int((test[c] > test[BASE_LABEL]).sum())} of 5" for c in table.index]
display(table.sort_values("test_auc", ascending=False)
        [["test_auc", "folds better than the tuned ResNet (test)", "DN", "validation_auc"]]
        .rename(columns={"test_auc": "final exam: test AUC", "DN": "test AUC on DN (hardest label)",
                         "validation_auc": "practice exam: validation AUC"})
        .style.format(precision=3))"""),
code("""plot_cv_folds(runs, "Final exam: test macro AUC", highlight=BASE_LABEL, path=FIGURES / "test_auc.png");"""),
md("""## The practice exam (validation AUC)

Shown to check whether the practice exam agreed with the final exam."""),
code("""val = runs.groupby("config")["validation_auc"].agg(validation_auc="mean", low="min", high="max").reset_index()
plot_metric_dots(val, "validation_auc", "config", "Practice exam: validation macro AUC (mean of 5 folds)",
                 "Validation macro AUC  (dot = mean, line = lowest to highest fold)", highlight=BASE_LABEL,
                 low="low", high="high", color=VALIDATION_COLOR, path=FIGURES / "validation_auc.png");"""),
md("""## Per-label test AUC (mean of 5 folds)"""),
code("""display(runs.groupby("config")[TARGETS].mean().loc[[*EARLIER, NEW_LABEL]].style.format(precision=3))"""),
md("""## Summary

*Filled in after the run.*"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
nbf.write(nb, out)
print("wrote", out, "RUN =", run)

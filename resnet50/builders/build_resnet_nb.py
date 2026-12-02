"""Build resnet50/resnet50_baseline.ipynb. Usage: python build_resnet_nb.py OUT.ipynb [--run]"""
import sys

import nbformat as nbf

out, run = sys.argv[1], "--run" in sys.argv
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [
md("""# ResNet50 on the retinal data

**What we ran.** We used a standard ResNet50 that was pretrained on ImageNet (1.28 million everyday photos),
replaced its last layer with a 5-label output, and trained every layer on our fundus images.
It uses its own standard transfer-learning recipe, not the CNN's settings. The CNN and the ResNet are separate
models. They share only the data: the same 5 folds and the same held-out test images, so both are scored on
the same exam.

This is the starting point for the ResNet. We tune it from here, then add DKA and mHC.

| Setting | Value |
|---|---|
| Model | torchvision ResNet50, ImageNet weights (`IMAGENET1K_V2`), all layers trained |
| Size | 23.5M parameters (the tuned CNN has 2.4M) |
| Input | 224 × 224 crops (ResNet50's native size) |
| Augmentation | horizontal + vertical flips, rotation ±15°, small random crop (80–100%), mild colour change |
| Loss | binary cross-entropy, no class weighting |
| Optimizer | AdamW, learning rate 1e-4, weight decay 1e-4, cosine schedule, batch 32 |
| Length | up to 50 epochs, stop after 10 epochs without a validation gain |
| Kept model | the epoch with the best validation macro AUC; test scored once |
| Folds / seed | 5 folds, seed 42 |"""),
code("""from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from IPython.display import display

from resnet_lib import ResNetConfig, TARGETS, build_resnet, load_data, per_class_auc, train_resnet
from resnet_plots import plot_class_comparison, plot_mean_curves
from plots import plot_cv_folds

HERE = Path.cwd()
DATA_DIR = next(p for p in [Path.home() / "capstone_baseline" / "data", Path.home() / "capstone_data" / "baseline_cnn_fold1"]
                if (p / "fold1_split.csv").exists())
OUTPUT_DIR = HERE / "outputs" / "baseline"
FIGURES = HERE / "figures" / "baseline"
CNN_DIR = next(p for p in [HERE.parent / "baseline_cnn" / "outputs", HERE / "cnn_reference"] if p.exists())
FOLDS, SEED = [1, 2, 3, 4, 5], 42
CONFIG = ResNetConfig()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
pd.set_option("display.precision", 3)
print("device:", device, "| data:", DATA_DIR)"""),
md("""## Setup and model size check

One forward pass on a blank image batch confirms the output has one score per label."""),
code("""model = build_resnet(CONFIG)
with torch.no_grad():
    output = model(torch.zeros(2, 3, CONFIG.image_size, CONFIG.image_size))
print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
print("output shape for 2 images:", tuple(output.shape), "->", TARGETS)
del model"""),
md("""## Training

Each fold trains one ResNet50 and saves the kept weights (`best_model.pt`), so later tuning and the DKA/mHC
runs can start from them. Finished folds are loaded, not retrained."""),
code(f"""RUN = {run}  # True only on the GPU server
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
LOG = OUTPUT_DIR / "training.log"

def log(line):
    print(line, flush=True)
    with LOG.open("a") as handle:
        handle.write(line + "\\n")

for fold in FOLDS:
    run_dir = OUTPUT_DIR / f"{{CONFIG.name}}_fold{{fold}}_seed{{SEED}}"
    if (run_dir / "metrics.json").exists():
        print(f"fold {{fold}}: finished, loading saved results")
        continue
    if not RUN:
        print(f"fold {{fold}}: not trained yet (RUN is False)")
        continue
    metrics = train_resnet(CONFIG, SEED, load_data(DATA_DIR, fold), device, run_dir, log=log, log_every=5)
    log(f"fold {{fold}} done: validation {{metrics['best_validation_macro_auc']:.4f}}  "
        f"test {{metrics['test_macro_auc']:.4f}}  ({{metrics['runtime_seconds'] / 60:.1f}} min)")"""),
md("""## Results

### Each fold"""),
code("""rows, histories = [], []
for fold in FOLDS:
    run_dir = OUTPUT_DIR / f"{CONFIG.name}_fold{fold}_seed{SEED}"
    m = json.loads((run_dir / "metrics.json").read_text())
    predictions = pd.read_csv(run_dir / "test_predictions.csv", dtype={"image_id": str})
    recomputed = np.mean(list(per_class_auc(predictions[[f"{t}_true" for t in TARGETS]].to_numpy(),
                                            predictions[[f"{t}_prob" for t in TARGETS]].to_numpy()).values()))
    assert abs(recomputed - m["test_macro_auc"]) < 1e-9, "test AUC does not match the saved predictions"
    rows.append({"fold": fold, "kept epoch": m["best_epoch"], "epochs run": m["epochs_trained"],
                 "train AUC": m["train_macro_auc_at_best_epoch"], "validation AUC": m["best_validation_macro_auc"],
                 "test AUC": m["test_macro_auc"], "minutes": m["runtime_seconds"] / 60,
                 "test images": len(predictions), "_ids": set(predictions["image_id"]),
                 **{f"test {t}": v for t, v in m["test_auc_by_class"].items()}})
    histories.append(pd.read_csv(run_dir / "history.csv"))
resnet = pd.DataFrame(rows)
assert len(set().union(*resnet["_ids"])) == 1489, "the 5 test sets should cover all 1,489 images once"
display(resnet[["fold", "kept epoch", "epochs run", "train AUC", "validation AUC", "test AUC", "minutes", "test images"]]
        .style.format(precision=3, subset=["train AUC", "validation AUC", "test AUC"]).format(precision=1, subset=["minutes"])
        .hide(axis="index"))
print(f"test macro AUC: {resnet['test AUC'].mean():.3f} ± {resnet['test AUC'].std():.3f}  "
      f"(the 5 test sets cover all 1,489 images once)")"""),
md("""### ResNet50 vs. our CNNs

The CNN numbers are earlier runs, not retrained here:
- **CNN (standard augmentation):** the 5-fold cross-validation from October.
- **Tuned CNN:** 3×3 kernels, increasing filters, strong augmentation.
- **Tuned CNN + DKA + mHC:** the tuned CNN with both add-ons fine-tuned on (best CNN result so far)."""),
code("""CNN_RUNS = {
    "CNN (standard augmentation)": "cross_validation/uniform__increasing_fold{fold}_seed42",
    "Tuned CNN": "finetune/base/tuned_cnn_fold{fold}_seed42",
    "Tuned CNN + DKA + mHC": "finetune/saved/ft_dka_mhc_fold{fold}_seed42",
}
cnn_rows = []
for name, pattern in CNN_RUNS.items():
    for fold in FOLDS:
        m = json.loads((CNN_DIR / pattern.format(fold=fold) / "metrics.json").read_text())
        cnn_rows.append({"config": name, "fold": fold, "test_auc": m["test_macro_auc"], **m["test_auc_by_class"]})
cnn = pd.DataFrame(cnn_rows)
resnet_rows = resnet.assign(config="ResNet50", test_auc=resnet["test AUC"])
for t in TARGETS:
    resnet_rows[t] = resnet_rows[f"test {t}"]
folds = pd.concat([cnn, resnet_rows[["config", "fold", "test_auc", *TARGETS]]], ignore_index=True)
plot_cv_folds(folds, "Test macro AUC: ResNet50 vs. our CNNs", highlight="ResNet50",
              path=FIGURES / "resnet_vs_cnn.png");"""),
md("""### Each label

DN is the hardest label for every model so far."""),
code("""by_class = folds.groupby("config")[TARGETS].mean().T
plot_class_comparison(by_class, model="ResNet50", reference="Tuned CNN",
                      title="Test AUC per label: ResNet50 vs. tuned CNN", path=FIGURES / "per_label.png");"""),
md("""### Training curves

Mean of the 5 folds. If train keeps rising while validation flattens, the model is starting to memorize the
training images."""),
code("""plot_mean_curves(histories, "auc", "Macro AUC per epoch", path=FIGURES / "auc_curves.png")
plot_mean_curves(histories, "loss", "Loss per epoch", path=FIGURES / "loss_curves.png");"""),
md("""## Summary

*Filled in after the run.*"""),
]

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                               "language": "python"}})
nbf.write(nb, out)
print("wrote", out, "RUN =", run)

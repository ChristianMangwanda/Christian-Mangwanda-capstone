"""Fine-tune DKA after conv block 3 (28x28 map, so the whole 51x51 kernel can touch real pixels) plus the mHC neck.

Same recipe as run_saved_finetunes.py (ft_dka_mhc), except for the adapter position: start from each fold's saved
tuned CNN, insert zero-initialized add-ons (epoch 0 = tuned CNN), add-on lr 1e-3, CNN lr 1e-4, <=40 epochs,
patience 15, epoch chosen on validation, test scored once. Weights kept.
Usage: python run_dka_block3.py --data DIR --base DIR --out DIR
"""
import argparse
from dataclasses import replace
from pathlib import Path

import torch

from cnn_lib import RunConfig, build_model, load_data, train_run

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True)
parser.add_argument("--base", required=True, help="folder holding tuned_cnn_fold{k}_seed42/best_model.pt")
parser.add_argument("--out", required=True)
args = parser.parse_args()

SEED = 42
BASE = RunConfig(name="tuned_cnn", augmentation="strong", max_epochs=150, patience=30, track_train_auc=True)
STAGE_B = {"max_epochs": 40, "patience": 15, "learning_rate": 1e-3, "backbone_lr_scale": 0.1, "save_weights": True}
CONFIG = replace(BASE, name="ft_dka3_mhc", adapter="dka", adapter_block=2, neck="mhc", **STAGE_B)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    print(message, flush=True)
    with (OUT / "training.log").open("a") as handle:
        handle.write(message + "\n")


device = torch.device("cuda")
model = build_model(CONFIG).to(device)
seen = {}
model.adapter.register_forward_hook(lambda m, i, o: seen.update(shape=tuple(i[0].shape)))
model(torch.zeros(1, 3, 224, 224, device=device))
log(f"torch {torch.__version__}, {torch.cuda.get_device_name(device)}; DKA input {seen['shape']}, "
    f"DKA weights {sum(p.numel() for p in model.adapter.parameters())}")
del model

for fold in range(1, 6):
    directory = OUT / f"{CONFIG.name}_fold{fold}_seed{SEED}"
    if (directory / "metrics.json").exists():
        continue
    data = load_data(Path(args.data), fold=fold)
    weights = Path(args.base) / f"tuned_cnn_fold{fold}_seed{SEED}" / "best_model.pt"
    metrics = train_run(replace(CONFIG, init_weights=str(weights)), SEED, data, device, directory,
                        log=log, log_every=5)
    log(f"{CONFIG.name} fold {fold} done: kept epoch {metrics['best_epoch']}, "
        f"validation {metrics['best_validation_macro_auc']:.4f}, test {metrics['test_macro_auc']:.4f}")
    del data
log("all runs complete")

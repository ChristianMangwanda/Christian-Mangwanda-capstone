"""Rerun the control and DKA + mHC fine-tunes from the saved tuned CNNs, keeping their weights."""
from dataclasses import replace
from pathlib import Path

import torch

from cnn_lib import RunConfig, load_data, train_run

ROOT = Path(__file__).resolve().parent
BASE_DIR = ROOT / "outputs" / "finetune" / "base"
OUT_DIR = ROOT / "outputs" / "finetune" / "saved"
SEED = 42
BASE = RunConfig(name="tuned_cnn", augmentation="strong", max_epochs=150, patience=30, track_train_auc=True)
STAGE_B = {"max_epochs": 40, "patience": 15, "learning_rate": 1e-3, "backbone_lr_scale": 0.1, "save_weights": True}
MODELS = {
    "ft_control": replace(BASE, name="ft_control", **STAGE_B),
    "ft_dka_mhc": replace(BASE, name="ft_dka_mhc", adapter="dka", neck="mhc", **STAGE_B),
}


def log(message: str) -> None:
    print(message, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "training.log").open("a") as handle:
        handle.write(message + "\n")


device = torch.device("cuda")
log(f"torch {torch.__version__}, {torch.cuda.get_device_name(device)}")
for fold in range(1, 6):
    data = load_data(ROOT / "data", fold=fold)
    weights = BASE_DIR / f"tuned_cnn_fold{fold}_seed{SEED}" / "best_model.pt"
    for name, config in MODELS.items():
        directory = OUT_DIR / f"{name}_fold{fold}_seed{SEED}"
        if (directory / "best_model.pt").exists():
            continue
        metrics = train_run(replace(config, init_weights=str(weights)), SEED, data, device, directory,
                            log=log, log_every=5)
        log(f"{name} fold {fold} done: kept epoch {metrics['best_epoch']}, "
            f"validation {metrics['best_validation_macro_auc']:.4f}, test {metrics['test_macro_auc']:.4f}")
    del data
log("all runs complete")

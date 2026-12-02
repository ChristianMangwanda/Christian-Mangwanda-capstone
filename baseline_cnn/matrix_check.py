"""Look inside the trained DKA + mHC models and score them with hand-set mHC matrices. No training.

For every fold: load the saved ft_dka_mhc weights, record the learned mHC matrices (H_pre, H_post, H_res),
then replace the matrices by hand and re-score validation and test.
"""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from cnn_lib import TARGETS, MHCBlock, RetinaDataset, RunConfig, build_model, load_data, make_transform, predict

ROOT = Path(__file__).resolve().parent
SAVED = ROOT / "outputs" / "finetune" / "saved"
OUT = ROOT / "outputs" / "matrix_check"
SEED = 42
CONFIG = RunConfig(name="ft_dka_mhc", augmentation="strong", adapter="dka", neck="mhc")
SMOKE = "--smoke" in sys.argv
FOLDS = [1] if SMOKE else [1, 2, 3, 4, 5]
EYE = torch.eye(4)

# Hand-set versions. Each entry maps a block's learned (pre, post, res) to the matrices that are used instead.
# "mean" means the block's average over the training images, the same for every image.
VERSIONS = {
    "learned": {},
    "same_for_every_image": {"pre": "mean", "post": "mean", "res": "mean"},
    "no_sharing": {"res": "identity"},
    "equal_sharing": {"res": "uniform"},
    "equal_in": {"pre": "quarter"},
    "equal_out": {"post": "one"},
    "equal_in_out": {"pre": "quarter", "post": "one"},
    "all_hand_set": {"pre": "quarter", "post": "one", "res": "identity"},
    "mhc_removed": "remove_neck",
    "dka_removed": "remove_adapter",
}


class Recorder:
    """Wraps MHCBlock.maps: records the learned matrices, or swaps in hand-set ones."""

    def __init__(self):
        self.record = False
        self.rule = {}
        self.means = {}
        self.sums = {}
        self.squares = {}
        self.count = {}

    def install(self, model: nn.Module) -> None:
        for index, block in enumerate(model.neck.blocks):
            learned = block.maps

            def maps(streams, learned=learned, index=index):
                pre, post, res = learned(streams)
                if self.record:
                    for key, value in (("pre", pre), ("post", post), ("res", res)):
                        value = value.detach().double().cpu()
                        self.sums[index, key] = self.sums.get((index, key), 0) + value.sum(0)
                        self.squares[index, key] = self.squares.get((index, key), 0) + value.square().sum(0)
                    self.count[index] = self.count.get(index, 0) + len(streams)
                batch = len(streams)
                device = streams.device

                def pick(key, value):
                    choice = self.rule.get(key)
                    if choice is None:
                        return value
                    if choice == "mean":
                        fixed = self.means[index, key]
                    elif choice == "identity":
                        fixed = EYE
                    elif choice == "uniform":
                        fixed = torch.full((4, 4), 0.25)
                    elif choice == "quarter":
                        fixed = torch.full((1, 4), 0.25)
                    elif choice == "one":
                        fixed = torch.ones(1, 4)
                    return fixed.float().to(device).expand(batch, *fixed.shape)

                return pick("pre", pre), pick("post", post), pick("res", res)

            block.maps = maps

    def finish_recording(self) -> None:
        for (index, key), total in self.sums.items():
            self.means[index, key] = total / self.count[index]


def loader(split, name):
    return DataLoader(RetinaDataset(split[name].images, split[name].labels, make_transform("none")),
                      batch_size=CONFIG.batch_size, shuffle=False, num_workers=0)


def macro_auc(model, data_loader, device):
    labels, logits = predict(model, data_loader, device, amp=device.type == "cuda")
    per_class = [roc_auc_score(labels[:, i], logits[:, i]) for i in range(len(TARGETS))]
    return float(np.mean(per_class)), dict(zip(TARGETS, map(float, per_class)))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    rows, matrices = [], []
    for fold in FOLDS:
        data = load_data(ROOT / "data", fold=fold)
        weights = SAVED / f"ft_dka_mhc_fold{fold}_seed{SEED}" / "best_model.pt"
        if SMOKE and not weights.exists():
            weights = ROOT / "outputs" / "finetune" / "base" / f"tuned_cnn_fold{fold}_seed{SEED}" / "best_model.pt"
        state = torch.load(weights, map_location="cpu", weights_only=True)
        model = build_model(CONFIG)
        missing, unexpected = model.load_state_dict(state, strict=not SMOKE)
        model = model.to(device).eval()
        recorder = Recorder()
        recorder.install(model)

        # 1. Learned matrices, averaged over the training images, and how much they vary between images.
        recorder.record = True
        predict(model, loader(data, "train"), device, amp=device.type == "cuda")
        recorder.record = False
        recorder.finish_recording()
        for (index, key), mean in recorder.means.items():
            n = recorder.count[index]
            spread = (recorder.squares[index, key] / n - mean.square()).clamp_min(0).sqrt()
            matrices.append({"fold": fold, "block": index + 1, "matrix": key,
                             "mean": mean.squeeze().tolist(), "spread_between_images": spread.squeeze().tolist()})
        for index, block in enumerate(model.neck.blocks):
            matrices.append({"fold": fold, "block": index + 1, "matrix": "alpha",
                             "mean": [block.alpha_pre.item(), block.alpha_post.item(), block.alpha_residual.item()]})

        # 2. Score each hand-set version on validation and test.
        for version, rule in VERSIONS.items():
            saved_neck, saved_adapter = model.neck, model.adapter
            if rule == "remove_neck":
                model.neck, recorder.rule = nn.Identity(), {}
            elif rule == "remove_adapter":
                model.adapter, recorder.rule = nn.Identity(), {}
            else:
                recorder.rule = rule
            validation, _ = macro_auc(model, loader(data, "validation"), device)
            test, per_class = macro_auc(model, loader(data, "test"), device)
            model.neck, model.adapter = saved_neck, saved_adapter
            rows.append({"fold": fold, "version": version, "validation_auc": validation, "test_auc": test,
                         **{f"test_{k}": v for k, v in per_class.items()}})
            print(f"fold {fold} {version:22s} validation {validation:.4f} test {test:.4f}", flush=True)
        recorder.rule = {}
        del data, model

    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / ("smoke.csv" if SMOKE else "versions.csv"), index=False)
    (OUT / ("smoke_matrices.json" if SMOKE else "matrices.json")).write_text(json.dumps(matrices, indent=1))
    print(frame.groupby("version", sort=False)[["validation_auc", "test_auc"]].mean().round(4), flush=True)


if __name__ == "__main__":
    main()

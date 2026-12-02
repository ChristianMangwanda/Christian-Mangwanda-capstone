"""ResNet50 on the retinal data: its own model, recipe and training loop.

Only the data loading and the scoring come from baseline_cnn/cnn_lib.py, so ResNet50 and the CNN
are graded on the same folds and the same test images.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models
from torchvision.transforms import InterpolationMode, v2

_HERE = Path(__file__).resolve().parent
for _candidate in (_HERE, _HERE.parent / "baseline_cnn"):
    if (_candidate / "cnn_lib.py").exists() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from cnn_lib import (  # noqa: E402  (shared data loading and scoring; the same DKA and mHC parts as the CNN)
    MEAN, STD, TARGETS, DualKernelAdapter, MHCNeck, RetinaDataset, SplitData, load_data, per_class_auc, predict,
    set_all_seeds, sigmoid,
)

__all__ = ["ResNetConfig", "build_resnet", "build_model", "make_resnet_transform", "train_resnet", "load_data",
           "TARGETS"]

ADDON_PREFIXES = ("adapter.", "neck.")

# conv1/bn1 is the stem; layer1-layer4 are the four residual stages.
STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")


@dataclass(frozen=True)
class ResNetConfig:
    name: str = "resnet50"
    weights: str | None = "IMAGENET1K_V2"  # None trains from random weights
    image_size: int = 224
    augmentation: str = "default"  # "none", "default" or "strong"
    class_weighting: bool = False
    dropout: float = 0.0  # before the final linear layer
    learning_rate: float = 1e-4  # the new 5-class head
    backbone_lr_scale: float = 1.0  # pretrained layers run at learning_rate * this
    frozen_stages: int = 0  # 0 trains everything; k freezes the first k of STAGES
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 50
    patience: int | None = 10
    grad_clip: float = 1.0
    track_train_auc: bool = True
    save_weights: bool = True
    # Fine-tuning add-ons onto a trained ResNet (init_weights = its saved best_model.pt).
    init_weights: str | None = None
    adapter: str | None = None  # "dka": between layer3 and layer4 (1024 channels)
    neck: str | None = None  # "mhc": after pooling (2048 features), before the head
    adapter_width: int = 64  # 1024 / 16, the same ratio as the CNN's DKA (256 / 16)
    neck_width: int = 512  # 2048 / 4, the same ratio as the CNN's mHC (256 / 4)
    freeze_resnet: bool = False  # True: only the add-ons learn; the whole ResNet (head included) stays fixed


# ---------------------------------------------------------------- model

def _stage_modules(model: models.ResNet) -> dict[str, list[nn.Module]]:
    return {"stem": [model.conv1, model.bn1], "layer1": [model.layer1], "layer2": [model.layer2],
            "layer3": [model.layer3], "layer4": [model.layer4]}


def build_resnet(config: ResNetConfig) -> models.ResNet:
    weights = models.ResNet50_Weights[config.weights] if config.weights else None
    model = models.resnet50(weights=weights)
    head = nn.Linear(model.fc.in_features, len(TARGETS))
    model.fc = nn.Sequential(nn.Dropout(config.dropout), head) if config.dropout > 0 else head
    for stage in STAGES[:config.frozen_stages]:
        for module in _stage_modules(model)[stage]:
            for parameter in module.parameters():
                parameter.requires_grad_(False)
    return model


class AddonResNet(nn.Module):
    """A ResNet50 with optional DKA (after layer3) and mHC neck (after pooling).

    It keeps the ResNet's own submodule names, so a saved ResNet state loads unchanged. Both add-ons start
    as "no change" (zero-initialized last layer), so before fine-tuning it predicts exactly like the ResNet.
    """

    def __init__(self, base: models.ResNet, config: ResNetConfig):
        super().__init__()
        if config.adapter not in (None, "dka") or config.neck not in (None, "mhc"):
            raise ValueError("Unknown adapter or neck")
        for name in ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc"):
            setattr(self, name, getattr(base, name))
        self.adapter = DualKernelAdapter(1024, config.adapter_width) if config.adapter == "dka" else nn.Identity()
        self.neck = MHCNeck(2048, config.neck_width) if config.neck == "mhc" else nn.Identity()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        value = self.maxpool(self.relu(self.bn1(self.conv1(image))))
        value = self.adapter(self.layer3(self.layer2(self.layer1(value))))
        value = torch.flatten(self.avgpool(self.layer4(value)), 1)
        return self.fc(self.neck(value))


def build_model(config: ResNetConfig) -> nn.Module:
    """The plain ResNet, or the ResNet with its add-ons.

    With init_weights, the add-ons are inserted into a saved, trained ResNet. Without it, they start inside the
    ImageNet ResNet and train together with it from the beginning.
    """
    if config.init_weights is None:
        if not (config.adapter or config.neck):
            return build_resnet(config)
        if config.freeze_resnet:
            raise ValueError("freeze_resnet needs a trained ResNet (init_weights)")
        return AddonResNet(build_resnet(config), config)
    model = AddonResNet(build_resnet(replace(config, weights=None)), config)
    state = torch.load(config.init_weights, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not key.startswith(ADDON_PREFIXES) for key in missing):
        raise ValueError(f"{config.init_weights} does not match: missing {missing}, unexpected {unexpected}")
    if config.freeze_resnet:
        if not (config.adapter or config.neck):
            raise ValueError("freeze_resnet with no add-on leaves nothing to train")
        for name, parameter in model.named_parameters():
            if not name.startswith(ADDON_PREFIXES):
                parameter.requires_grad_(False)
    return model


def set_train_mode(model: models.ResNet, config: ResNetConfig) -> None:
    """Train mode, except frozen stages keep their BatchNorm statistics fixed."""
    if config.freeze_resnet:  # the whole ResNet is fixed: only the add-ons are in train mode
        model.eval()
        model.adapter.train()
        model.neck.train()
        return
    model.train()
    for stage in STAGES[:config.frozen_stages]:
        for module in _stage_modules(model)[stage]:
            module.eval()


def parameter_groups(model: nn.Module, config: ResNetConfig) -> list[dict]:
    """Weight decay on matrices only. New layers run at learning_rate, already-trained layers at the scaled rate.

    From ImageNet, the new layers are the 5-class head (and any add-ons). From a saved ResNet, the new layers are
    the add-ons (DKA, mHC); the head is already trained, so it runs at the scaled rate with the rest of the ResNet.
    """
    new_prefixes = ADDON_PREFIXES if config.init_weights else ("fc.", *ADDON_PREFIXES)
    groups = []
    for is_new in (False, True):
        named = [(name, p) for name, p in model.named_parameters()
                 if p.requires_grad and name.startswith(new_prefixes) == is_new]
        for decay in (True, False):
            params = [p for _, p in named if (p.ndim > 1) == decay]
            if params:
                groups.append({"params": params, "weight_decay": config.weight_decay if decay else 0.0,
                               "lr": config.learning_rate * (1.0 if is_new else config.backbone_lr_scale)})
    return groups


# ---------------------------------------------------------------- data

def make_resnet_transform(config: ResNetConfig, train: bool) -> v2.Transform:
    finish = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    if not train or config.augmentation == "none":
        return v2.Compose([v2.Resize(config.image_size, antialias=True), *finish])
    if config.augmentation == "default":
        return v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomRotation(degrees=15, interpolation=InterpolationMode.BILINEAR, fill=0),
            v2.RandomResizedCrop(config.image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05),
            *finish,
        ])
    if config.augmentation == "strong":
        return v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomRotation(degrees=30, interpolation=InterpolationMode.BILINEAR, fill=0),
            v2.RandomResizedCrop(config.image_size, scale=(0.7, 1.0), ratio=(0.9, 1.1), antialias=True),
            v2.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.15, hue=0.02),
            *finish,
        ])
    raise ValueError(f"Unknown augmentation: {config.augmentation}")


# ---------------------------------------------------------------- training

def train_resnet(config: ResNetConfig, seed: int, data: dict[str, SplitData], device: torch.device,
                 output_dir: Path | None = None, log=print, log_every: int = 1) -> dict:
    """Train one configuration. Keep the epoch with the best validation macro AUC; score test once."""
    amp = device.type == "cuda"
    set_all_seeds(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    def loader(name: str, train: bool, shuffle: bool) -> DataLoader:
        dataset = RetinaDataset(data[name].images, data[name].labels, make_resnet_transform(config, train))
        generator = torch.Generator().manual_seed(seed) if shuffle else None
        return DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle, generator=generator,
                          num_workers=0, pin_memory=device.type == "cuda")

    train_loader = loader("train", train=True, shuffle=True)
    validation_loader = loader("validation", train=False, shuffle=False)
    test_loader = loader("test", train=False, shuffle=False)
    train_eval_loader = loader("train", train=False, shuffle=False) if config.track_train_auc else None

    model = build_model(config).to(device)
    train_labels = data["train"].labels
    positives = train_labels.sum(dim=0)
    pos_weight = (len(train_labels) - positives) / positives if config.class_weighting else torch.ones(len(TARGETS))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    validation_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(parameter_groups(model, config), lr=config.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs, eta_min=0.0)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    trainable = [p for p in model.parameters() if p.requires_grad]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history = []
    best_auc, best_epoch, best_state = -math.inf, 0, None
    stopped_early = False
    start = time.perf_counter()

    def evaluate(epoch: int, train_loss: float, learning_rate: float) -> dict:
        nonlocal best_auc, best_epoch, best_state
        validation_labels, validation_logits = predict(model, validation_loader, device, amp)
        validation_loss = float(validation_loss_fn(torch.from_numpy(validation_logits),
                                                   torch.from_numpy(validation_labels)))
        class_auc = per_class_auc(validation_labels, sigmoid(validation_logits))
        validation_auc = float(np.mean(list(class_auc.values())))
        if validation_auc > best_auc:
            best_auc, best_epoch = validation_auc, epoch
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
        row = {"epoch": epoch, "learning_rate": learning_rate, "train_loss": train_loss}
        if train_eval_loader is not None:
            labels, logits = predict(model, train_eval_loader, device, amp)
            row["train_macro_auc"] = float(np.mean(list(per_class_auc(labels, sigmoid(logits)).values())))
        row.update({"validation_loss": validation_loss, "validation_macro_auc": validation_auc,
                    **{f"validation_auc_{target}": value for target, value in class_auc.items()},
                    "elapsed_seconds": time.perf_counter() - start})
        history.append(row)
        return row

    if config.init_weights is not None:
        # Epoch 0 is the saved ResNet before any fine-tuning; keeping it means the add-on did not help.
        row = evaluate(0, math.nan, optimizer.param_groups[-1]["lr"])
        log(f"{config.name} seed {seed} epoch   0  (loaded saved weights)  val_auc {row['validation_macro_auc']:.4f}")

    for epoch in range(1, config.max_epochs + 1):
        set_train_mode(model, config)
        learning_rate = optimizer.param_groups[-1]["lr"]
        train_loss = 0.0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
            loss = loss_fn(logits.float(), targets)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(trainable, config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(targets)
        scheduler.step()

        row = evaluate(epoch, train_loss / len(train_labels), learning_rate)
        validation_auc = row["validation_macro_auc"]

        stopping = config.patience is not None and epoch - best_epoch >= config.patience
        if epoch % log_every == 0 or epoch == 1 or stopping or epoch == config.max_epochs:
            train_auc_text = f"train_auc {row['train_macro_auc']:.4f}  " if "train_macro_auc" in row else ""
            log(f"{config.name} seed {seed} epoch {epoch:3d}  train_loss {row['train_loss']:.4f}  "
                f"{train_auc_text}val_auc {validation_auc:.4f}  best {best_auc:.4f} (epoch {best_epoch})")
        if stopping:
            stopped_early = True
            break

    runtime_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    test_labels, test_logits = predict(model, test_loader, device, amp)
    test_probabilities = sigmoid(test_logits)
    test_auc = per_class_auc(test_labels, test_probabilities)
    best_row = next(row for row in history if row["epoch"] == best_epoch)

    metrics = {
        "config": config.name,
        "seed": seed,
        "test_macro_auc": float(np.mean(list(test_auc.values()))),
        "test_auc_by_class": test_auc,
        "best_epoch": best_epoch,
        "best_validation_macro_auc": best_auc,
        "train_macro_auc_at_best_epoch": best_row.get("train_macro_auc"),
        "validation_auc_by_class": {target: best_row[f"validation_auc_{target}"] for target in TARGETS},
        "epochs_trained": history[-1]["epoch"],
        "stopped_early": stopped_early,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in trainable),
        "runtime_seconds": runtime_seconds,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "run_config": asdict(config),
    }
    predictions = data["test"].frame[["image_id", "analysis_group_id", "source_dataset"]].copy()
    for index, target in enumerate(TARGETS):
        predictions[f"{target}_true"] = test_labels[:, index].astype(int)
        predictions[f"{target}_prob"] = test_probabilities[:, index]

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        predictions.to_csv(output_dir / "test_predictions.csv", index=False)
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        if config.save_weights:
            torch.save(best_state, output_dir / "best_model.pt")
    return metrics

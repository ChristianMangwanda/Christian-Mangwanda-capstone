"""Shared model, data, and training code for the baseline CNN ablation study.

The defaults reproduce baseline_cnn.ipynb. Each ablation configuration changes one
field of RunConfig.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode, v2

TARGETS = ["DR", "NORMAL", "ODC", "MH", "DN"]
SPLIT_SIZES = {"train": 1044, "validation": 147, "test": 298}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


@dataclass(frozen=True)
class RunConfig:
    name: str = "baseline"
    widths: tuple[int, ...] = (32, 64, 128, 256, 256)
    kernel_size: int = 3
    first_kernel_size: int | None = None  # overrides the kernel of the very first conv layer only
    kernel_sizes: tuple[int, ...] | None = None  # one kernel per block; overrides kernel_size when set
    batch_norm: bool = True
    dropout: float = 0.3
    class_weighting: bool = True
    augmentation: str = "standard"  # "none", "standard", "strong", or "stronger"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    max_epochs: int = 100
    patience: int | None = 15  # None trains for max_epochs
    grad_clip: float = 1.0
    track_train_auc: bool = False  # score the un-augmented training images every epoch


ABLATION_CONFIGS = [
    RunConfig(),
    RunConfig(name="depth_4_blocks", widths=(32, 64, 128, 256)),
    RunConfig(name="depth_6_blocks", widths=(32, 64, 128, 256, 256, 256)),
    RunConfig(name="width_half", widths=(16, 32, 64, 128, 128)),
    RunConfig(name="width_double", widths=(64, 128, 256, 512, 512)),
    RunConfig(name="no_batch_norm", batch_norm=False),
    RunConfig(name="dropout_0", dropout=0.0),
    RunConfig(name="dropout_0.5", dropout=0.5),
    RunConfig(name="no_class_weighting", class_weighting=False),
    RunConfig(name="augmentation_none", augmentation="none"),
    RunConfig(name="augmentation_strong", augmentation="strong"),
    RunConfig(name="lr_3e-4", learning_rate=3e-4),
    RunConfig(name="lr_3e-3", learning_rate=3e-3),
]
ABLATION_SEEDS = [42, 43, 44]

# Combines the two configurations that tied for the best mean validation AUC in the ablation.
FOLLOWUP_CONFIGS = [
    RunConfig(name="strong_aug_no_weighting", class_weighting=False, augmentation="strong"),
]


# ---------------------------------------------------------------- model

class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, batch_norm: bool = True, convs: int = 2,
                 kernel_size: int = 3, first_kernel_size: int | None = None):
        super().__init__()
        layers = []
        for index in range(convs):
            kernel = first_kernel_size if index == 0 and first_kernel_size is not None else kernel_size
            layers.append(nn.Conv2d(in_channels if index == 0 else out_channels, out_channels, kernel,
                                    padding=kernel // 2, bias=not batch_norm))
            if batch_norm:
                layers.append(nn.BatchNorm2d(out_channels))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.MaxPool2d(2))
        self.layers = nn.Sequential(*layers)

    def forward(self, value: Tensor) -> Tensor:
        return self.layers(value)


class BaselineCNN(nn.Module):
    def __init__(self, widths: tuple[int, ...] = (32, 64, 128, 256, 256), num_classes: int = len(TARGETS),
                 dropout: float = 0.3, batch_norm: bool = True, kernel_size: int = 3,
                 first_kernel_size: int | None = None, kernel_sizes: tuple[int, ...] | None = None):
        super().__init__()
        if kernel_sizes is not None and len(kernel_sizes) != len(widths):
            raise ValueError("kernel_sizes needs one kernel per block")
        block_kernels = kernel_sizes if kernel_sizes is not None else (kernel_size,) * len(widths)
        channels = (3, *widths)
        self.features = nn.Sequential(*[
            ConvBlock(channels[index], channels[index + 1], batch_norm, kernel_size=block_kernels[index],
                      first_kernel_size=first_kernel_size if index == 0 else None)
            for index in range(len(widths))
        ])
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(widths[-1], num_classes)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.01)
                nn.init.zeros_(module.bias)

    def forward(self, image: Tensor) -> Tensor:
        value = self.features(image)
        value = torch.flatten(self.pool(value), 1)
        return self.head(self.dropout(value))


# ---------------------------------------------------------------- data

def load_split(data_dir: Path, fold: int = 1) -> pd.DataFrame:
    return pd.read_csv(data_dir / f"fold{fold}_split.csv", dtype={"image_id": str})


def load_images(frame: pd.DataFrame, image_dir: Path) -> Tensor:
    hashes = frame["image_sha256"] if "image_sha256" in frame else [None] * len(frame)
    images = []
    for image_id, expected in zip(frame["image_id"], hashes):
        image_path = image_dir / f"{image_id}.png"
        if expected is not None and hashlib.sha256(image_path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{image_path} does not match its split-file hash")
        with Image.open(image_path) as image:
            array = np.asarray(image.convert("RGB"))
        images.append(torch.from_numpy(array.copy()).permute(2, 0, 1))
    return torch.stack(images)


def make_transform(augmentation: str) -> v2.Transform:
    finish = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)]
    if augmentation == "none":
        return v2.Compose(finish)
    if augmentation == "standard":
        return v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=10, interpolation=InterpolationMode.BILINEAR, fill=0),
            *finish,
        ])
    if augmentation == "strong":
        return v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomRotation(degrees=30, interpolation=InterpolationMode.BILINEAR, fill=0),
            v2.RandomResizedCrop(224, scale=(0.85, 1.0), ratio=(0.95, 1.05), antialias=True),
            v2.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            *finish,
        ])
    if augmentation == "stronger":
        return v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomAffine(degrees=180, scale=(0.85, 1.15), shear=10,
                            interpolation=InterpolationMode.BILINEAR, fill=0),
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
            v2.RandomApply([v2.GaussianBlur(kernel_size=5, sigma=(0.1, 1.5))], p=0.3),
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomApply([v2.GaussianNoise(mean=0.0, sigma=0.03)], p=0.5),
            v2.Normalize(MEAN, STD),
        ])
    raise ValueError(f"Unknown augmentation: {augmentation}")


class RetinaDataset(Dataset):
    def __init__(self, images: Tensor, labels: Tensor, transform: v2.Transform):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        return self.transform(self.images[index]), self.labels[index]


@dataclass
class SplitData:
    frame: pd.DataFrame
    images: Tensor
    labels: Tensor = field(init=False)

    def __post_init__(self) -> None:
        self.labels = torch.tensor(self.frame[TARGETS].to_numpy(), dtype=torch.float32)


def load_data(data_dir: Path, fold: int = 1) -> dict[str, SplitData]:
    split = load_split(data_dir, fold)
    data = {}
    for name in SPLIT_SIZES:
        frame = split[split["split"] == name].reset_index(drop=True)
        data[name] = SplitData(frame, load_images(frame, data_dir / "images"))
    return data


# ---------------------------------------------------------------- training

def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def per_class_auc(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    return {
        target: float(roc_auc_score(labels[:, index], probabilities[:, index]))
        for index, target in enumerate(TARGETS)
    }


def parameter_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    return [
        {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": weight_decay},
        {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0},
    ]


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, logits = [], []
    for images, targets in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            output = model(images.to(device, non_blocking=True))
        logits.append(output.float().cpu())
        labels.append(targets)
    return torch.cat(labels).numpy(), torch.cat(logits).numpy()


def train_run(config: RunConfig, seed: int, data: dict[str, SplitData], device: torch.device,
              output_dir: Path | None = None, log=print, log_every: int = 1) -> dict:
    """Train one configuration with one seed. Select the epoch on validation and score test once."""
    amp = device.type == "cuda"
    set_all_seeds(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    def loader(name: str, transform: v2.Transform, shuffle: bool) -> DataLoader:
        dataset = RetinaDataset(data[name].images, data[name].labels, transform)
        generator = torch.Generator().manual_seed(seed) if shuffle else None
        return DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle, generator=generator,
                          num_workers=0, pin_memory=device.type == "cuda")

    eval_transform = make_transform("none")
    train_loader = loader("train", make_transform(config.augmentation), shuffle=True)
    validation_loader = loader("validation", eval_transform, shuffle=False)
    test_loader = loader("test", eval_transform, shuffle=False)

    train_eval_loader = loader("train", eval_transform, shuffle=False) if config.track_train_auc else None

    model = BaselineCNN(config.widths, dropout=config.dropout, batch_norm=config.batch_norm,
                        kernel_size=config.kernel_size, first_kernel_size=config.first_kernel_size,
                        kernel_sizes=config.kernel_sizes).to(device)
    train_labels = data["train"].labels
    positives = train_labels.sum(dim=0)
    pos_weight = (len(train_labels) - positives) / positives if config.class_weighting else torch.ones(len(TARGETS))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    validation_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(parameter_groups(model, config.weight_decay), lr=config.learning_rate,
                                  betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs, eta_min=0.0)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history = []
    best_auc, best_epoch, best_state = -math.inf, 0, None
    stopped_early = False
    start = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        learning_rate = optimizer.param_groups[0]["lr"]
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
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(targets)
        scheduler.step()

        validation_labels, validation_logits = predict(model, validation_loader, device, amp)
        validation_loss = float(validation_loss_fn(torch.from_numpy(validation_logits),
                                                   torch.from_numpy(validation_labels)))
        class_auc = per_class_auc(validation_labels, sigmoid(validation_logits))
        validation_auc = float(np.mean(list(class_auc.values())))
        if validation_auc > best_auc:
            best_auc, best_epoch = validation_auc, epoch
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in model.state_dict().items()})
        train_extra = {}
        if train_eval_loader is not None:
            train_eval_labels, train_eval_logits = predict(model, train_eval_loader, device, amp)
            train_extra["train_macro_auc"] = float(np.mean(list(
                per_class_auc(train_eval_labels, sigmoid(train_eval_logits)).values())))

        history.append({
            "epoch": epoch,
            "learning_rate": learning_rate,
            "train_loss": train_loss / len(train_labels),
            **train_extra,
            "validation_loss": validation_loss,
            "validation_macro_auc": validation_auc,
            **{f"validation_auc_{target}": value for target, value in class_auc.items()},
            "elapsed_seconds": time.perf_counter() - start,
        })
        stopping = config.patience is not None and epoch - best_epoch >= config.patience
        if epoch % log_every == 0 or epoch == 1 or stopping or epoch == config.max_epochs:
            train_auc_text = f"train_auc {train_extra['train_macro_auc']:.4f}  " if train_extra else ""
            log(f"{config.name} seed {seed} epoch {epoch:3d}  train_loss {history[-1]['train_loss']:.4f}  "
                f"{train_auc_text}val_auc {validation_auc:.4f}  best {best_auc:.4f} (epoch {best_epoch})")
        if stopping:
            stopped_early = True
            break

    runtime_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    test_labels, test_logits = predict(model, test_loader, device, amp)
    test_probabilities = sigmoid(test_logits)
    test_auc = per_class_auc(test_labels, test_probabilities)
    best_row = history[best_epoch - 1]

    metrics = {
        "config": config.name,
        "seed": seed,
        "test_macro_auc": float(np.mean(list(test_auc.values()))),
        "test_auc_by_class": test_auc,
        "best_epoch": best_epoch,
        "best_validation_macro_auc": best_auc,
        "train_macro_auc_at_best_epoch": best_row.get("train_macro_auc"),
        "validation_auc_by_class": {target: best_row[f"validation_auc_{target}"] for target in TARGETS},
        "epochs_trained": len(history),
        "stopped_early": stopped_early,
        "parameters": sum(p.numel() for p in model.parameters()),
        "runtime_seconds": runtime_seconds,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__,
        "run_config": {**asdict(config), "widths": list(config.widths)},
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
    return metrics

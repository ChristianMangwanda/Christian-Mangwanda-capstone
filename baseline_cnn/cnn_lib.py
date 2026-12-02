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
from torch.nn import functional as F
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
    adapter: str | None = None  # "dka" or "standard", before the final conv block
    adapter_width: int = 16
    large_kernel: int = 51
    small_kernel: int = 5
    adapter_block: int | None = None  # 0-based conv block the adapter follows; None = second to last (block 4 of 5)
    neck: str | None = None  # "residual" or "mhc", after global pooling
    neck_width: int = 64
    save_weights: bool = False  # write the kept epoch's weights to best_model.pt
    init_weights: str | None = None  # start from a saved tuned CNN; scores it as epoch 0 before training
    backbone_lr_scale: float = 1.0  # CNN learning rate multiplier; add-ons keep learning_rate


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

class StandardAdapter(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.down = nn.Conv2d(channels, width, 1)
        self.up = nn.Conv2d(width, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, value: Tensor) -> Tensor:
        return value + self.up(F.gelu(self.down(value)))


class DualKernelAdapter(nn.Module):
    def __init__(self, channels: int, width: int = 16, large_kernel: int = 51, small_kernel: int = 5):
        super().__init__()
        if any(kernel < 1 or kernel % 2 == 0 for kernel in (large_kernel, small_kernel)):
            raise ValueError("DKA kernels must be positive and odd")
        self.down = nn.Conv2d(channels, width, 1)
        self.large = nn.Conv2d(width, width, large_kernel, padding=large_kernel // 2, groups=width)
        self.small = nn.Conv2d(width, width, small_kernel, padding=small_kernel // 2, groups=width)
        self.up = nn.Conv2d(width, channels, 1)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, value: Tensor) -> Tensor:
        reduced = self.down(value)
        return value + self.up(F.gelu(self.large(reduced) + self.small(reduced)))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.first = nn.Linear(channels, width)
        self.second = nn.Linear(width, channels)
        nn.init.zeros_(self.second.weight)
        nn.init.zeros_(self.second.bias)

    def forward(self, value: Tensor) -> Tensor:
        return value + self.second(F.gelu(self.first(self.norm(value))))


class ResidualNeck(nn.Sequential):
    def __init__(self, channels: int, width: int = 64, blocks: int = 4):
        super().__init__(*[ResidualBlock(channels, width) for _ in range(blocks)])


class RMSNormNoAffine(nn.Module):
    def __init__(self, epsilon: float = 1e-6):
        super().__init__()
        self.epsilon = epsilon

    def forward(self, value: Tensor) -> Tensor:
        normalized = value.float() * torch.rsqrt(value.float().square().mean(dim=-1, keepdim=True) + self.epsilon)
        return normalized.to(value.dtype)


def sinkhorn_knopp(logits: Tensor, iterations: int = 20) -> Tensor:
    """Normalize rows then columns in float32, as specified in study section 4.5."""
    if iterations < 1:
        raise ValueError("Sinkhorn needs at least one iteration")
    matrix = logits.float()
    matrix = (matrix - matrix.amax(dim=(-2, -1), keepdim=True)).exp()
    for _ in range(iterations):
        matrix = matrix / matrix.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
        matrix = matrix / matrix.sum(dim=-2, keepdim=True).clamp_min(torch.finfo(torch.float32).tiny)
    return matrix


class MHCBlock(nn.Module):
    def __init__(self, channels: int, width: int = 64, streams: int = 4):
        super().__init__()
        if streams != 4:
            raise ValueError("The study mHC neck uses four streams")
        self.streams = streams
        self.norm = nn.LayerNorm(channels)
        self.first = nn.Linear(channels, width)
        self.second = nn.Linear(width, channels)
        nn.init.zeros_(self.second.weight)
        nn.init.zeros_(self.second.bias)
        self.router_norm = RMSNormNoAffine()
        self.router_projection = nn.Linear(streams * channels, 2 * streams + streams ** 2, bias=False)
        nn.init.xavier_uniform_(self.router_projection.weight)
        self.pre_bias = nn.Parameter(torch.full((streams,), math.log(1 / (streams - 1))))
        self.post_bias = nn.Parameter(torch.zeros(streams))
        target = 0.99 * torch.eye(streams) + 0.01 * torch.ones(streams, streams) / streams
        self.residual_bias = nn.Parameter(target.log().flatten())
        self.alpha_pre = nn.Parameter(torch.tensor(0.01))
        self.alpha_post = nn.Parameter(torch.tensor(0.01))
        self.alpha_residual = nn.Parameter(torch.tensor(0.01))

    def maps(self, streams: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        with torch.autocast(streams.device.type, enabled=False):
            vector = streams.float().flatten(1)
            dynamic = self.router_projection(self.router_norm(vector))
            pre, post, residual = dynamic.split([4, 4, 16], dim=-1)
            pre = torch.sigmoid(self.alpha_pre * pre + self.pre_bias).unsqueeze(1)
            post = (2 * torch.sigmoid(self.alpha_post * post + self.post_bias)).unsqueeze(1)
            residual = sinkhorn_knopp((self.alpha_residual * residual + self.residual_bias).reshape(-1, 4, 4))
        return pre, post, residual

    def forward(self, streams: Tensor) -> Tensor:
        # These small pooled-feature blocks stay float32, including router matrix products.
        with torch.autocast(streams.device.type, enabled=False):
            pre, post, residual = self.maps(streams)
            combined = torch.bmm(pre, streams.float()).squeeze(1)
            update = self.second(F.gelu(self.first(self.norm(combined))))
            output = torch.bmm(residual, streams.float()) + post.transpose(1, 2) * update.unsqueeze(1)
        return output


class MHCNeck(nn.Module):
    def __init__(self, channels: int, width: int = 64, blocks: int = 4, streams: int = 4):
        super().__init__()
        self.streams = streams
        self.blocks = nn.ModuleList([MHCBlock(channels, width, streams) for _ in range(blocks)])

    def forward(self, value: Tensor) -> Tensor:
        streams = value.float().unsqueeze(1).repeat(1, self.streams, 1)
        for block in self.blocks:
            streams = block(streams)
        return streams.mean(dim=1)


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
                 first_kernel_size: int | None = None, kernel_sizes: tuple[int, ...] | None = None,
                 adapter: str | None = None, adapter_width: int = 16, large_kernel: int = 51,
                 small_kernel: int = 5, neck: str | None = None, neck_width: int = 64,
                 adapter_block: int | None = None):
        super().__init__()
        if not widths or any(width < 1 for width in widths):
            raise ValueError("widths must contain positive channel counts")
        if adapter not in (None, "dka", "standard") or neck not in (None, "residual", "mhc"):
            raise ValueError("Unknown adapter or neck")
        if adapter is not None and (len(widths) < 2 or adapter_width < 1):
            raise ValueError("An adapter needs two or more conv blocks and a positive width")
        if neck is not None and neck_width < 1:
            raise ValueError("neck_width must be positive")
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
        # Create paper components last so the baseline initialization cannot erase their zero outputs.
        self.adapter_position = len(widths) - 2 if adapter_block is None else adapter_block
        if adapter is not None and not 0 <= self.adapter_position < len(widths) - 1:
            raise ValueError("adapter_block must be a conv block before the last one")
        self.adapter = nn.Identity()
        if adapter == "dka":
            self.adapter = DualKernelAdapter(widths[self.adapter_position], adapter_width, large_kernel, small_kernel)
        elif adapter == "standard":
            self.adapter = StandardAdapter(widths[self.adapter_position], adapter_width)
        self.neck = nn.Identity()
        if neck == "residual":
            self.neck = ResidualNeck(widths[-1], neck_width)
        elif neck == "mhc":
            self.neck = MHCNeck(widths[-1], neck_width)

    def reset_parameters(self) -> None:
        for module in [*self.features.modules(), *self.head.modules()]:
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
        value = image
        for index, block in enumerate(self.features):
            value = block(value)
            if index == self.adapter_position:
                value = self.adapter(value)
        value = torch.flatten(self.pool(value), 1)
        return self.head(self.dropout(self.neck(value)))


def build_model(config: RunConfig) -> BaselineCNN:
    return BaselineCNN(
        config.widths, dropout=config.dropout, batch_norm=config.batch_norm, kernel_size=config.kernel_size,
        first_kernel_size=config.first_kernel_size, kernel_sizes=config.kernel_sizes,
        adapter=config.adapter, adapter_width=config.adapter_width, large_kernel=config.large_kernel,
        small_kernel=config.small_kernel, neck=config.neck, neck_width=config.neck_width,
        adapter_block=config.adapter_block,
    )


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


ADDON_PREFIXES = ("adapter.", "neck.")


def parameter_groups(model: nn.Module, weight_decay: float, learning_rate: float | None = None,
                     backbone_lr_scale: float = 1.0) -> list[dict]:
    """Decay matrices only. CNN parameters run at learning_rate * backbone_lr_scale, add-ons at learning_rate."""
    groups = []
    for added in (False, True):
        named = [(name, p) for name, p in model.named_parameters() if name.startswith(ADDON_PREFIXES) == added]
        for decay in (True, False):
            params = [p for _, p in named if (p.ndim > 1) == decay]
            if not params:
                continue
            group = {"params": params, "weight_decay": weight_decay if decay else 0.0}
            if learning_rate is not None:
                group["lr"] = learning_rate * (1.0 if added else backbone_lr_scale)
            groups.append(group)
    return groups


def load_base_weights(model: nn.Module, path: str | Path) -> None:
    """Load a saved tuned-CNN state; only the zero-initialized add-on weights may be missing."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not key.startswith(ADDON_PREFIXES) for key in missing):
        raise ValueError(f"{path} does not match the model: missing {missing}, unexpected {unexpected}")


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

    model = build_model(config)
    if config.init_weights is not None:
        load_base_weights(model, config.init_weights)
    model = model.to(device)
    train_labels = data["train"].labels
    positives = train_labels.sum(dim=0)
    pos_weight = (len(train_labels) - positives) / positives if config.class_weighting else torch.ones(len(TARGETS))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    validation_loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        parameter_groups(model, config.weight_decay, config.learning_rate, config.backbone_lr_scale),
        lr=config.learning_rate, betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.max_epochs, eta_min=0.0)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    history = []
    best_auc, best_epoch, best_state = -math.inf, 0, None
    stopped_early = False
    start = time.perf_counter()

    def evaluate(epoch: int, train_loss: float, learning_rates: tuple[float, float]) -> float:
        nonlocal best_auc, best_epoch, best_state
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
            "learning_rate": learning_rates[1],
            "backbone_learning_rate": learning_rates[0],
            "train_loss": train_loss,
            **train_extra,
            "validation_loss": validation_loss,
            "validation_macro_auc": validation_auc,
            **{f"validation_auc_{target}": value for target, value in class_auc.items()},
            "elapsed_seconds": time.perf_counter() - start,
        })
        return validation_auc

    def current_learning_rates() -> tuple[float, float]:
        return optimizer.param_groups[0]["lr"], optimizer.param_groups[-1]["lr"]

    if config.init_weights is not None:
        # Epoch 0 is the loaded tuned CNN before any fine-tuning; keeping it means the add-on did not help.
        validation_auc = evaluate(0, math.nan, current_learning_rates())
        log(f"{config.name} seed {seed} epoch   0  (loaded base weights)  val_auc {validation_auc:.4f}")

    for epoch in range(1, config.max_epochs + 1):
        model.train()
        learning_rates = current_learning_rates()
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

        validation_auc = evaluate(epoch, train_loss / len(train_labels), learning_rates)
        stopping = config.patience is not None and epoch - best_epoch >= config.patience
        if epoch % log_every == 0 or epoch == 1 or stopping or epoch == config.max_epochs:
            train_auc_text = (f"train_auc {history[-1]['train_macro_auc']:.4f}  "
                              if "train_macro_auc" in history[-1] else "")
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
        if config.save_weights:
            torch.save(best_state, output_dir / "best_model.pt")
    return metrics

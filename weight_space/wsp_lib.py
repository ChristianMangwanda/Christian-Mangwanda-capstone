"""Weight-space programming helpers for the CNN + DKA + mHC model.

Load a saved model, score it, read its weights and edit them. Nothing here computes a gradient or runs an
optimizer. Every edit is a function that takes a model and returns an edited copy. Closed-form fits (ridge
regression, LDA, BatchNorm averages) are allowed. Only training and validation images are ever loaded:
`load_split_images` refuses to load the test split.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "baseline_cnn")]
from cnn_lib import TARGETS, RunConfig, build_model, load_images, load_split, make_transform  # noqa: E402

CONFIG = RunConfig(name="ft_dka_mhc", augmentation="strong", adapter="dka", neck="mhc")
SEED = 42
CLEAN = make_transform("none")
AUGMENT = make_transform("strong")


# ---------------------------------------------------------------- loading

def load_model(weights_dir: Path, fold: int, device: torch.device) -> nn.Module:
    path = Path(weights_dir) / f"ft_dka_mhc_fold{fold}_seed{SEED}" / "best_model.pt"
    model = build_model(CONFIG)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def load_split_images(data_dir: Path, fold: int, splits=("train", "validation")) -> dict:
    if "test" in splits:
        raise ValueError("The test split is not loaded during reading and editing")
    frame_all = load_split(Path(data_dir), fold)
    out = {}
    for name in splits:
        frame = frame_all[frame_all["split"] == name].reset_index(drop=True)
        out[name] = (load_images(frame, Path(data_dir) / "images"), frame[TARGETS].to_numpy().astype(np.float32))
    return out


# ---------------------------------------------------------------- scoring

@torch.no_grad()
def run(model: nn.Module, images: torch.Tensor, device: torch.device, augment: bool = False,
        batch: int = 64, capture: str | None = "head") -> tuple[np.ndarray, np.ndarray | None]:
    """Full float32 forward pass. Returns logits and, if asked, the inputs to the head (the final 256 features)."""
    model.eval()
    captured = []
    hook = None
    if capture == "head":
        hook = model.head.register_forward_hook(lambda m, i, o: captured.append(i[0].detach().float().cpu()))
    logits = []
    try:
        for start in range(0, len(images), batch):
            chunk = images[start:start + batch]
            x = torch.stack([AUGMENT(image) for image in chunk]) if augment else CLEAN(chunk)
            logits.append(model(x.to(device)).float().cpu())
    finally:
        if hook is not None:
            hook.remove()
    features = torch.cat(captured).numpy() if captured else None
    return torch.cat(logits).numpy(), features


def auc(labels: np.ndarray, logits: np.ndarray) -> tuple[float, dict]:
    per = {t: float(roc_auc_score(labels[:, i], logits[:, i])) for i, t in enumerate(TARGETS)}
    return float(np.mean(list(per.values()))), per


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def weight_diff(before: nn.Module, after: nn.Module) -> dict:
    """How many weights an edit changed or set to zero, and the size of the edited model."""
    a, b = before.state_dict(), after.state_dict()
    changed = zeroed = 0
    for key, value in a.items():
        if key not in b or b[key].shape != value.shape or not value.is_floating_point():
            continue
        diff = b[key] != value
        changed += int(diff.sum())
        zeroed += int((diff & (b[key] == 0)).sum())
    return {"weights_changed": changed, "weights_zeroed": zeroed, "params_after": count_params(after)}


# ---------------------------------------------------------------- reading

def part_of(name: str) -> str:
    if name.startswith("adapter."):
        return "DKA adapter"
    if name.startswith("neck."):
        return "mHC neck"
    if name.startswith("head."):
        return "head"
    return "CNN backbone"


def weight_table(model: nn.Module) -> list[dict]:
    rows = {}
    for name, p in model.named_parameters():
        rows[part_of(name)] = rows.get(part_of(name), 0) + p.numel()
    total = sum(rows.values())
    return [{"part": k, "weights": v, "share": v / total} for k, v in rows.items()]


@torch.no_grad()
def adapter_map_size(model: nn.Module, device: torch.device) -> tuple[int, int]:
    seen = {}
    hook = model.adapter.register_forward_hook(lambda m, i, o: seen.update(shape=tuple(i[0].shape)))
    model(torch.zeros(1, 3, 224, 224, device=device))
    hook.remove()
    return seen["shape"][-2:]


@torch.no_grad()
def adapter_stats(model: nn.Module, images: torch.Tensor, device: torch.device) -> dict:
    """Size of DKA's change relative to its input, and how much each of its 16 channels writes back."""
    adapter = model.adapter
    store = {"in": 0.0, "delta": 0.0, "energy": torch.zeros(adapter.up.in_channels)}

    def hook(module, inputs, output):
        x = inputs[0].float()
        hidden = torch.nn.functional.gelu(module.large(module.down(x)) + module.small(module.down(x)))
        store["in"] += float(x.square().sum())
        store["delta"] += float((output.float() - x).square().sum())
        column_norms = module.up.weight.float().squeeze(-1).squeeze(-1).square().sum(0)  # one per channel
        store["energy"] += (hidden.square().sum(dim=(0, 2, 3)) * column_norms).cpu()

    handle = adapter.register_forward_hook(hook)
    run(model, images, device, capture=None)
    handle.remove()
    energy = store["energy"] / store["energy"].sum()
    return {"relative_change": (store["delta"] / store["in"]) ** 0.5, "channel_energy_share": energy.tolist()}


@torch.no_grad()
def mhc_stats(model: nn.Module, images: torch.Tensor, device: torch.device) -> list[dict]:
    """Per mHC block: mean H_pre, H_post, H_res over the images and the size of the block's update."""
    rows, handles = [], []
    sums = [dict(pre=0, post=0, res=0, keep=0.0, update=0.0, n=0) for _ in model.neck.blocks]
    for index, block in enumerate(model.neck.blocks):
        def hook(module, inputs, output, s=sums[index]):
            streams = inputs[0].float()
            pre, post, res = module.maps(streams)
            kept = torch.bmm(res, streams)
            s["pre"] = s["pre"] + pre.sum(0).cpu()
            s["post"] = s["post"] + post.sum(0).cpu()
            s["res"] = s["res"] + res.sum(0).cpu()
            s["keep"] += float(kept.square().sum())
            s["update"] += float((output.float() - kept).square().sum())
            s["n"] += len(streams)
        handles.append(block.register_forward_hook(hook))
    run(model, images, device, capture=None)
    for handle in handles:
        handle.remove()
    for index, s in enumerate(sums):
        rows.append({"block": index + 1, "H_pre": (s["pre"] / s["n"]).squeeze().tolist(),
                     "H_post": (s["post"] / s["n"]).squeeze().tolist(), "H_res": (s["res"] / s["n"]).tolist(),
                     "update_relative_size": (s["update"] / s["keep"]) ** 0.5})
    return rows


# ---------------------------------------------------------------- edits (each returns an edited copy)

def dka_trim(model: nn.Module, used: int) -> nn.Module:
    """Shrink the large DKA kernels to the central `used` x `used` window, the only part that touches real pixels."""
    edited = copy.deepcopy(model)
    large = edited.adapter.large
    cut = (large.kernel_size[0] - used) // 2
    new = nn.Conv2d(large.in_channels, large.out_channels, used, padding=used // 2, groups=large.groups)
    new = new.to(large.weight.device)
    new.weight.data = large.weight.data[:, :, cut:cut + used, cut:cut + used].clone()
    new.bias.data = large.bias.data.clone()
    edited.adapter.large = new
    return edited


def dka_scale(model: nn.Module, scale: float) -> nn.Module:
    edited = copy.deepcopy(model)
    edited.adapter.up.weight.data *= scale
    edited.adapter.up.bias.data *= scale
    return edited


def dka_drop_channels(model: nn.Module, channels: list[int]) -> nn.Module:
    edited = copy.deepcopy(model)
    edited.adapter.up.weight.data[:, channels] = 0
    return edited


def mhc_update_scale(model: nn.Module, scale: float) -> nn.Module:
    """Scale every mHC block's update. Scaling the update is the same as scaling H_post."""
    edited = copy.deepcopy(model)
    for block in edited.neck.blocks:
        block.second.weight.data *= scale
        block.second.bias.data *= scale
    return edited


def mhc_fixed(model: nn.Module, stats: list[dict]) -> nn.Module:
    """Replace the per-image mixing matrices by their average, written into the biases. The router is deleted."""
    edited = copy.deepcopy(model)
    for block, row in zip(edited.neck.blocks, stats):
        pre = torch.tensor(row["H_pre"]).clamp(1e-6, 1 - 1e-6)
        post = (torch.tensor(row["H_post"]) / 2).clamp(1e-6, 1 - 1e-6)
        res = torch.tensor(row["H_res"]).clamp_min(1e-8)
        device = block.pre_bias.device
        block.pre_bias.data = torch.logit(pre).to(device)
        block.post_bias.data = torch.logit(post).to(device)
        block.residual_bias.data = res.log().flatten().to(device)
        for alpha in (block.alpha_pre, block.alpha_post, block.alpha_residual):
            alpha.data.zero_()
        block.router_projection.weight.data.zero_()
    return edited


@torch.no_grad()
def bn_recalibrate(model: nn.Module, images: torch.Tensor, device: torch.device, augment: bool) -> nn.Module:
    """Recompute every BatchNorm average and variance from the training images (a closed-form average)."""
    edited = copy.deepcopy(model)
    norms = [m for m in edited.modules() if isinstance(m, nn.BatchNorm2d)]
    for norm in norms:
        norm.reset_running_stats()
        norm.momentum = None  # plain average over all batches
    edited.eval()
    for norm in norms:
        norm.train()
    torch.manual_seed(SEED)
    for start in range(0, len(images), 64):
        chunk = images[start:start + 64]
        x = torch.stack([AUGMENT(image) for image in chunk]) if augment else CLEAN(chunk)
        edited(x.to(device))
    return edited.eval()


def prune_backbone(model: nn.Module, fraction: float) -> nn.Module:
    """Set the smallest `fraction` of all backbone conv weights to zero (no labels used)."""
    edited = copy.deepcopy(model)
    weights = [m.weight for m in edited.features.modules() if isinstance(m, nn.Conv2d)]
    magnitudes = torch.cat([w.detach().abs().flatten() for w in weights])
    threshold = torch.quantile(magnitudes.float().cpu(), fraction).item() if fraction > 0 else -1
    for w in weights:
        w.data[w.data.abs() <= threshold] = 0
    return edited


def ridge_fit(X: np.ndarray, Y: np.ndarray, strength: float) -> tuple[np.ndarray, np.ndarray]:
    """Closed-form ridge regression from features to 0/1 labels. Returns weights (d x classes) and biases."""
    mean = X.mean(0)
    Xc, Yc = X - mean, Y - Y.mean(0)
    gram = Xc.T @ Xc
    lam = strength * np.trace(gram) / gram.shape[0]
    W = np.linalg.solve(gram + lam * np.eye(gram.shape[0]), Xc.T @ Yc)
    return W, Y.mean(0) - mean @ W


def lda_direction(X: np.ndarray, y: np.ndarray, shrink: float) -> np.ndarray:
    """Closed-form shrinkage LDA direction separating label 1 from label 0."""
    pos, neg = X[y == 1], X[y == 0]
    centred = np.vstack([pos - pos.mean(0), neg - neg.mean(0)])
    cov = np.cov(centred.T)
    cov = (1 - shrink) * cov + shrink * np.trace(cov) / cov.shape[0] * np.eye(cov.shape[0])
    return np.linalg.solve(cov, pos.mean(0) - neg.mean(0))


def set_head(model: nn.Module, W: np.ndarray, b: np.ndarray) -> nn.Module:
    edited = copy.deepcopy(model)
    device = edited.head.weight.device
    edited.head.weight.data = torch.tensor(W.T, dtype=torch.float32, device=device)
    edited.head.bias.data = torch.tensor(b, dtype=torch.float32, device=device)
    return edited


def blend_head(model: nn.Module, X: np.ndarray, W_new: np.ndarray, b_new: np.ndarray, weight: float,
               classes: list[int] | None = None) -> nn.Module:
    """Mix the old head with a new one class by class, each scaled to unit spread on X.

    AUC only depends on how images are ordered, so each class's scores are put on the same scale before mixing.
    """
    W_old = model.head.weight.detach().cpu().numpy().T.astype(np.float64)
    b_old = model.head.bias.detach().cpu().numpy().astype(np.float64)
    W, b = W_old.copy(), b_old.copy()
    for c in (classes if classes is not None else range(W.shape[1])):
        s_old = (X @ W_old[:, c]).std()
        s_new = (X @ W_new[:, c]).std()
        W[:, c] = (1 - weight) * W_old[:, c] / s_old + weight * W_new[:, c] / s_new
        b[c] = (1 - weight) * b_old[c] / s_old + weight * b_new[c] / s_new
    return set_head(model, W, b)


# ---------------------------------------------------------------- final programs (frozen after stage 2)

def load_test_images(data_dir: Path, fold: int):
    """Only for the single final scoring (stage 3), after every edit is frozen."""
    frame_all = load_split(Path(data_dir), fold)
    frame = frame_all[frame_all["split"] == "test"].reset_index(drop=True)
    return load_images(frame, Path(data_dir) / "images"), frame[TARGETS].to_numpy().astype(np.float32), frame


def head_refit(model: nn.Module, images: torch.Tensor, labels: np.ndarray, device: torch.device) -> nn.Module:
    """Edit A: ridge regression on 4 augmented views of the training images (strength 0.1), mixed 50/50."""
    torch.manual_seed(SEED)
    X = np.concatenate([run(model, images, device, augment=True)[1] for _ in range(4)])
    Y = np.tile(labels, (4, 1))
    Wr, br = ridge_fit(X, Y, 0.1)
    return blend_head(model, X, Wr, br, 0.5)


FINAL_PROGRAMS = {
    "A: head refit": lambda m, im, lab, dev: head_refit(m, im, lab, dev),
    "D: mHC update x1.5": lambda m, im, lab, dev: mhc_update_scale(m, 1.5),
    "E: trim DKA + prune 10%": lambda m, im, lab, dev: prune_backbone(dka_trim(m, 27), 0.1),
}

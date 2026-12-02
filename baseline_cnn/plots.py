"""Charts for the baseline CNN notebooks. Static matplotlib, light theme, for slides."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

TARGETS = ["DR", "NORMAL", "ODC", "MH", "DN"]

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e4e3df"
REFERENCE = "#8a8984"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated categorical slots 1-5


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "lines.linewidth": 2,
        "font.size": 10,
        "text.color": TEXT_PRIMARY,
    })


def save(figure: plt.Figure, path: Path | None) -> None:
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=200, bbox_inches="tight")


def top_epochs(history: pd.DataFrame, count: int = 5) -> pd.DataFrame:
    columns = ["epoch", "validation_macro_auc", "validation_loss", "train_loss"]
    table = history.nlargest(count, "validation_macro_auc", keep="first")[columns].reset_index(drop=True)
    table.index = table.index + 1
    table.index.name = "rank"
    return table.round(4)


def plot_training_curves(history: pd.DataFrame, best_epoch: int, title: str = "Training curves",
                         path: Path | None = None) -> plt.Figure:
    apply_style()
    figure, (auc_axis, loss_axis) = plt.subplots(1, 2, figsize=(11, 3.8))
    best = history.loc[history["epoch"] == best_epoch].iloc[0]

    has_train_auc = "train_macro_auc" in history
    validation_color = SERIES[1] if has_train_auc else SERIES[0]
    if has_train_auc:
        for column, label, color in [("train_macro_auc", "Train", SERIES[0]),
                                     ("validation_macro_auc", "Validation", SERIES[1])]:
            auc_axis.plot(history["epoch"], history[column], color=color, label=label)
            auc_axis.annotate(label, (history["epoch"].iloc[-1], history[column].iloc[-1]), xytext=(6, 0),
                              textcoords="offset points", va="center", color=TEXT_PRIMARY, fontsize=9)
        auc_axis.legend(loc="upper left")
        auc_axis.set_xlim(right=history["epoch"].max() * 1.12)
    else:
        auc_axis.plot(history["epoch"], history["validation_macro_auc"], color=validation_color)
    auc_axis.axvline(best_epoch, color=REFERENCE, linestyle="--", linewidth=1)
    auc_axis.plot(best_epoch, best["validation_macro_auc"], "o", color=validation_color, markersize=8,
                  markeredgecolor=SURFACE, markeredgewidth=2)
    auc_axis.annotate(f"best: epoch {best_epoch}\nAUC {best['validation_macro_auc']:.3f}",
                      (best_epoch, best["validation_macro_auc"]), xytext=(8, -70),
                      textcoords="offset points", ha="left", color=TEXT_PRIMARY, fontsize=9,
                      arrowprops={"arrowstyle": "-", "color": REFERENCE, "linewidth": 0.8})
    auc_axis.set_title("Macro AUC: train vs. validation" if has_train_auc else "Validation macro AUC")
    auc_axis.set_xlabel("Epoch")
    auc_axis.set_ylabel("Macro AUC")

    for column, label, color in [("train_loss", "Train", SERIES[0]), ("validation_loss", "Validation", SERIES[1])]:
        loss_axis.plot(history["epoch"], history[column], color=color, label=label)
        loss_axis.annotate(label, (history["epoch"].iloc[-1], history[column].iloc[-1]), xytext=(6, 0),
                           textcoords="offset points", va="center", color=TEXT_PRIMARY, fontsize=9)
    loss_axis.axvline(best_epoch, color=REFERENCE, linestyle="--", linewidth=1)
    loss_axis.set_title("Loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Loss")
    loss_axis.legend(loc="upper left")
    loss_axis.set_xlim(right=history["epoch"].max() * 1.12)

    figure.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold", color=TEXT_PRIMARY)
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_roc_curves(predictions: pd.DataFrame, auc_by_class: dict[str, float], title: str = "Test ROC curves",
                    path: Path | None = None) -> plt.Figure:
    apply_style()
    figure, axis = plt.subplots(figsize=(5.6, 5.2))
    axis.plot([0, 1], [0, 1], color=REFERENCE, linestyle="--", linewidth=1, label="Chance (0.5)")
    for target, color in zip(TARGETS, SERIES):
        false_positive, true_positive, _ = roc_curve(predictions[f"{target}_true"], predictions[f"{target}_prob"])
        axis.plot(false_positive, true_positive, color=color, label=f"{target}  {auc_by_class[target]:.3f}")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.01)
    axis.set_aspect("equal")
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate")
    axis.set_title(title)
    axis.legend(loc="lower right", title="Class  AUC", title_fontsize=9)
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_ablation(summary: pd.DataFrame, baseline: str = "baseline", path: Path | None = None,
                  title: str = "Ablation: one change at a time from the baseline") -> plt.Figure:
    """Dot plot of mean validation and test macro AUC per configuration, with seed min-max whiskers.

    `summary` needs columns config, validation_mean/min/max, test_mean/min/max, sorted top to bottom.
    """
    apply_style()
    figure, axis = plt.subplots(figsize=(9, 0.42 * len(summary) + 1.4))
    rows = np.arange(len(summary))[::-1]
    for prefix, label, color, offset in [("validation", "Validation", SERIES[0], 0.14),
                                         ("test", "Test", SERIES[1], -0.14)]:
        y = rows + offset
        axis.hlines(y, summary[f"{prefix}_min"], summary[f"{prefix}_max"], color=color, linewidth=2, alpha=0.45)
        axis.plot(summary[f"{prefix}_mean"], y, "o", color=color, markersize=8, label=label,
                  markeredgecolor=SURFACE, markeredgewidth=2)
    baseline_row = summary.loc[summary["config"] == baseline].iloc[0]
    axis.axvline(baseline_row["validation_mean"], color=REFERENCE, linestyle="--", linewidth=1)
    axis.set_yticks(rows)
    axis.set_yticklabels(summary["config"])
    for tick in axis.get_yticklabels():
        if tick.get_text() == baseline:
            tick.set_fontweight("bold")
            tick.set_color(TEXT_PRIMARY)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Macro AUC (dot = mean of 3 seeds, line = min to max)")
    axis.set_title(title)
    axis.legend(loc="upper left")
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_run_comparison(results: pd.DataFrame, title: str, path: Path | None = None) -> plt.Figure:
    """One row per configuration (one seed each): train AUC at the kept epoch, validation AUC, and test AUC.

    `results` needs columns label, train_auc, validation_auc, test_auc, in display order top to bottom.
    The distance between the train and validation dots is the overfitting gap.
    """
    apply_style()
    figure, axis = plt.subplots(figsize=(9, 0.62 * len(results) + 1.5))
    rows = np.arange(len(results))[::-1]
    for column, label, color, offset in [("train_auc", "Train", SERIES[2], 0.2),
                                         ("validation_auc", "Validation", SERIES[0], 0.0),
                                         ("test_auc", "Test", SERIES[1], -0.2)]:
        axis.plot(results[column], rows + offset, "o", color=color, markersize=8, label=label,
                  markeredgecolor=SURFACE, markeredgewidth=2)
    for row, (_, result) in zip(rows, results.iterrows()):
        axis.hlines(row + 0.1, result["validation_auc"], result["train_auc"], color=GRID, linewidth=2, zorder=0)
    axis.set_yticks(rows)
    axis.set_yticklabels(results["label"])
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("Macro AUC (one run each, seed 42)")
    axis.set_title(title)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_augmentation_examples(image, transforms: dict, draws: int = 4, seed: int = 0,
                               mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                               path: Path | None = None) -> plt.Figure:
    """One row per augmentation level, `draws` random versions of the same uint8 image (3 x H x W tensor)."""
    import torch

    apply_style()
    torch.manual_seed(seed)
    figure, axes = plt.subplots(len(transforms), draws, figsize=(1.9 * draws, 1.95 * len(transforms)))
    mean_array = np.array(mean).reshape(3, 1, 1)
    std_array = np.array(std).reshape(3, 1, 1)
    for row, (level, transform) in enumerate(transforms.items()):
        for column in range(draws):
            normalized = transform(image).numpy()
            pixels = np.clip(normalized * std_array + mean_array, 0, 1).transpose(1, 2, 0)
            axis = axes[row, column]
            axis.imshow(pixels)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
            for spine in axis.spines.values():
                spine.set_visible(False)
            if column == 0:
                axis.set_ylabel(level, rotation=0, ha="right", va="center", color=TEXT_PRIMARY, fontsize=10)
    figure.suptitle("Augmentation levels: random versions of one training image", x=0.01, ha="left",
                    fontsize=12, fontweight="bold", color=TEXT_PRIMARY)
    figure.tight_layout()
    save(figure, path)
    return figure


# ---------------------------------------------------------------- simplified charts (one measure per chart)

TRAIN_COLOR, VALIDATION_COLOR, TEST_COLOR = SERIES[0], SERIES[1], SERIES[2]


def _row_axis(count: int, width: float = 8.5) -> tuple[plt.Figure, plt.Axes]:
    apply_style()
    figure, axis = plt.subplots(figsize=(width, 0.48 * count + 1.3))
    axis.grid(axis="y", visible=False)
    return figure, axis


def _label_rows(axis: plt.Axes, rows: np.ndarray, labels: list[str], highlight: str | None) -> None:
    axis.set_yticks(rows)
    axis.set_yticklabels(labels)
    for tick in axis.get_yticklabels():
        if highlight is not None and (tick.get_text() == highlight if highlight in labels
                                      else tick.get_text().startswith(highlight)):
            tick.set_fontweight("bold")
            tick.set_color(TEXT_PRIMARY)


def plot_metric_dots(table: pd.DataFrame, value: str, label: str, title: str, xlabel: str,
                     highlight: str | None = None, low: str | None = None, high: str | None = None,
                     color: str = TEST_COLOR, path: Path | None = None) -> plt.Figure:
    """One dot per row for a single measure, best at the top, value printed beside each dot.

    `low` / `high` are optional columns for a range line (for example min and max over seeds).
    `highlight` names the row to emphasize; a dashed line marks its value.
    """
    table = table.sort_values(value, ascending=False).reset_index(drop=True)
    figure, axis = _row_axis(len(table))
    rows = np.arange(len(table))[::-1]
    if low is not None and high is not None:
        axis.hlines(rows, table[low], table[high], color=color, linewidth=2, alpha=0.35)
    axis.plot(table[value], rows, "o", color=color, markersize=9, markeredgecolor=SURFACE, markeredgewidth=2)
    right = table[high] if high is not None else table[value]
    for row, text_x, number in zip(rows, right, table[value]):
        axis.annotate(f"{number:.3f}", (text_x, row), xytext=(8, 0), textcoords="offset points",
                      va="center", color=TEXT_PRIMARY, fontsize=9)
    highlighted = table[label].eq(highlight)
    if highlight is not None and not highlighted.any():
        highlighted = table[label].str.startswith(highlight)
    if highlighted.any():
        axis.axvline(table.loc[highlighted, value].iloc[0], color=REFERENCE,
                     linestyle="--", linewidth=1)
    _label_rows(axis, rows, table[label].tolist(), highlight)
    span = right.max() - (table[low].min() if low is not None else table[value].min())
    axis.set_xlim(right=right.max() + 0.12 * max(span, 0.02))
    axis.set_xlabel(xlabel)
    axis.set_title(title)
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_overfitting(table: pd.DataFrame, label: str, title: str, train: str = "train_auc",
                     validation: str = "validation_auc", highlight: str | None = None,
                     path: Path | None = None) -> plt.Figure:
    """Train vs. validation AUC per row. The grey line between them is the memorization gap."""
    table = table.assign(_gap=table[train] - table[validation]).sort_values("_gap").reset_index(drop=True)
    figure, axis = _row_axis(len(table))
    rows = np.arange(len(table))[::-1]
    axis.hlines(rows, table[validation], table[train], color=GRID, linewidth=3, zorder=0)
    axis.plot(table[train], rows, "o", color=TRAIN_COLOR, markersize=9, label="Train",
              markeredgecolor=SURFACE, markeredgewidth=2)
    axis.plot(table[validation], rows, "o", color=VALIDATION_COLOR, markersize=9, label="Validation",
              markeredgecolor=SURFACE, markeredgewidth=2)
    for row, x, gap in zip(rows, table[train], table["_gap"]):
        axis.annotate(f"gap {gap:.3f}", (x, row), xytext=(10, 0), textcoords="offset points",
                      va="center", color=TEXT_SECONDARY, fontsize=9)
    _label_rows(axis, rows, table[label].tolist(), highlight)
    axis.set_xlim(right=table[train].max() + 0.06)
    axis.set_xlabel("Macro AUC  (smallest gap at the top)")
    axis.set_title(title)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_auc_curves(history: pd.DataFrame, best_epoch: int, title: str, path: Path | None = None) -> plt.Figure:
    """Macro AUC per epoch: train (if tracked) and validation, with the kept epoch marked."""
    apply_style()
    figure, axis = plt.subplots(figsize=(7.5, 3.9))
    best = history.loc[history["epoch"] == best_epoch].iloc[0]
    series = [("validation_macro_auc", "Validation", VALIDATION_COLOR)]
    if "train_macro_auc" in history:
        series.insert(0, ("train_macro_auc", "Train", TRAIN_COLOR))
    for column, name, color in series:
        axis.plot(history["epoch"], history[column], color=color, label=name)
        axis.annotate(name, (history["epoch"].iloc[-1], history[column].iloc[-1]), xytext=(6, 0),
                      textcoords="offset points", va="center", color=TEXT_PRIMARY, fontsize=9)
    axis.axvline(best_epoch, color=REFERENCE, linestyle="--", linewidth=1)
    axis.plot(best_epoch, best["validation_macro_auc"], "o", color=VALIDATION_COLOR, markersize=8,
              markeredgecolor=SURFACE, markeredgewidth=2)
    axis.annotate(f"kept: epoch {best_epoch}\nvalidation {best['validation_macro_auc']:.3f}",
                  (best_epoch, best["validation_macro_auc"]), xytext=(8, -60), textcoords="offset points",
                  ha="left", color=TEXT_PRIMARY, fontsize=9,
                  arrowprops={"arrowstyle": "-", "color": REFERENCE, "linewidth": 0.8})
    axis.set_xlim(right=history["epoch"].max() * 1.13)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Macro AUC")
    axis.set_title(title)
    axis.legend(loc="upper left")
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_loss_curves(history: pd.DataFrame, best_epoch: int, title: str, path: Path | None = None) -> plt.Figure:
    apply_style()
    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    for column, name, color in [("train_loss", "Train", TRAIN_COLOR), ("validation_loss", "Validation", VALIDATION_COLOR)]:
        axis.plot(history["epoch"], history[column], color=color, label=name)
        axis.annotate(name, (history["epoch"].iloc[-1], history[column].iloc[-1]), xytext=(6, 0),
                      textcoords="offset points", va="center", color=TEXT_PRIMARY, fontsize=9)
    axis.axvline(best_epoch, color=REFERENCE, linestyle="--", linewidth=1)
    axis.set_xlim(right=history["epoch"].max() * 1.13)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.set_title(title)
    axis.legend(loc="upper left")
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_cv_folds(folds: pd.DataFrame, title: str, value: str = "test_auc", label: str = "config",
                  highlight: str | None = None, path: Path | None = None) -> plt.Figure:
    """Cross-validation: one row per model, a small dot per fold and a large dot for the mean."""
    summary = folds.groupby(label)[value].agg(["mean", "std"]).sort_values("mean", ascending=False)
    figure, axis = _row_axis(len(summary))
    rows = np.arange(len(summary))[::-1]
    for row, (name, stats) in zip(rows, summary.iterrows()):
        values = folds.loc[folds[label] == name, value]
        axis.plot(values, np.full(len(values), row), "o", color=TEST_COLOR, markersize=6, alpha=0.45)
        axis.plot(stats["mean"], row, "o", color=TEST_COLOR, markersize=12, markeredgecolor=SURFACE,
                  markeredgewidth=2)
        axis.annotate(f"{stats['mean']:.3f} ± {stats['std']:.3f}", (values.max(), row), xytext=(10, 0),
                      textcoords="offset points", va="center", color=TEXT_PRIMARY, fontsize=9)
    _label_rows(axis, rows, summary.index.tolist(), highlight)
    axis.set_xlim(right=folds[value].max() + 0.06)
    axis.set_xlabel("Test macro AUC  (small dots = the 5 folds, large dot = mean ± standard deviation)")
    axis.set_title(title)
    figure.tight_layout()
    save(figure, path)
    return figure

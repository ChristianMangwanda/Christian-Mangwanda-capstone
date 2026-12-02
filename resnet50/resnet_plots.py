"""Extra charts for the ResNet50 notebooks; everything else comes from baseline_cnn/plots.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator

import resnet_lib  # noqa: F401  (puts baseline_cnn on the import path)
from plots import (REFERENCE, SURFACE, TEST_COLOR, TEXT_PRIMARY, TEXT_SECONDARY, TRAIN_COLOR, VALIDATION_COLOR,
                   _row_axis, apply_style, save)


def plot_class_comparison(table: pd.DataFrame, model: str, reference: str, title: str,
                          path: Path | None = None) -> plt.Figure:
    """Test AUC per class (rows) for two models: `model` in green, `reference` in grey."""
    figure, axis = _row_axis(len(table))
    rows = np.arange(len(table))[::-1]
    axis.hlines(rows, table[[model, reference]].min(axis=1), table[[model, reference]].max(axis=1),
                color="#e4e3df", linewidth=3, zorder=0)
    axis.plot(table[reference], rows, "o", color=REFERENCE, markersize=9, label=reference,
              markeredgecolor=SURFACE, markeredgewidth=2)
    axis.plot(table[model], rows, "o", color=TEST_COLOR, markersize=9, label=model,
              markeredgecolor=SURFACE, markeredgewidth=2)
    for row, a, b in zip(rows, table[model], table[reference]):
        axis.annotate(f"{a:.3f} vs {b:.3f}", (max(a, b), row), xytext=(10, 0), textcoords="offset points",
                      va="center", color=TEXT_PRIMARY, fontsize=9)
    axis.set_yticks(rows)
    axis.set_yticklabels(table.index.tolist())
    axis.set_xlim(right=table[[model, reference]].to_numpy().max() + 0.07)
    axis.set_xlabel("Test AUC, mean over the 5 folds")
    axis.set_title(title)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_mean_curves(histories: list[pd.DataFrame], kind: str, title: str, path: Path | None = None) -> plt.Figure:
    """Mean over folds per epoch. Only epochs that every fold reached are drawn. kind: 'auc' or 'loss'."""
    apply_style()
    last = min(int(history["epoch"].max()) for history in histories)
    stacked = pd.concat([history[history["epoch"] <= last] for history in histories])
    mean = stacked.groupby("epoch").mean(numeric_only=True).reset_index()
    columns = ({"auc": [("train_macro_auc", "Train"), ("validation_macro_auc", "Validation")],
                "loss": [("train_loss", "Train"), ("validation_loss", "Validation")]})[kind]
    figure, axis = plt.subplots(figsize=(7.5, 3.8))
    for (column, name), color in zip(columns, (TRAIN_COLOR, VALIDATION_COLOR)):
        axis.plot(mean["epoch"], mean[column], color=color, label=name)
        axis.annotate(name, (mean["epoch"].iloc[-1], mean[column].iloc[-1]), xytext=(6, 0),
                      textcoords="offset points", va="center", color=TEXT_PRIMARY, fontsize=9)
    axis.set_xlim(right=last * 1.13)
    axis.xaxis.set_major_locator(MaxNLocator(integer=True))
    axis.set_xlabel(f"Epoch  (mean of {len(histories)} folds; drawn up to epoch {last}, the shortest run)")
    axis.set_ylabel("Macro AUC" if kind == "auc" else "Loss")
    axis.xaxis.label.set_color(TEXT_SECONDARY)
    axis.set_title(title)
    axis.legend(loc="upper left")
    figure.tight_layout()
    save(figure, path)
    return figure



def plot_progress(points: list[tuple[str, float, bool]], title: str, ylabel: str, reference: tuple[float, str],
                  path: Path | None = None) -> plt.Figure:
    """One dot per milestone, left to right in time order. points: (label, value, is_resnet).

    CNN milestones are grey and ResNet50 milestones green; a dashed line marks `reference` (value, label).
    """
    apply_style()
    figure, axis = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(points))
    values = [value for _, value, _ in points]
    axis.plot(x, values, color="#c9c8c3", linewidth=2, zorder=1)
    for xi, (_, value, is_resnet) in zip(x, points):
        axis.plot(xi, value, "o", markersize=14, color=TEST_COLOR if is_resnet else REFERENCE,
                  markeredgecolor=SURFACE, markeredgewidth=2, zorder=2)
        axis.annotate(f"{value:.3f}", (xi, value), xytext=(0, 14), textcoords="offset points", ha="center",
                      fontsize=11, fontweight="bold", color=TEXT_PRIMARY)
    axis.axhline(reference[0], color=REFERENCE, linestyle="--", linewidth=1)
    axis.text(len(x) - 0.5, reference[0], reference[1] + " ", color=TEXT_SECONDARY, fontsize=9, ha="right", va="top")
    axis.set_xticks(x, [label for label, _, _ in points])
    axis.set_xlim(-0.5, len(x) - 0.5)
    span = max(values) - min(values)
    axis.set_ylim(min(values) - 0.35 * span, max(values) + 0.3 * span)
    axis.set_ylabel(ylabel)
    axis.yaxis.label.set_color(TEXT_SECONDARY)
    axis.set_title(title)
    figure.tight_layout()
    save(figure, path)
    return figure


def plot_scoreboard(table: pd.DataFrame, lines: list[tuple[float, str, str, str]], title: str, xlabel: str,
                    path: Path | None = None) -> plt.Figure:
    """Every version in time order, grouped by step. Filled green = chosen at that step, hollow grey = not chosen.

    table: columns step, label, value, chosen (rows in display order). lines: (value, label, color, linestyle).
    """
    apply_style()
    positions, y, headers = [], 0.0, []
    for step, group in table.groupby("step", sort=False):
        headers.append((step, y - 0.75))
        positions += [y + index for index in range(len(group))]
        y += len(group) + 0.8
    positions = np.array(positions)
    figure, axis = plt.subplots(figsize=(9.5, 0.42 * len(table) + 0.3 * len(headers) + 1.6))
    axis.grid(axis="y", visible=False)
    low = table["value"].min() - 0.017
    for value, label, color, style in lines:
        axis.axvline(value, color=color, linestyle=style, linewidth=1.2)
        axis.text(value, -1.6, f" {label} ", color=color, fontsize=9,
                  ha="left" if value >= table["value"].median() else "right")
    for position, (_, row) in zip(positions, table.iterrows()):
        chosen = bool(row["chosen"])
        axis.plot(row["value"], position, "o", markersize=11, markeredgewidth=2,
                  markerfacecolor=TEST_COLOR if chosen else SURFACE, markeredgecolor=TEST_COLOR if chosen else REFERENCE)
        axis.annotate(f"{row['value']:.3f}", (row["value"], position), xytext=(10, 0), textcoords="offset points",
                      va="center", fontsize=9, color=TEXT_PRIMARY if chosen else TEXT_SECONDARY,
                      fontweight="bold" if chosen else "normal")
    for step, position in headers:
        axis.text(low + 0.0005, position, step, fontsize=10, fontweight="bold", color=TEXT_PRIMARY)
    axis.set_yticks(positions, table["label"])
    axis.set_xlim(low, table["value"].max() + 0.011)
    axis.set_ylim(positions.max() + 0.8, -2.0)
    axis.set_xlabel(xlabel)
    axis.xaxis.label.set_color(TEXT_SECONDARY)
    axis.set_title(title)
    figure.tight_layout()
    save(figure, path)
    return figure

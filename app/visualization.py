"""Matplotlib visualization charts for Lab B (Image Damage Lab)."""

from __future__ import annotations

from collections.abc import Sequence
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from evaluation_metrics import TransformationMetrics
from experiment_runner import SamplePreview
from image_transformations import TRANSFORMATION_SPECS


def _shorten_labels(labels: Sequence[str]) -> list[str]:
    """Wrap long transformation names slightly so x-axis labels stay readable."""
    return [label.replace(" / ", "\n/ ").replace(" & ", "\n& ") for label in labels]


def plot_accuracy_comparison(summary_df: pd.DataFrame) -> Figure:
    """Plot Accuracy and Balanced Accuracy across Original and each transformation."""
    fig, ax = plt.subplots(figsize=(10, 4.8))

    labels = _shorten_labels(summary_df["transformation"].tolist())
    x = np.arange(len(labels))
    width = 0.36

    acc_vals = summary_df["accuracy_pct"].to_numpy(dtype=float)
    bal_vals = summary_df["balanced_accuracy_pct"].to_numpy(dtype=float)

    bars1 = ax.bar(
        x - width / 2,
        acc_vals,
        width=width,
        label="Accuracy (%)",
        color="#2563eb",
        edgecolor="#1e3a8a",
    )
    bars2 = ax.bar(
        x + width / 2,
        bal_vals,
        width=width,
        label="Balanced Accuracy (%)",
        color="#10b981",
        edgecolor="#065f46",
    )

    if len(acc_vals) > 0:
        ax.axhline(
            acc_vals[0],
            color="#f59e0b",
            linestyle="--",
            linewidth=1.4,
            label=f"Baseline Accuracy ({acc_vals[0]:.1f}%)",
        )

    for bar in list(bars1) + list(bars2):
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    ax.set_title("Model Accuracy: Original vs. Image Transformations", fontweight="bold")
    ax.set_xlabel("Condition / Transformation")
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_accuracy_drop(summary_df: pd.DataFrame) -> Figure:
    """Plot accuracy drop (percentage points) relative to the Original baseline."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))

    damaged_df = summary_df[summary_df["transformation_key"] != "original"]
    if damaged_df.empty:
        damaged_df = summary_df

    labels = _shorten_labels(damaged_df["transformation"].tolist())
    drops = damaged_df["accuracy_drop_pct"].to_numpy(dtype=float)
    colors = ["#dc2626" if val > 0 else "#059669" for val in drops]

    x = np.arange(len(labels))
    bars = ax.bar(x, drops, color=colors, edgecolor="#1f2937", width=0.55)
    ax.axhline(0.0, color="#374151", linewidth=1.1, label="No Accuracy Change (0.0 pp)")

    for bar, val in zip(bars, drops):
        offset = 4 if val >= 0 else -12
        ax.annotate(
            f"{val:+.1f} pp",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=8.5,
        )

    min_val = min(0.0, float(np.min(drops)) - 5.0) if len(drops) else -5.0
    max_val = max(5.0, float(np.max(drops)) + 8.0) if len(drops) else 10.0
    ax.set_ylim(min_val, max_val)

    ax.set_title("Accuracy Drop Compared to Original Baseline", fontweight="bold")
    ax.set_xlabel("Transformation")
    ax.set_ylabel("Accuracy Drop (percentage points)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_confidence_comparison(summary_df: pd.DataFrame) -> Figure:
    """Plot average predicted-class confidence across Original and transformations."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))

    labels = _shorten_labels(summary_df["transformation"].tolist())
    confs = summary_df["avg_confidence_pct"].to_numpy(dtype=float)
    x = np.arange(len(labels))

    colors = [
        "#6366f1" if key == "original" else "#0ea5e9"
        for key in summary_df["transformation_key"]
    ]
    bars = ax.bar(
        x,
        confs,
        color=colors,
        edgecolor="#0f172a",
        width=0.55,
        label="Avg. Predicted Confidence (%)",
    )

    if len(confs) > 0:
        ax.axhline(
            confs[0],
            color="#f59e0b",
            linestyle="--",
            linewidth=1.4,
            label=f"Baseline Confidence ({confs[0]:.1f}%)",
        )

    for bar, val in zip(bars, confs):
        ax.annotate(
            f"{val:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    ax.set_title("Average Model Confidence by Transformation", fontweight="bold")
    ax.set_xlabel("Condition / Transformation")
    ax.set_ylabel("Average Confidence (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_flip_rate(summary_df: pd.DataFrame) -> Figure:
    """Plot percentage of images whose predicted class flipped relative to Original."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))

    damaged_df = summary_df[summary_df["transformation_key"] != "original"]
    if damaged_df.empty:
        damaged_df = summary_df

    labels = _shorten_labels(damaged_df["transformation"].tolist())
    flips = damaged_df["prediction_flip_rate_pct"].to_numpy(dtype=float)
    x = np.arange(len(labels))

    bars = ax.bar(
        x,
        flips,
        color="#f97316",
        edgecolor="#7c2d12",
        width=0.55,
        label="Prediction Flip Rate (%)",
    )

    for bar, val in zip(bars, flips):
        ax.annotate(
            f"{val:.1f}%",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    max_val = max(10.0, float(np.max(flips)) + 12.0) if len(flips) else 10.0
    ax.set_ylim(0, min(110.0, max_val))

    ax.set_title(
        "Prediction Flip Rate (Class Changes vs. Original Prediction)",
        fontweight="bold",
    )
    ax.set_xlabel("Transformation")
    ax.set_ylabel("Flip Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_confusion_matrices(
    summary_metrics: Sequence[TransformationMetrics],
) -> Figure:
    """Render a grid of 2x2 confusion matrices (REAL vs FAKE) for each condition."""
    count = len(summary_metrics)
    cols = min(3, max(1, count))
    rows = math.ceil(count / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(4.3 * cols, 3.8 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    class_names = ["REAL", "FAKE"]
    max_cell = max(
        max(max(row) for row in metric.confusion_matrix)
        for metric in summary_metrics
    )
    vmax = max(1, max_cell)

    for idx, metric in enumerate(summary_metrics):
        ax = axes_flat[idx]
        cm = np.asarray(metric.confusion_matrix, dtype=int)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)

        ax.set_title(
            f"{metric.transformation_label}\n(Acc: {metric.accuracy * 100:.1f}%)",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

        threshold = vmax * 0.5
        for r in range(2):
            for c in range(2):
                val = int(cm[r, c])
                text_color = "white" if val > threshold else "#0f172a"
                ax.text(
                    c,
                    r,
                    str(val),
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=12,
                    fontweight="bold",
                )

    for unused_idx in range(count, len(axes_flat)):
        axes_flat[unused_idx].axis("off")

    fig.suptitle(
        "Confusion Matrices Across Baseline & Image Damage Conditions",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig


def plot_transformation_gallery(preview: SamplePreview) -> Figure:
    """Display one evaluation image beside all its transformed versions and predictions."""
    keys = list(preview.images_by_transform.keys())
    count = len(keys)
    cols = min(4, max(1, count))
    rows = math.ceil(count / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.8 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, key in enumerate(keys):
        ax = axes_flat[idx]
        img: Image.Image = preview.images_by_transform[key]
        pred = preview.predictions_by_transform.get(key)
        label = TRANSFORMATION_SPECS[key].label

        ax.imshow(img)
        if pred is not None:
            status = "OK" if pred.predicted_label == preview.sample.true_label else "ERR"
            title = (
                f"{label}\n"
                f"Pred: {pred.predicted_label} ({pred.confidence_pct:.1f}%) [{status}]\n"
                f"{img.width}x{img.height}"
            )
        else:
            title = f"{label}\n{img.width}x{img.height}"

        ax.set_title(title, fontsize=9)
        ax.axis("off")

    for unused_idx in range(count, len(axes_flat)):
        axes_flat[unused_idx].axis("off")

    fig.suptitle(
        f"Visual Comparison — {preview.sample.image_id} "
        f"(Ground Truth: {preview.sample.true_label})",
        fontsize=12,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    return fig

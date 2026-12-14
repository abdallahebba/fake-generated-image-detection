"""Unit and integration tests for dataset loading, metrics, charts, and runner."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
from PIL import Image

from dataset_loader import inspect_dataset_directory, load_labeled_dataset
from evaluation_metrics import compute_transformation_metrics
from experiment_runner import run_experiment
from visualization import (
    plot_accuracy_comparison,
    plot_accuracy_drop,
    plot_confidence_comparison,
    plot_confusion_matrices,
    plot_flip_rate,
    plot_transformation_gallery,
)


class _DummyKerasModel:
    """Deterministic mock Keras model outputting P(FAKE) from mean green-red contrast."""

    def __init__(self, bias: float = 0.0) -> None:
        self.bias = bias

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        # Input batch is (N, 224, 224, 3) scaled to [0, 1]
        # Bright/reddish images get high P(FAKE), bluish/cool images get low P(FAKE)
        red_mean = float(batch[0, :, :, 0].mean())
        blue_mean = float(batch[0, :, :, 2].mean())
        prob_fake = np.clip(0.5 + (red_mean - blue_mean) + self.bias, 0.01, 0.99)
        return np.array([[prob_fake]], dtype=np.float32)


def _create_synthetic_dataset(root: Path, count_per_class: int = 4) -> Path:
    real_dir = root / "Real"
    fake_dir = root / "Fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    for i in range(count_per_class):
        # REAL -> predominantly blue
        real_arr = np.zeros((64, 64, 3), dtype=np.uint8)
        real_arr[:, :, 2] = 200
        real_arr[:, :, 0] = 30 + i * 5
        Image.fromarray(real_arr, mode="RGB").save(real_dir / f"real_{i}.png")

        # FAKE -> predominantly red
        fake_arr = np.zeros((64, 64, 3), dtype=np.uint8)
        fake_arr[:, :, 0] = 210
        fake_arr[:, :, 2] = 30 + i * 5
        Image.fromarray(fake_arr, mode="RGB").save(fake_dir / f"fake_{i}.png")

    # Add one corrupted file and one unsupported file to test graceful handling
    (real_dir / "broken.jpg").write_bytes(b"corrupt")
    (fake_dir / "readme.txt").write_text("ignore", encoding="utf-8")
    return root


def test_dataset_loader_preserves_labels_and_skips_invalid_files(tmp_path: Path):
    ds_dir = _create_synthetic_dataset(tmp_path / "eval_set", count_per_class=4)

    info = inspect_dataset_directory(ds_dir)
    assert info["counts"] == {"REAL": 5, "FAKE": 4}
    assert info["unsupported_count"] == 1

    loaded = load_labeled_dataset(ds_dir, max_samples=6, seed=42, validate_images=True)
    assert len(loaded.samples) == 6
    assert loaded.evaluated_counts == {"REAL": 3, "FAKE": 3}
    assert any("readme.txt" in item for item in loaded.skipped_invalid_files)

    # Confirm deterministic sampling yields identical order and labels
    loaded_again = load_labeled_dataset(ds_dir, max_samples=6, seed=42, validate_images=True)
    assert [s.image_id for s in loaded.samples] == [
        s.image_id for s in loaded_again.samples
    ]


def test_dataset_loader_missing_or_empty_raises(tmp_path: Path):
    empty_dir = tmp_path / "missing_classes"
    empty_dir.mkdir()
    with pytest.raises(ValueError):
        load_labeled_dataset(empty_dir)

    with pytest.raises(FileNotFoundError):
        load_labeled_dataset(tmp_path / "does_not_exist")


def test_evaluation_metrics_calculations_and_edge_cases():
    y_true = [0, 0, 1, 1]
    base_pred = [0, 0, 1, 1]
    damaged_pred = [0, 1, 1, 0]  # 2 of 4 flipped, accuracy = 0.5
    confs = [0.9, 0.7, 0.8, 0.6]
    times = [0.01, 0.02, 0.01, 0.02]

    m = compute_transformation_metrics(
        transformation_key="gaussian_blur",
        transformation_label="Gaussian Blur",
        y_true=y_true,
        y_pred=damaged_pred,
        confidences=confs,
        inference_times_sec=times,
        baseline_pred=base_pred,
        baseline_accuracy=1.0,
    )

    assert m.accuracy == pytest.approx(0.5)
    assert m.balanced_accuracy == pytest.approx(0.5)
    assert m.precision == pytest.approx(0.5)
    assert m.recall == pytest.approx(0.5)
    assert m.f1_score == pytest.approx(0.5)
    assert m.confusion_matrix == [[1, 1], [1, 1]]
    assert m.prediction_flip_rate == pytest.approx(0.5)
    assert m.accuracy_drop == pytest.approx(0.5)
    assert m.avg_confidence == pytest.approx(0.75)

    # Empty set must raise ValueError rather than returning misleading zeros
    with pytest.raises(ValueError):
        compute_transformation_metrics("original", "Original", [], [], [], [])

    # Single-class edge case should warn cleanly without crashing
    single_cls = compute_transformation_metrics(
        "original", "Original", [0, 0], [0, 1], [0.8, 0.6], [0.01, 0.01]
    )
    assert single_cls.warnings


def test_end_to_end_experiment_runner_and_visualizations(tmp_path: Path):
    ds_dir = _create_synthetic_dataset(tmp_path / "eval_data", count_per_class=3)
    out_dir = tmp_path / "experiments"

    cnn = _DummyKerasModel(0.0)
    vgg = _DummyKerasModel(0.0)
    resnet = _DummyKerasModel(0.0)

    transforms = [
        ("gaussian_blur", {"kernel_size": 5, "sigma": 0.0}),
        ("jpeg_compression", {"quality": 20}),
        ("brightness", {"brightness_factor": 1.4}),
    ]

    progress_events: list[tuple[int, int]] = []
    result = run_experiment(
        dataset_dir=ds_dir,
        transform_configs=transforms,
        cnn=cnn,
        vgg=vgg,
        resnet=resnet,
        model_target="Weighted Ensemble",
        max_samples=6,
        seed=42,
        output_root=out_dir,
        save_sample_images=True,
        progress_callback=lambda done, total, _msg: progress_events.append((done, total)),
    )

    # Original baseline + 3 selected transforms = 4 conditions
    assert len(result.summary_metrics) == 4
    assert result.summary_metrics[0].transformation_key == "original"
    assert result.summary_metrics[0].accuracy == pytest.approx(1.0)
    assert len(result.predictions_df) == 6 * 4
    assert progress_events[-1] == (24, 24)

    # Verify structured files on disk
    assert result.output_dir is not None
    assert (result.output_dir / "summary.csv").exists()
    assert (result.output_dir / "predictions.csv").exists()
    assert (result.output_dir / "summary.json").exists()
    assert (result.output_dir / "samples").exists()

    json_report = json.loads((result.output_dir / "summary.json").read_text(encoding="utf-8"))
    assert json_report["experiment_id"] == result.experiment_id
    assert len(json_report["summary"]) == 4

    # Verify all visualization figures generate cleanly
    figs = [
        plot_accuracy_comparison(result.summary_df),
        plot_accuracy_drop(result.summary_df),
        plot_confidence_comparison(result.summary_df),
        plot_flip_rate(result.summary_df),
        plot_confusion_matrices(result.summary_metrics),
        plot_transformation_gallery(result.sample_previews[0]),
    ]
    for fig in figs:
        assert len(fig.axes) > 0
        plt.close(fig)

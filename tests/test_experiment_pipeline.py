"""Tests for Lab B single-image experiment pipeline, exports, UI, and real models."""

from __future__ import annotations

import csv
import json
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

from app.experiment_runner import (
    results_to_csv_bytes,
    results_to_json_bytes,
    run_single_image_experiment,
)
from app.model_service import (
    CNN_PATH,
    CNN_WEIGHT,
    RESNET_PATH,
    RESNET_WEIGHT,
    VGG_PATH,
    VGG_WEIGHT,
    load_keras_models,
    predict_raw,
    preprocess_image,
    result_from_probability,
)
from app.visualization import (
    build_comparison_table,
    build_confidence_chart,
    build_inference_time_chart,
    build_probability_chart,
)


class _DummyKerasModel:
    """Deterministic stub mimicking model.predict(x, verbose=0) -> [[prob]]."""

    def __init__(self, prob_fn) -> None:
        self._prob_fn = prob_fn

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        assert batch.shape == (1, 224, 224, 3)
        assert batch.dtype == np.float32
        assert 0.0 <= float(batch.min()) and float(batch.max()) <= 1.0
        return np.array([[self._prob_fn(batch)]], dtype=np.float32)


def _sample_image(value: int = 200) -> Image.Image:
    arr = np.full((128, 128, 3), value, dtype=np.uint8)
    arr[20:100, 20:100, 0] = 240
    arr[40:80, 40:80, 2] = 40
    return Image.fromarray(arr, mode="RGB")


def test_ensemble_weighting_and_confidence_mapping() -> None:
    cnn = _DummyKerasModel(lambda _: 0.2)
    vgg = _DummyKerasModel(lambda _: 0.6)
    resnet = _DummyKerasModel(lambda _: 0.8)

    img = _sample_image()
    cnn_p, vgg_p, resnet_p, ens_p = predict_raw(img, cnn, vgg, resnet)
    expected = CNN_WEIGHT * 0.2 + VGG_WEIGHT * 0.6 + RESNET_WEIGHT * 0.8

    assert cnn_p == pytest.approx(0.2)
    assert vgg_p == pytest.approx(0.6)
    assert resnet_p == pytest.approx(0.8)
    assert ens_p == pytest.approx(expected)

    label, conf = result_from_probability(ens_p)
    assert label == "FAKE"
    assert conf == pytest.approx(expected * 100.0)

    real_label, real_conf = result_from_probability(0.25)
    assert real_label == "REAL"
    assert real_conf == pytest.approx(75.0)


def test_experiment_runner_flip_detection_charts_and_exports() -> None:
    # Return FAKE when mean pixel brightness is high (>0.55), REAL when darkened
    model = _DummyKerasModel(lambda batch: 0.85 if float(batch.mean()) > 0.55 else 0.15)
    models = (model, model, model)

    img = _sample_image(value=210)
    progress_calls: list[tuple[int, int, str]] = []

    result = run_single_image_experiment(
        original_image=img,
        image_name="sample_test.png",
        selected_transformations=[
            ("gaussian_blur", {"kernel_size": 5}),
            ("brightness", {"brightness_factor": 0.4}),
        ],
        models=models,
        ground_truth_label="FAKE",
        progress_callback=lambda step, total, lbl: progress_calls.append((step, total, lbl)),
    )

    assert len(progress_calls) == 3
    assert result.total_variants_tested == 3
    assert result.baseline_predicted_class == "FAKE"
    assert result.baseline_confidence_pct == pytest.approx(85.0)
    assert result.prediction_flips_count == 1

    orig_rec, blur_rec, dark_rec = result.records
    assert orig_rec.prediction_changed is False
    assert orig_rec.is_correct is True
    assert blur_rec.predicted_class == "FAKE"
    assert blur_rec.prediction_changed is False
    assert dark_rec.predicted_class == "REAL"
    assert dark_rec.prediction_changed is True
    assert dark_rec.is_correct is False
    assert pytest.approx(dark_rec.real_probability + dark_rec.fake_probability) == 1.0

    # Verify table & charts build cleanly
    table_df = build_comparison_table(result)
    assert len(table_df) == 3
    assert "Matches Reference" in table_df.columns
    assert build_confidence_chart(result).to_dict()
    assert build_probability_chart(result).to_dict()
    assert build_inference_time_chart(result).to_dict()

    # Verify CSV export
    csv_text = results_to_csv_bytes(result).decode("utf-8")
    csv_rows = list(csv.DictReader(StringIO(csv_text)))
    assert len(csv_rows) == 3
    assert csv_rows[0]["image_name"] == "sample_test.png"
    assert csv_rows[2]["prediction_changed"] == "True"

    # Verify JSON export & absence of dataset metrics
    payload = json.loads(results_to_json_bytes(result).decode("utf-8"))
    assert payload["experiment_type"] == "single_image_damage_lab"
    assert payload["summary"]["prediction_flips_count"] == 1
    assert len(payload["results"]) == 3
    serialized_str = json.dumps(payload).lower()
    for forbidden in ("confusion_matrix", "f1_score", "balanced_accuracy"):
        assert forbidden not in serialized_str


def test_end_to_end_with_existing_trained_models() -> None:
    """Run actual inference on one image + all 8 transformations with saved Keras models."""
    if not (CNN_PATH.exists() and VGG_PATH.exists() and RESNET_PATH.exists()):
        pytest.skip("Pre-trained .keras models not found in models/ directory.")

    models = load_keras_models(CNN_PATH, VGG_PATH, RESNET_PATH)
    sample = _sample_image(value=140)

    preprocessed = preprocess_image(sample)
    assert preprocessed.shape == (1, 224, 224, 3)

    selections: list[tuple[str, dict[str, Any]]] = [
        ("gaussian_blur", {"kernel_size": 5}),
        ("median_blur", {"kernel_size": 5}),
        ("gaussian_noise", {"noise_intensity": 20.0, "seed": 42}),
        ("jpeg_compression", {"quality": 25}),
        ("downscale", {"scale": 0.25}),
        ("brightness", {"brightness_factor": 1.3}),
        ("center_crop", {"crop_percent": 70.0}),
    ]

    experiment = run_single_image_experiment(
        original_image=sample,
        image_name="end_to_end_probe.png",
        selected_transformations=selections,
        models=models,
    )

    assert experiment.total_variants_tested == 8
    for rec in experiment.records:
        assert rec.predicted_class in {"REAL", "FAKE"}
        assert 0.0 <= rec.real_probability <= 1.0
        assert 0.0 <= rec.fake_probability <= 1.0
        assert rec.real_probability + rec.fake_probability == pytest.approx(1.0, abs=1e-5)
        assert 50.0 <= rec.confidence_pct <= 100.0
        assert rec.inference_time_ms > 0.0


def test_streamlit_app_renders_both_sections() -> None:
    """Verify app/app.py loads and renders AI Image Detector and Image Damage Lab."""
    from streamlit.testing.v1 import AppTest

    if not (CNN_PATH.exists() and VGG_PATH.exists() and RESNET_PATH.exists()):
        pytest.skip("Pre-trained .keras models not found in models/ directory.")

    app_path = Path(__file__).resolve().parent.parent / "app" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=60)
    at.run()

    assert not at.exception
    tab_labels = [tab.label for tab in at.tabs]
    assert any("AI Image Detector" in lbl for lbl in tab_labels)
    assert any("Image Damage Lab" in lbl for lbl in tab_labels)
    header_values = [h.value for h in at.header]
    assert "Image Damage Lab" in header_values

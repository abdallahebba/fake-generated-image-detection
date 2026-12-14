"""Single-image damage experiment runner for Lab B.

Evaluates the original uploaded image alongside selected OpenCV-transformed
versions using the existing three-model ensemble and records per-variant
predictions, probabilities, confidence shifts, flip status, and inference times.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable

import pandas as pd
from PIL import Image

from app.image_transformations import TransformedImage, generate_transformed_images
from app.model_service import PredictionBreakdown, predict_detailed

VALID_GROUND_TRUTH_LABELS = ("REAL", "FAKE")


@dataclass(frozen=True)
class VariantPredictionRecord:
    """Prediction and timing record for the baseline or one transformed image."""

    transformation_key: str
    transformation_name: str
    variant_label: str
    parameters: str
    predicted_class: str
    real_probability: float
    fake_probability: float
    real_prob_pct: float
    fake_prob_pct: float
    confidence_pct: float
    confidence_delta_pct: float
    fake_prob_delta_pct: float
    prediction_changed: bool
    inference_time_s: float
    inference_time_ms: float
    cnn_fake_prob: float
    vgg_fake_prob: float
    resnet_fake_prob: float
    is_correct: bool | None
    image: Image.Image

    def to_serializable_dict(self) -> dict[str, Any]:
        """Return a JSON/CSV-safe dictionary without image pixel data."""
        return {
            "transformation_key": self.transformation_key,
            "transformation_name": self.transformation_name,
            "variant_label": self.variant_label,
            "parameters": self.parameters,
            "predicted_class": self.predicted_class,
            "real_probability": round(self.real_probability, 6),
            "fake_probability": round(self.fake_probability, 6),
            "real_prob_pct": round(self.real_prob_pct, 2),
            "fake_prob_pct": round(self.fake_prob_pct, 2),
            "confidence_pct": round(self.confidence_pct, 2),
            "confidence_delta_pct": round(self.confidence_delta_pct, 2),
            "fake_prob_delta_pct": round(self.fake_prob_delta_pct, 2),
            "prediction_changed": self.prediction_changed,
            "inference_time_s": round(self.inference_time_s, 6),
            "inference_time_ms": round(self.inference_time_ms, 2),
            "cnn_fake_prob": round(self.cnn_fake_prob, 6),
            "vgg_fake_prob": round(self.vgg_fake_prob, 6),
            "resnet_fake_prob": round(self.resnet_fake_prob, 6),
            "is_correct": self.is_correct,
        }


@dataclass(frozen=True)
class DamageExperimentResult:
    """Complete result of a single-image damage experiment."""

    image_name: str
    image_width: int
    image_height: int
    ground_truth_label: str | None
    timestamp_utc: str
    baseline_predicted_class: str
    baseline_confidence_pct: float
    baseline_real_probability: float
    baseline_fake_probability: float
    records: list[VariantPredictionRecord]

    @property
    def total_variants_tested(self) -> int:
        return len(self.records)

    @property
    def transformed_count(self) -> int:
        return max(0, len(self.records) - 1)

    @property
    def flipped_records(self) -> list[VariantPredictionRecord]:
        return [record for record in self.records if record.prediction_changed]

    @property
    def prediction_flips_count(self) -> int:
        return len(self.flipped_records)


def run_single_image_experiment(
    original_image: Image.Image,
    image_name: str,
    selected_transformations: list[tuple[str, dict[str, Any]]],
    models: tuple[Any, Any, Any],
    ground_truth_label: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
    predictor_fn: Callable[[Image.Image, Any, Any, Any], PredictionBreakdown] = predict_detailed,
) -> DamageExperimentResult:
    """Run the ensemble on the original image and every selected transformation.

    Args:
        original_image: Validated RGB PIL image (never mutated).
        image_name: Display filename of the uploaded image.
        selected_transformations: List of ``(transformation_key, params_dict)``.
        models: Tuple ``(cnn_model, vgg_model, resnet_model)``.
        ground_truth_label: Optional ``"REAL"`` or ``"FAKE"`` label for this single image.
        progress_callback: Optional callback ``(current_step, total_steps, label)``.
        predictor_fn: Prediction callable (defaults to ``predict_detailed``).

    Returns:
        A ``DamageExperimentResult`` containing baseline + transformed records.
    """
    normalized_gt: str | None = None
    if ground_truth_label is not None:
        candidate = ground_truth_label.strip().upper()
        if candidate in VALID_GROUND_TRUTH_LABELS:
            normalized_gt = candidate
        elif candidate not in ("", "NONE", "UNKNOWN"):
            raise ValueError(
                f"ground_truth_label must be 'REAL', 'FAKE', or None (got '{ground_truth_label}')."
            )

    cnn, vgg, resnet = models
    variants: list[TransformedImage] = generate_transformed_images(
        original_image,
        selected_transformations,
        always_include_original=True,
    )

    total_steps = len(variants)
    records: list[VariantPredictionRecord] = []

    baseline_class = ""
    baseline_conf = 0.0
    baseline_real_prob = 0.0
    baseline_fake_prob = 0.0

    for idx, variant in enumerate(variants, start=1):
        if progress_callback is not None:
            progress_callback(idx, total_steps, variant.variant_label)

        start = time.perf_counter()
        breakdown = predictor_fn(variant.image, cnn, vgg, resnet)
        elapsed_s = time.perf_counter() - start
        elapsed_ms = elapsed_s * 1000.0

        if idx == 1:
            baseline_class = breakdown.predicted_class
            baseline_conf = breakdown.confidence_pct
            baseline_real_prob = breakdown.real_probability
            baseline_fake_prob = breakdown.fake_probability

        changed = False if idx == 1 else (breakdown.predicted_class != baseline_class)
        conf_delta = 0.0 if idx == 1 else (breakdown.confidence_pct - baseline_conf)
        fake_prob_delta = (
            0.0 if idx == 1 else (breakdown.fake_probability - baseline_fake_prob) * 100.0
        )
        is_correct = (
            None
            if normalized_gt is None
            else (breakdown.predicted_class == normalized_gt)
        )

        records.append(
            VariantPredictionRecord(
                transformation_key=variant.key,
                transformation_name=variant.name,
                variant_label=variant.variant_label,
                parameters=variant.params_summary,
                predicted_class=breakdown.predicted_class,
                real_probability=breakdown.real_probability,
                fake_probability=breakdown.fake_probability,
                real_prob_pct=breakdown.real_probability * 100.0,
                fake_prob_pct=breakdown.fake_probability * 100.0,
                confidence_pct=breakdown.confidence_pct,
                confidence_delta_pct=conf_delta,
                fake_prob_delta_pct=fake_prob_delta,
                prediction_changed=changed,
                inference_time_s=elapsed_s,
                inference_time_ms=elapsed_ms,
                cnn_fake_prob=breakdown.cnn_fake_prob,
                vgg_fake_prob=breakdown.vgg_fake_prob,
                resnet_fake_prob=breakdown.resnet_fake_prob,
                is_correct=is_correct,
                image=variant.image,
            )
        )

    return DamageExperimentResult(
        image_name=image_name,
        image_width=original_image.width,
        image_height=original_image.height,
        ground_truth_label=normalized_gt,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        baseline_predicted_class=baseline_class,
        baseline_confidence_pct=baseline_conf,
        baseline_real_probability=baseline_real_prob,
        baseline_fake_probability=baseline_fake_prob,
        records=records,
    )


def results_to_dataframe(experiment: DamageExperimentResult) -> pd.DataFrame:
    """Convert experiment records into a clean tabular DataFrame."""
    rows = [record.to_serializable_dict() for record in experiment.records]
    return pd.DataFrame(rows)


def results_to_csv_bytes(experiment: DamageExperimentResult) -> bytes:
    """Serialize experiment comparison results to UTF-8 CSV bytes."""
    df = results_to_dataframe(experiment)
    df.insert(0, "image_name", experiment.image_name)
    df.insert(1, "ground_truth_label", experiment.ground_truth_label or "Not specified")
    return df.to_csv(index=False).encode("utf-8")


def results_to_json_bytes(experiment: DamageExperimentResult) -> bytes:
    """Serialize experiment metadata and per-variant results to JSON bytes."""
    payload = {
        "experiment_type": "single_image_damage_lab",
        "image_name": experiment.image_name,
        "image_dimensions": {
            "width": experiment.image_width,
            "height": experiment.image_height,
        },
        "ground_truth_label": experiment.ground_truth_label,
        "timestamp_utc": experiment.timestamp_utc,
        "baseline": {
            "predicted_class": experiment.baseline_predicted_class,
            "confidence_pct": round(experiment.baseline_confidence_pct, 2),
            "real_probability": round(experiment.baseline_real_probability, 6),
            "fake_probability": round(experiment.baseline_fake_probability, 6),
        },
        "summary": {
            "total_versions_tested": experiment.total_variants_tested,
            "transformed_versions_tested": experiment.transformed_count,
            "prediction_flips_count": experiment.prediction_flips_count,
            "flipped_transformations": [
                record.variant_label for record in experiment.flipped_records
            ],
        },
        "results": [record.to_serializable_dict() for record in experiment.records],
    }
    return json.dumps(payload, indent=2).encode("utf-8")

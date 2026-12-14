"""Experiment runner for Lab B (Image Damage Lab)."""

from __future__ import annotations

import json
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

from dataset_loader import DatasetLoadResult, DatasetSample, load_labeled_dataset
from evaluation_metrics import TransformationMetrics, compute_transformation_metrics
from image_transformations import (
    TRANSFORMATION_SPECS,
    apply_transformation,
    load_image_rgb,
)
from model_service import (
    BASE_DIR,
    PredictionDetails,
    get_model_identifier,
    predict_with_details,
)

DEFAULT_EXPERIMENTS_DIR = BASE_DIR / "experiments"

ProgressCallback = Callable[[int, int, str], None]


@dataclass
class SamplePreview:
    """In-memory preview of one evaluation image across all tested conditions."""

    sample: DatasetSample
    images_by_transform: dict[str, Image.Image]
    predictions_by_transform: dict[str, PredictionDetails]


@dataclass
class ExperimentResult:
    """Complete result bundle produced by an Image Damage Lab experiment."""

    experiment_id: str
    timestamp_utc: str
    model_target: str
    model_identifier: str
    dataset_info: dict[str, Any]
    transform_configs: list[dict[str, Any]]
    summary_metrics: list[TransformationMetrics]
    summary_df: pd.DataFrame
    predictions_df: pd.DataFrame
    sample_previews: list[SamplePreview]
    warnings: list[str]
    output_dir: Path | None = None


def _normalize_transform_configs(
    transform_configs: list[tuple[str, dict[str, Any]]],
) -> list[tuple[str, dict[str, Any]]]:
    """Ensure 'original' baseline is always present first without duplicates."""
    ordered: list[tuple[str, dict[str, Any]]] = [("original", {})]
    seen_keys: set[str] = {"original"}

    for key, params in transform_configs:
        if key not in TRANSFORMATION_SPECS:
            raise ValueError(f"Unsupported transformation: '{key}'")
        if key == "original":
            continue
        if key in seen_keys:
            continue
        seen_keys.add(key)
        ordered.append((key, dict(params or {})))

    return ordered


def run_experiment(
    dataset_dir: Path | None,
    transform_configs: list[tuple[str, dict[str, Any]]],
    cnn: Any,
    vgg: Any,
    resnet: Any,
    model_target: str = "Weighted Ensemble",
    max_samples: int | None = 50,
    seed: int = 42,
    samples_override: DatasetLoadResult | None = None,
    output_root: Path | None = DEFAULT_EXPERIMENTS_DIR,
    save_sample_images: bool = False,
    max_preview_samples: int = 3,
    progress_callback: ProgressCallback | None = None,
) -> ExperimentResult:
    """Run baseline + image-damage robustness evaluation on a labeled dataset."""
    ordered_transforms = _normalize_transform_configs(transform_configs)

    if samples_override is not None:
        dataset_result = samples_override
    elif dataset_dir is not None:
        dataset_result = load_labeled_dataset(
            dataset_dir=Path(dataset_dir),
            max_samples=max_samples,
            seed=seed,
            validate_images=True,
        )
    else:
        raise ValueError("Either dataset_dir or samples_override must be provided.")

    samples = dataset_result.samples
    if not samples:
        raise ValueError("No valid images available to evaluate.")

    experiment_id = (
        f"exp_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_"
        f"{uuid.uuid4().hex[:6]}"
    )
    timestamp_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
    model_identifier = get_model_identifier(model_target)

    total_steps = len(samples) * len(ordered_transforms)
    completed_steps = 0

    per_transform_records: dict[str, list[dict[str, Any]]] = {
        key: [] for key, _ in ordered_transforms
    }
    prediction_rows: list[dict[str, Any]] = []
    baseline_pred_by_image: dict[str, int] = {}
    sample_previews: list[SamplePreview] = []
    runtime_skipped: list[str] = []

    for sample_idx, sample in enumerate(samples):
        try:
            orig_image = load_image_rgb(sample.path)
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            runtime_skipped.append(f"{sample.image_id} ({exc})")
            completed_steps += len(ordered_transforms)
            if progress_callback is not None:
                progress_callback(
                    completed_steps,
                    total_steps,
                    f"Skipped invalid image {sample.filename}",
                )
            continue

        collect_preview = len(sample_previews) < max_preview_samples
        preview_images: dict[str, Image.Image] = {}
        preview_preds: dict[str, PredictionDetails] = {}

        for transform_key, params in ordered_transforms:
            spec = TRANSFORMATION_SPECS[transform_key]
            # Deterministic per-sample noise seed when applicable
            transform_seed = seed + sample_idx
            damaged_img = apply_transformation(
                orig_image,
                transform_key,
                params=params,
                seed=transform_seed,
            )

            pred = predict_with_details(
                damaged_img,
                cnn,
                vgg,
                resnet,
                model_target=model_target,
            )

            if transform_key == "original":
                baseline_pred_by_image[sample.image_id] = pred.predicted_index
                flipped = False
            else:
                flipped = (
                    pred.predicted_index
                    != baseline_pred_by_image[sample.image_id]
                )

            is_correct = pred.predicted_index == sample.true_index
            params_json = json.dumps(params, sort_keys=True)

            row = {
                "experiment_id": experiment_id,
                "image_id": sample.image_id,
                "image_name": sample.filename,
                "true_label": sample.true_label,
                "true_index": sample.true_index,
                "transformation_key": transform_key,
                "transformation": spec.label,
                "parameters": params_json,
                "predicted_label": pred.predicted_label,
                "predicted_index": pred.predicted_index,
                "prob_real": round(pred.prob_real, 6),
                "prob_fake": round(pred.prob_fake, 6),
                "confidence": round(pred.confidence, 6),
                "confidence_pct": round(pred.confidence_pct, 2),
                "is_correct": bool(is_correct),
                "flipped_from_original": bool(flipped),
                "inference_time_sec": round(pred.inference_time_sec, 6),
                "inference_time_ms": round(pred.inference_time_sec * 1000.0, 3),
            }
            prediction_rows.append(row)
            per_transform_records[transform_key].append(row)

            if collect_preview:
                preview_images[transform_key] = damaged_img
                preview_preds[transform_key] = pred

            completed_steps += 1
            if progress_callback is not None:
                progress_callback(
                    completed_steps,
                    total_steps,
                    f"Evaluating {spec.label} on {sample.image_id} "
                    f"({completed_steps}/{total_steps})",
                )

        if collect_preview and preview_images:
            sample_previews.append(
                SamplePreview(
                    sample=sample,
                    images_by_transform=preview_images,
                    predictions_by_transform=preview_preds,
                )
            )

    # Compute baseline metrics first
    orig_rows = per_transform_records["original"]
    if not orig_rows:
        raise RuntimeError("No valid images remained after loading.")

    baseline_metrics = compute_transformation_metrics(
        transformation_key="original",
        transformation_label=TRANSFORMATION_SPECS["original"].label,
        y_true=[r["true_index"] for r in orig_rows],
        y_pred=[r["predicted_index"] for r in orig_rows],
        confidences=[r["confidence"] for r in orig_rows],
        inference_times_sec=[r["inference_time_sec"] for r in orig_rows],
        baseline_pred=None,
        baseline_accuracy=None,
    )

    baseline_preds_seq = [r["predicted_index"] for r in orig_rows]
    summary_metrics: list[TransformationMetrics] = [baseline_metrics]
    all_warnings: list[str] = list(dataset_result.warnings) + list(
        baseline_metrics.warnings
    )

    for transform_key, _ in ordered_transforms:
        if transform_key == "original":
            continue
        rows = per_transform_records[transform_key]
        metrics = compute_transformation_metrics(
            transformation_key=transform_key,
            transformation_label=TRANSFORMATION_SPECS[transform_key].label,
            y_true=[r["true_index"] for r in rows],
            y_pred=[r["predicted_index"] for r in rows],
            confidences=[r["confidence"] for r in rows],
            inference_times_sec=[r["inference_time_sec"] for r in rows],
            baseline_pred=baseline_preds_seq,
            baseline_accuracy=baseline_metrics.accuracy,
        )
        summary_metrics.append(metrics)
        for warning in metrics.warnings:
            if warning not in all_warnings:
                all_warnings.append(warning)

    # Merge parameters into summary DataFrame
    params_lookup = {
        key: json.dumps(params, sort_keys=True)
        for key, params in ordered_transforms
    }
    summary_rows = []
    for metric in summary_metrics:
        flat = metric.to_flat_dict()
        flat["experiment_id"] = experiment_id
        flat["timestamp_utc"] = timestamp_utc
        flat["model_identifier"] = model_identifier
        flat["parameters"] = params_lookup.get(metric.transformation_key, "{}")
        summary_rows.append(flat)

    summary_df = pd.DataFrame(summary_rows)
    predictions_df = pd.DataFrame(prediction_rows)

    dataset_info: dict[str, Any] = {
        "dataset_name": dataset_result.dataset_path.name,
        "dataset_path": str(dataset_result.dataset_path),
        "total_discovered": dataset_result.total_discovered,
        "evaluated_counts": dataset_result.evaluated_counts,
        "evaluated_total": len(orig_rows),
        "skipped_invalid_count": (
            len(dataset_result.skipped_invalid_files) + len(runtime_skipped)
        ),
        "skipped_invalid_files": (
            dataset_result.skipped_invalid_files + runtime_skipped
        ),
        "seed": seed,
    }

    transform_config_records = [
        {
            "key": key,
            "label": TRANSFORMATION_SPECS[key].label,
            "parameters": params,
        }
        for key, params in ordered_transforms
    ]

    output_dir: Path | None = None
    if output_root is not None:
        output_dir = Path(output_root) / experiment_id
        output_dir.mkdir(parents=True, exist_ok=True)

        summary_df.to_csv(output_dir / "summary.csv", index=False)
        predictions_df.to_csv(output_dir / "predictions.csv", index=False)

        payload = {
            "experiment_id": experiment_id,
            "timestamp_utc": timestamp_utc,
            "model_target": model_target,
            "model_identifier": model_identifier,
            "dataset_info": dataset_info,
            "transformations": transform_config_records,
            "summary": [asdict(m) for m in summary_metrics],
            "warnings": all_warnings,
        }
        (output_dir / "summary.json").write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

        if save_sample_images and sample_previews:
            samples_dir = output_dir / "samples"
            samples_dir.mkdir(parents=True, exist_ok=True)
            for idx, preview in enumerate(sample_previews):
                stem = f"sample_{idx}_{preview.sample.true_label}"
                for t_key, img in preview.images_by_transform.items():
                    img.save(samples_dir / f"{stem}_{t_key}.png")

    return ExperimentResult(
        experiment_id=experiment_id,
        timestamp_utc=timestamp_utc,
        model_target=model_target,
        model_identifier=model_identifier,
        dataset_info=dataset_info,
        transform_configs=transform_config_records,
        summary_metrics=summary_metrics,
        summary_df=summary_df,
        predictions_df=predictions_df,
        sample_previews=sample_previews,
        warnings=all_warnings,
        output_dir=output_dir,
    )

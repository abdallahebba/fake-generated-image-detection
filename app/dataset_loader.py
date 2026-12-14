"""Labeled evaluation dataset discovery and loading for Lab B."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from image_transformations import SUPPORTED_IMAGE_EXTENSIONS, load_image_rgb
from model_service import CLASS_TO_INDEX

TRAINING_FOLDER_HINTS: tuple[str, ...] = ("train", "training")


@dataclass(frozen=True)
class DatasetSample:
    """Single labeled evaluation sample with stable ID across transformations."""

    image_id: str
    path: Path
    filename: str
    true_label: str
    true_index: int


@dataclass(frozen=True)
class DatasetLoadResult:
    """Loaded dataset samples plus summary metadata and any validation warnings."""

    samples: list[DatasetSample]
    dataset_path: Path
    class_dirs: dict[str, Path]
    total_discovered: dict[str, int]
    evaluated_counts: dict[str, int]
    skipped_invalid_files: list[str]
    warnings: list[str]


def _resolve_class_dirs(dataset_dir: Path) -> dict[str, Path]:
    """Find case-insensitive REAL and FAKE subdirectories inside `dataset_dir`."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Evaluation dataset directory does not exist: {dataset_dir}"
        )

    subdirs = {
        child.name.upper(): child
        for child in dataset_dir.iterdir()
        if child.is_dir()
    }

    missing = [cls for cls in ("REAL", "FAKE") if cls not in subdirs]
    if missing:
        raise ValueError(
            f"Dataset directory '{dataset_dir}' must contain 'REAL' and 'FAKE' "
            f"subfolders (case-insensitive). Missing: {', '.join(missing)}"
        )

    return {"REAL": subdirs["REAL"], "FAKE": subdirs["FAKE"]}


def inspect_dataset_directory(dataset_dir: Path) -> dict[str, object]:
    """Quickly inspect a dataset directory without decoding every image."""
    class_dirs = _resolve_class_dirs(dataset_dir)
    counts: dict[str, int] = {}
    unsupported_count = 0

    for label, folder in class_dirs.items():
        files = [p for p in folder.iterdir() if p.is_file()]
        supported = [
            p for p in files if p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        ]
        counts[label] = len(supported)
        unsupported_count += len(files) - len(supported)

    warnings: list[str] = []
    if dataset_dir.name.lower() in TRAINING_FOLDER_HINTS:
        warnings.append(
            "Selected folder name suggests a training split ('train'). "
            "Use a separate test/evaluation dataset to avoid data leakage."
        )
    if counts["REAL"] == 0 or counts["FAKE"] == 0:
        warnings.append(
            "At least one class folder has 0 supported images; binary metrics "
            "require both REAL and FAKE examples."
        )

    return {
        "dataset_path": str(dataset_dir),
        "counts": counts,
        "total_supported": sum(counts.values()),
        "unsupported_count": unsupported_count,
        "warnings": warnings,
    }


def discover_candidate_datasets(base_dir: Path) -> list[Path]:
    """Discover relative evaluation/test dataset folders if present locally."""
    candidates = [
        base_dir / "data" / "test",
        base_dir / "data" / "eval",
        base_dir / "dataset" / "test",
        base_dir / "test",
        base_dir.parent / "test",
    ]
    found: list[Path] = []
    seen: set[Path] = set()

    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        try:
            _resolve_class_dirs(resolved)
            found.append(resolved)
        except (FileNotFoundError, ValueError):
            continue

    return found


def load_labeled_dataset(
    dataset_dir: Path,
    max_samples: int | None = None,
    seed: int = 42,
    validate_images: bool = True,
) -> DatasetLoadResult:
    """Load a balanced, deterministic evaluation set from REAL/FAKE folders.

    Handles invalid or corrupted image files gracefully by skipping them and
    recording their paths in `skipped_invalid_files`.
    """
    class_dirs = _resolve_class_dirs(dataset_dir)
    warnings: list[str] = []

    if dataset_dir.name.lower() in TRAINING_FOLDER_HINTS:
        warnings.append(
            "Warning: The selected dataset looks like a training folder. "
            "Do not use training data to claim generalization performance."
        )

    per_class_candidates: dict[str, list[Path]] = {}
    total_discovered: dict[str, int] = {}
    skipped_invalid: list[str] = []

    for label in ("REAL", "FAKE"):
        folder = class_dirs[label]
        all_files = sorted(
            [p for p in folder.iterdir() if p.is_file()],
            key=lambda p: p.name.lower(),
        )
        supported: list[Path] = []
        for file_path in all_files:
            if file_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
                skipped_invalid.append(
                    f"{label}/{file_path.name} (unsupported extension)"
                )
                continue
            supported.append(file_path)

        total_discovered[label] = len(supported)
        per_class_candidates[label] = supported

    rng = random.Random(seed)
    selected_paths: dict[str, list[Path]] = {"REAL": [], "FAKE": []}

    if max_samples is not None and max_samples > 0:
        per_class_target = max(1, max_samples // 2)
        remainder = max_samples - (per_class_target * 2)

        for label in ("REAL", "FAKE"):
            pool = list(per_class_candidates[label])
            rng.shuffle(pool)
            selected_paths[label] = pool

        # Distribute target evenly across classes while respecting available counts
        real_take = min(len(selected_paths["REAL"]), per_class_target + remainder)
        fake_take = min(len(selected_paths["FAKE"]), per_class_target)

        # Top up from the other class if one class is smaller
        deficit = max_samples - (real_take + fake_take)
        if deficit > 0:
            extra_real = min(deficit, len(selected_paths["REAL"]) - real_take)
            real_take += extra_real
            deficit -= extra_real
        if deficit > 0:
            extra_fake = min(deficit, len(selected_paths["FAKE"]) - fake_take)
            fake_take += extra_fake

        selected_paths["REAL"] = selected_paths["REAL"][:real_take]
        selected_paths["FAKE"] = selected_paths["FAKE"][:fake_take]
    else:
        selected_paths["REAL"] = list(per_class_candidates["REAL"])
        selected_paths["FAKE"] = list(per_class_candidates["FAKE"])

    samples: list[DatasetSample] = []
    evaluated_counts: dict[str, int] = {"REAL": 0, "FAKE": 0}

    # Interleave REAL and FAKE deterministically so progress feedback reflects both classes
    interleaved: list[tuple[str, Path]] = []
    max_len = max(len(selected_paths["REAL"]), len(selected_paths["FAKE"]))
    for i in range(max_len):
        if i < len(selected_paths["REAL"]):
            interleaved.append(("REAL", selected_paths["REAL"][i]))
        if i < len(selected_paths["FAKE"]):
            interleaved.append(("FAKE", selected_paths["FAKE"][i]))

    for label, path in interleaved:
        if validate_images:
            try:
                _ = load_image_rgb(path)
            except (ValueError, FileNotFoundError) as exc:
                skipped_invalid.append(f"{label}/{path.name} ({exc})")
                continue

        image_id = f"{label}/{path.name}"
        samples.append(
            DatasetSample(
                image_id=image_id,
                path=path,
                filename=path.name,
                true_label=label,
                true_index=CLASS_TO_INDEX[label],
            )
        )
        evaluated_counts[label] += 1

    if not samples:
        raise ValueError(
            f"No valid evaluation images were found in '{dataset_dir}'."
        )

    if evaluated_counts["REAL"] == 0 or evaluated_counts["FAKE"] == 0:
        warnings.append(
            "Only one class is present in the loaded evaluation subset. "
            "Precision/Recall/F1 and Balanced Accuracy may be degenerate."
        )

    return DatasetLoadResult(
        samples=samples,
        dataset_path=dataset_dir,
        class_dirs=class_dirs,
        total_discovered=total_discovered,
        evaluated_counts=evaluated_counts,
        skipped_invalid_files=skipped_invalid,
        warnings=warnings,
    )

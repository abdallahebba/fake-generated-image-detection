"""Unit tests for OpenCV image transformations in Lab B."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from image_transformations import (
    TRANSFORMATION_SPECS,
    apply_transformation,
    load_image_rgb,
)
from model_service import preprocess_image


def _make_sample_image(width: int = 128, height: int = 96) -> Image.Image:
    """Create a deterministic synthetic RGB test image with patterns."""
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    arr[:, : width // 2, 0] = 220
    arr[: height // 2, :, 1] = 160
    arr[::4, ::4, 2] = 255
    return Image.fromarray(arr, mode="RGB")


def test_all_eight_transformations_produce_valid_rgb_compatible_with_model():
    img = _make_sample_image()
    assert len(TRANSFORMATION_SPECS) == 8

    for key in TRANSFORMATION_SPECS:
        out = apply_transformation(img, key, seed=42)
        assert isinstance(out, Image.Image)
        assert out.mode == "RGB"
        assert out.width > 0 and out.height > 0

        tensor = preprocess_image(out)
        assert tensor.shape == (1, 224, 224, 3)
        assert tensor.dtype == np.float32
        assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


def test_original_preserves_exact_pixels():
    img = _make_sample_image()
    out = apply_transformation(img, "original")
    np.testing.assert_array_equal(np.asarray(img), np.asarray(out))


def test_gaussian_and_median_blur_reduce_high_frequency_variance():
    img = _make_sample_image()
    orig_arr = np.asarray(img, dtype=np.float32)

    gauss = np.asarray(
        apply_transformation(img, "gaussian_blur", {"kernel_size": 7, "sigma": 1.5}),
        dtype=np.float32,
    )
    med = np.asarray(
        apply_transformation(img, "median_blur", {"kernel_size": 5}),
        dtype=np.float32,
    )

    assert not np.array_equal(orig_arr, gauss)
    assert not np.array_equal(orig_arr, med)
    assert gauss.std() < orig_arr.std()


def test_gaussian_noise_is_reproducible_with_seed():
    img = _make_sample_image()
    noisy_a = apply_transformation(
        img, "gaussian_noise", {"noise_std": 30.0}, seed=123
    )
    noisy_b = apply_transformation(
        img, "gaussian_noise", {"noise_std": 30.0}, seed=123
    )
    noisy_c = apply_transformation(
        img, "gaussian_noise", {"noise_std": 30.0}, seed=999
    )

    np.testing.assert_array_equal(np.asarray(noisy_a), np.asarray(noisy_b))
    assert not np.array_equal(np.asarray(noisy_a), np.asarray(noisy_c))


def test_jpeg_compression_quality_difference():
    img = _make_sample_image()
    orig = np.asarray(img, dtype=np.float32)
    low_q = np.asarray(
        apply_transformation(img, "jpeg_compression", {"quality": 10}),
        dtype=np.float32,
    )
    high_q = np.asarray(
        apply_transformation(img, "jpeg_compression", {"quality": 95}),
        dtype=np.float32,
    )

    low_err = float(np.mean(np.abs(orig - low_q)))
    high_err = float(np.mean(np.abs(orig - high_q)))
    assert low_err > high_err


def test_downscale_and_center_crop_dimensions():
    img = _make_sample_image(width=120, height=80)

    down = apply_transformation(img, "downscale", {"scale": 0.5})
    assert down.size == (60, 40)

    cropped = apply_transformation(img, "center_crop_resize", {"crop_percent": 50})
    assert cropped.size == (120, 80)


def test_brightness_adjustment_direction():
    img = Image.fromarray(np.full((32, 32, 3), 100, dtype=np.uint8), mode="RGB")
    brighter = np.asarray(
        apply_transformation(img, "brightness", {"brightness_factor": 1.5})
    )
    darker = np.asarray(
        apply_transformation(img, "brightness", {"brightness_factor": 0.5})
    )

    assert brighter.mean() > 140
    assert darker.mean() < 60


def test_parameter_validation_and_invalid_image_handling(tmp_path: Path):
    img = _make_sample_image()

    with pytest.raises(ValueError):
        apply_transformation(img, "gaussian_blur", {"kernel_size": 4})

    with pytest.raises(ValueError):
        apply_transformation(img, "median_blur", {"kernel_size": 1})

    with pytest.raises(ValueError):
        apply_transformation(img, "jpeg_compression", {"quality": 0})

    with pytest.raises(ValueError):
        apply_transformation(img, "downscale", {"scale": 1.5})

    with pytest.raises(ValueError):
        apply_transformation(img, "center_crop_resize", {"crop_percent": 0})

    with pytest.raises(ValueError):
        apply_transformation(img, "unknown_transform")

    bad_file = tmp_path / "corrupt.jpg"
    bad_file.write_bytes(b"not-a-valid-jpeg")
    with pytest.raises(ValueError):
        load_image_rgb(bad_file)

    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        load_image_rgb(unsupported)

"""Unit tests for image validation and in-memory OpenCV transformations."""

from __future__ import annotations

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.image_transformations import (
    TRANSFORMATION_SPECS,
    apply_brightness,
    apply_center_crop,
    apply_downscale,
    apply_gaussian_blur,
    apply_gaussian_noise,
    apply_jpeg_compression,
    apply_median_blur,
    apply_original,
    apply_transformation,
    generate_transformed_images,
)
from app.model_service import validate_and_open_image


def _make_sample_image(width: int = 160, height: int = 120) -> Image.Image:
    """Create a deterministic patterned RGB image for transformation tests."""
    x = np.linspace(0, 255, width, dtype=np.uint8)
    y = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
    r = np.broadcast_to(x, (height, width))
    g = np.broadcast_to(y, (height, width))
    b = ((r.astype(np.uint16) + g.astype(np.uint16)) // 2).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    # Add sharp checkerboard block so blur/compression/crop/downscale change pixels visibly.
    rgb[30:90, 40:120, :] = 20
    rgb[45:75, 55:105, :] = 235
    return Image.fromarray(rgb, mode="RGB")


def _encode_image_bytes(image: Image.Image, fmt: str) -> bytes:
    buf = BytesIO()
    image.save(buf, format=fmt)
    return buf.getvalue()


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "WEBP"])
def test_validate_and_open_image_supported_formats(fmt: str) -> None:
    src = _make_sample_image()
    raw = _encode_image_bytes(src, fmt)
    loaded = validate_and_open_image(raw)
    assert loaded.mode == "RGB"
    assert loaded.size == src.size


def test_validate_and_open_image_rejects_empty_and_corrupted() -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_and_open_image(b"")

    with pytest.raises(ValueError, match="Invalid or corrupted"):
        validate_and_open_image(b"not-an-image-at-all")


def test_all_eight_transformations_work_without_mutating_original() -> None:
    original = _make_sample_image()
    original_snapshot = np.array(original, copy=True)

    selections = [
        ("gaussian_blur", {"kernel_size": 7}),
        ("median_blur", {"kernel_size": 5}),
        ("gaussian_noise", {"noise_intensity": 25.0, "seed": 7}),
        ("jpeg_compression", {"quality": 20}),
        ("downscale", {"scale": 0.25}),
        ("brightness", {"brightness_factor": 1.4}),
        ("center_crop", {"crop_percent": 60.0}),
    ]

    variants = generate_transformed_images(original, selections, always_include_original=True)
    assert len(variants) == 8
    assert [v.key for v in variants] == list(TRANSFORMATION_SPECS.keys())

    # Original image must remain completely untouched
    np.testing.assert_array_equal(np.asarray(original), original_snapshot)

    baseline_arr = np.asarray(variants[0].image)
    np.testing.assert_array_equal(baseline_arr, original_snapshot)

    for variant in variants[1:]:
        arr = np.asarray(variant.image)
        assert variant.image.mode == "RGB"
        assert variant.image.size == original.size
        assert not np.array_equal(arr, original_snapshot), f"{variant.key} produced no pixel change"


def test_individual_transformation_parameters_and_validation() -> None:
    img = _make_sample_image()

    orig = apply_original(img)
    assert orig.key == "original"

    blur_small = np.asarray(apply_gaussian_blur(img, kernel_size=3).image, dtype=np.int16)
    blur_large = np.asarray(apply_gaussian_blur(img, kernel_size=11).image, dtype=np.int16)
    assert np.mean(np.abs(blur_large - blur_small)) > 0

    med = apply_median_blur(img, kernel_size=5)
    assert med.params["kernel_size"] == 5

    noise_a = np.asarray(apply_gaussian_noise(img, noise_intensity=15.0, seed=1).image)
    noise_b = np.asarray(apply_gaussian_noise(img, noise_intensity=15.0, seed=1).image)
    np.testing.assert_array_equal(noise_a, noise_b)

    jpeg_low = apply_jpeg_compression(img, quality=10)
    jpeg_high = apply_jpeg_compression(img, quality=95)
    assert not np.array_equal(np.asarray(jpeg_low.image), np.asarray(jpeg_high.image))

    down = apply_downscale(img, scale=0.2)
    assert down.image.size == img.size

    brighter = np.asarray(apply_brightness(img, brightness_factor=1.5).image)
    darker = np.asarray(apply_brightness(img, brightness_factor=0.5).image)
    assert float(brighter.mean()) > float(darker.mean())

    cropped = apply_center_crop(img, crop_percent=50.0)
    assert cropped.image.size == img.size

    with pytest.raises(ValueError):
        apply_gaussian_blur(img, kernel_size=4)  # must be odd
    with pytest.raises(ValueError):
        apply_median_blur(img, kernel_size=1)  # must be >= 3
    with pytest.raises(ValueError):
        apply_gaussian_noise(img, noise_intensity=-5.0)
    with pytest.raises(ValueError):
        apply_jpeg_compression(img, quality=101)
    with pytest.raises(ValueError):
        apply_downscale(img, scale=1.5)
    with pytest.raises(ValueError):
        apply_brightness(img, brightness_factor=0.0)
    with pytest.raises(ValueError):
        apply_center_crop(img, crop_percent=0.0)
    with pytest.raises(ValueError):
        apply_transformation(img, "nonexistent_transform")

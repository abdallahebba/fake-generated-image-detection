"""In-memory OpenCV image transformations for Lab B (Single Image Damage Lab).

All transformations operate on copies and never mutate the original image.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class TransformationSpec:
    """Metadata describing an available image transformation."""

    key: str
    name: str
    description: str
    default_params: dict[str, Any]


@dataclass(frozen=True)
class TransformedImage:
    """Result of applying a single transformation in memory."""

    key: str
    name: str
    variant_label: str
    params: dict[str, Any]
    params_summary: str
    image: Image.Image


TRANSFORMATION_SPECS: dict[str, TransformationSpec] = {
    "original": TransformationSpec(
        key="original",
        name="Original Image",
        description="Unmodified baseline image.",
        default_params={},
    ),
    "gaussian_blur": TransformationSpec(
        key="gaussian_blur",
        name="Gaussian Blur",
        description="Smooths high-frequency details using a Gaussian kernel.",
        default_params={"kernel_size": 5},
    ),
    "median_blur": TransformationSpec(
        key="median_blur",
        name="Median Blur",
        description="Applies a non-linear median filter to suppress fine texture.",
        default_params={"kernel_size": 5},
    ),
    "gaussian_noise": TransformationSpec(
        key="gaussian_noise",
        name="Gaussian Noise",
        description="Adds zero-mean Gaussian sensor noise to pixel intensities.",
        default_params={"noise_intensity": 20.0, "seed": 42},
    ),
    "jpeg_compression": TransformationSpec(
        key="jpeg_compression",
        name="JPEG Compression",
        description="Re-encodes and decodes the image in memory at a target JPEG quality.",
        default_params={"quality": 30},
    ),
    "downscale": TransformationSpec(
        key="downscale",
        name="Image Downscaling",
        description="Downscales spatial resolution and restores original dimensions.",
        default_params={"scale": 0.25},
    ),
    "brightness": TransformationSpec(
        key="brightness",
        name="Brightness Adjustment",
        description="Scales image brightness by a multiplicative factor.",
        default_params={"brightness_factor": 1.35},
    ),
    "center_crop": TransformationSpec(
        key="center_crop",
        name="Center Crop and Resize",
        description="Crops the center region and resizes back to original dimensions.",
        default_params={"crop_percent": 70.0},
    ),
}


def _pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to an OpenCV BGR uint8 array without mutating input."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR uint8 array back to a RGB PIL image."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb, mode="RGB")


def _validate_odd_kernel(kernel_size: int, name: str) -> int:
    """Validate that a blur kernel size is an odd integer >= 3."""
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int):
        raise ValueError(f"{name} kernel_size must be an integer.")
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError(f"{name} kernel_size must be an odd integer >= 3 (got {kernel_size}).")
    return kernel_size


def apply_original(image: Image.Image) -> TransformedImage:
    """Return an unmodified RGB copy of the original image."""
    clean_copy = image.convert("RGB").copy()
    return TransformedImage(
        key="original",
        name="Original Image",
        variant_label="Original Image",
        params={},
        params_summary="Baseline (unmodified)",
        image=clean_copy,
    )


def apply_gaussian_blur(image: Image.Image, kernel_size: int = 5) -> TransformedImage:
    """Apply OpenCV Gaussian Blur in memory."""
    k = _validate_odd_kernel(kernel_size, "Gaussian Blur")
    bgr = _pil_to_bgr(image)
    blurred = cv2.GaussianBlur(bgr, (k, k), 0)
    return TransformedImage(
        key="gaussian_blur",
        name="Gaussian Blur",
        variant_label=f"Gaussian Blur (k={k})",
        params={"kernel_size": k},
        params_summary=f"kernel={k}x{k}",
        image=_bgr_to_pil(blurred),
    )


def apply_median_blur(image: Image.Image, kernel_size: int = 5) -> TransformedImage:
    """Apply OpenCV Median Blur in memory."""
    k = _validate_odd_kernel(kernel_size, "Median Blur")
    bgr = _pil_to_bgr(image)
    blurred = cv2.medianBlur(bgr, k)
    return TransformedImage(
        key="median_blur",
        name="Median Blur",
        variant_label=f"Median Blur (k={k})",
        params={"kernel_size": k},
        params_summary=f"kernel={k}x{k}",
        image=_bgr_to_pil(blurred),
    )


def apply_gaussian_noise(
    image: Image.Image,
    noise_intensity: float = 20.0,
    seed: int | None = 42,
) -> TransformedImage:
    """Add zero-mean Gaussian noise in memory."""
    intensity = float(noise_intensity)
    if intensity < 0.0:
        raise ValueError(f"noise_intensity must be >= 0 (got {noise_intensity}).")

    bgr = _pil_to_bgr(image).astype(np.float32)
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=intensity, size=bgr.shape).astype(np.float32)
    noisy = np.clip(bgr + noise, 0.0, 255.0).astype(np.uint8)
    return TransformedImage(
        key="gaussian_noise",
        name="Gaussian Noise",
        variant_label=f"Gaussian Noise (σ={intensity:g})",
        params={"noise_intensity": intensity, "seed": seed},
        params_summary=f"sigma={intensity:g}",
        image=_bgr_to_pil(noisy),
    )


def apply_jpeg_compression(image: Image.Image, quality: int = 30) -> TransformedImage:
    """Simulate JPEG compression artifacts in memory using cv2.imencode/imdecode."""
    if isinstance(quality, bool) or not isinstance(quality, int) or not (1 <= quality <= 100):
        raise ValueError(f"JPEG quality must be an integer between 1 and 100 (got {quality}).")

    bgr = _pil_to_bgr(image)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("OpenCV failed to JPEG-encode the image in memory.")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("OpenCV failed to decode the compressed JPEG buffer.")

    return TransformedImage(
        key="jpeg_compression",
        name="JPEG Compression",
        variant_label=f"JPEG Compression (q={quality})",
        params={"quality": quality},
        params_summary=f"quality={quality}",
        image=_bgr_to_pil(decoded),
    )


def apply_downscale(image: Image.Image, scale: float = 0.25) -> TransformedImage:
    """Downscale the image by ``scale`` and restore original dimensions."""
    scale_val = float(scale)
    if not (0.0 < scale_val <= 1.0):
        raise ValueError(f"Downscale factor must be in (0.0, 1.0] (got {scale}).")

    bgr = _pil_to_bgr(image)
    height, width = bgr.shape[:2]
    new_w = max(1, int(round(width * scale_val)))
    new_h = max(1, int(round(height * scale_val)))

    small = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    restored = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)

    return TransformedImage(
        key="downscale",
        name="Image Downscaling",
        variant_label=f"Downscale ({scale_val:.2f}x)",
        params={"scale": scale_val},
        params_summary=f"scale={scale_val:.2f} ({new_w}x{new_h})",
        image=_bgr_to_pil(restored),
    )


def apply_brightness(image: Image.Image, brightness_factor: float = 1.35) -> TransformedImage:
    """Adjust image brightness multiplicatively using OpenCV."""
    factor = float(brightness_factor)
    if factor <= 0.0:
        raise ValueError(f"brightness_factor must be > 0 (got {brightness_factor}).")

    bgr = _pil_to_bgr(image)
    adjusted = cv2.convertScaleAbs(bgr, alpha=factor, beta=0)
    return TransformedImage(
        key="brightness",
        name="Brightness Adjustment",
        variant_label=f"Brightness ({factor:.2f}x)",
        params={"brightness_factor": factor},
        params_summary=f"factor={factor:.2f}x",
        image=_bgr_to_pil(adjusted),
    )


def apply_center_crop(image: Image.Image, crop_percent: float = 70.0) -> TransformedImage:
    """Crop the central ``crop_percent``% of the image and resize back to original size."""
    pct = float(crop_percent)
    if not (0.0 < pct <= 100.0):
        raise ValueError(f"crop_percent must be in (0, 100] (got {crop_percent}).")

    bgr = _pil_to_bgr(image)
    height, width = bgr.shape[:2]
    crop_w = max(1, int(round(width * (pct / 100.0))))
    crop_h = max(1, int(round(height * (pct / 100.0))))

    start_x = max(0, (width - crop_w) // 2)
    start_y = max(0, (height - crop_h) // 2)
    cropped = bgr[start_y : start_y + crop_h, start_x : start_x + crop_w]
    resized = cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)

    return TransformedImage(
        key="center_crop",
        name="Center Crop and Resize",
        variant_label=f"Center Crop ({pct:g}%)",
        params={"crop_percent": pct},
        params_summary=f"keep={pct:g}%",
        image=_bgr_to_pil(resized),
    )


_TRANSFORMATION_DISPATCH: dict[str, Callable[..., TransformedImage]] = {
    "original": apply_original,
    "gaussian_blur": apply_gaussian_blur,
    "median_blur": apply_median_blur,
    "gaussian_noise": apply_gaussian_noise,
    "jpeg_compression": apply_jpeg_compression,
    "downscale": apply_downscale,
    "brightness": apply_brightness,
    "center_crop": apply_center_crop,
}


def apply_transformation(
    image: Image.Image,
    key: str,
    params: dict[str, Any] | None = None,
) -> TransformedImage:
    """Apply a named transformation with optional keyword parameters."""
    if key not in _TRANSFORMATION_DISPATCH:
        raise ValueError(f"Unknown transformation key: '{key}'.")
    fn = _TRANSFORMATION_DISPATCH[key]
    kwargs = dict(params or {})
    return fn(image, **kwargs)


def generate_transformed_images(
    image: Image.Image,
    selections: list[tuple[str, dict[str, Any]]],
    always_include_original: bool = True,
) -> list[TransformedImage]:
    """Generate the baseline and all selected transformed images in memory."""
    variants: list[TransformedImage] = []
    if always_include_original:
        variants.append(apply_original(image))

    for key, params in selections:
        if key == "original":
            if not always_include_original:
                variants.append(apply_original(image))
            continue
        variants.append(apply_transformation(image, key, params))

    return variants

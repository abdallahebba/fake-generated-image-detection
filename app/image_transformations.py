"""OpenCV-based image transformations for Lab B (Image Damage Lab)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp",
)


@dataclass(frozen=True)
class TransformationSpec:
    """Metadata and default configuration for a supported image transformation."""

    key: str
    label: str
    description: str
    default_params: dict[str, Any]


TRANSFORMATION_SPECS: dict[str, TransformationSpec] = {
    "original": TransformationSpec(
        key="original",
        label="Original (Baseline)",
        description="Unmodified evaluation image used as the baseline reference.",
        default_params={},
    ),
    "gaussian_blur": TransformationSpec(
        key="gaussian_blur",
        label="Gaussian Blur",
        description="Smooths high-frequency details using an OpenCV Gaussian kernel.",
        default_params={"kernel_size": 5, "sigma": 0.0},
    ),
    "median_blur": TransformationSpec(
        key="median_blur",
        label="Median Blur",
        description="Applies a non-linear median filter that suppresses impulse noise and fine textures.",
        default_params={"kernel_size": 5},
    ),
    "gaussian_noise": TransformationSpec(
        key="gaussian_noise",
        label="Gaussian Noise",
        description="Adds zero-mean Gaussian sensor/pixel noise with configurable standard deviation.",
        default_params={"noise_std": 25.0},
    ),
    "jpeg_compression": TransformationSpec(
        key="jpeg_compression",
        label="JPEG Compression",
        description="Re-encodes the image as JPEG at a configurable quality level.",
        default_params={"quality": 30},
    ),
    "downscale": TransformationSpec(
        key="downscale",
        label="Image Resizing / Downscaling",
        description="Downscales spatial resolution using area interpolation before model preprocessing.",
        default_params={"scale": 0.5},
    ),
    "brightness": TransformationSpec(
        key="brightness",
        label="Brightness Adjustment",
        description="Scales pixel intensities by a brightness multiplier and clips to [0, 255].",
        default_params={"brightness_factor": 1.4},
    ),
    "center_crop_resize": TransformationSpec(
        key="center_crop_resize",
        label="Center Crop & Resize",
        description="Crops the central region of the image and resizes back to original dimensions.",
        default_params={"crop_percent": 70},
    ),
}


def load_image_rgb(path: Path) -> Image.Image:
    """Safely load an image from disk as an EXIF-oriented RGB PIL image."""
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Image file does not exist: {path}")

    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension '{path.suffix}': {path}")

    try:
        with Image.open(path) as img:
            img.load()
            oriented = ImageOps.exif_transpose(img)
            rgb = oriented.convert("RGB")
            if rgb.width <= 0 or rgb.height <= 0:
                raise ValueError(f"Image has invalid dimensions: {rgb.size}")
            return rgb
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted image '{path}': {exc}") from exc


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to an OpenCV BGR uint8 NumPy array."""
    if not isinstance(image, Image.Image):
        raise TypeError(f"Expected PIL.Image.Image, got {type(image).__name__}")

    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.size == 0:
        raise ValueError(f"Invalid RGB image shape: {rgb.shape}")

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR uint8 NumPy array back to an RGB PIL image."""
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.size == 0:
        raise ValueError(f"Invalid BGR array shape: {bgr.shape}")

    rgb = cv2.cvtColor(np.asarray(bgr, dtype=np.uint8), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb, mode="RGB")


def _validate_odd_kernel(kernel_size: int, min_size: int = 1) -> int:
    """Validate that a blur kernel size is an integer >= min_size and odd."""
    if isinstance(kernel_size, bool) or not isinstance(kernel_size, int):
        raise ValueError(f"kernel_size must be an integer, got {kernel_size!r}")
    if kernel_size < min_size or kernel_size % 2 == 0:
        raise ValueError(
            f"kernel_size must be an odd integer >= {min_size}, got {kernel_size}"
        )
    return kernel_size


def transform_original(image: Image.Image, **_: Any) -> Image.Image:
    """Return an unmodified RGB copy of the input image."""
    bgr = pil_to_bgr(image)
    return bgr_to_pil(bgr)


def transform_gaussian_blur(
    image: Image.Image,
    kernel_size: int = 5,
    sigma: float = 0.0,
    **_: Any,
) -> Image.Image:
    """Apply OpenCV Gaussian blur to the image."""
    k = _validate_odd_kernel(int(kernel_size), min_size=1)
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")

    bgr = pil_to_bgr(image)
    blurred = cv2.GaussianBlur(bgr, (k, k), sigmaX=float(sigma))
    return bgr_to_pil(blurred)


def transform_median_blur(
    image: Image.Image,
    kernel_size: int = 5,
    **_: Any,
) -> Image.Image:
    """Apply OpenCV median blur to the image."""
    k = _validate_odd_kernel(int(kernel_size), min_size=3)

    bgr = pil_to_bgr(image)
    blurred = cv2.medianBlur(bgr, k)
    return bgr_to_pil(blurred)


def transform_gaussian_noise(
    image: Image.Image,
    noise_std: float = 25.0,
    seed: int | None = None,
    **_: Any,
) -> Image.Image:
    """Add zero-mean Gaussian noise to the image using OpenCV/NumPy."""
    std = float(noise_std)
    if std < 0:
        raise ValueError(f"noise_std must be >= 0, got {noise_std}")

    bgr = pil_to_bgr(image)
    if std == 0:
        return bgr_to_pil(bgr)

    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=std, size=bgr.shape).astype(np.float32)
    noisy = np.clip(bgr.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
    return bgr_to_pil(noisy)


def transform_jpeg_compression(
    image: Image.Image,
    quality: int = 30,
    **_: Any,
) -> Image.Image:
    """Compress and decode the image via OpenCV JPEG encoding."""
    q = int(quality)
    if q < 1 or q > 100:
        raise ValueError(f"JPEG quality must be between 1 and 100, got {quality}")

    bgr = pil_to_bgr(image)
    success, encoded = cv2.imencode(
        ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q]
    )
    if not success:
        raise RuntimeError("OpenCV failed to JPEG-encode the image.")

    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("OpenCV failed to decode the JPEG-compressed image.")

    return bgr_to_pil(decoded)


def transform_downscale(
    image: Image.Image,
    scale: float = 0.5,
    upscale_back: bool = False,
    **_: Any,
) -> Image.Image:
    """Downscale the image by `scale` (in (0, 1]) using OpenCV area interpolation."""
    factor = float(scale)
    if factor <= 0.0 or factor > 1.0:
        raise ValueError(f"scale must be in (0.0, 1.0], got {scale}")

    bgr = pil_to_bgr(image)
    orig_h, orig_w = bgr.shape[:2]
    new_w = max(1, int(round(orig_w * factor)))
    new_h = max(1, int(round(orig_h * factor)))

    interpolation = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (new_w, new_h), interpolation=interpolation)

    if upscale_back and (new_w != orig_w or new_h != orig_h):
        resized = cv2.resize(
            resized, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
        )

    return bgr_to_pil(resized)


def transform_brightness(
    image: Image.Image,
    brightness_factor: float = 1.4,
    **_: Any,
) -> Image.Image:
    """Scale image brightness by `brightness_factor` using OpenCV convertScaleAbs."""
    factor = float(brightness_factor)
    if factor < 0.0:
        raise ValueError(
            f"brightness_factor must be >= 0.0, got {brightness_factor}"
        )

    bgr = pil_to_bgr(image)
    adjusted = cv2.convertScaleAbs(bgr, alpha=factor, beta=0)
    return bgr_to_pil(adjusted)


def transform_center_crop_resize(
    image: Image.Image,
    crop_percent: float = 70.0,
    **_: Any,
) -> Image.Image:
    """Center-crop `crop_percent` of width/height and resize back to original size."""
    pct = float(crop_percent)
    if pct <= 0.0 or pct > 100.0:
        raise ValueError(
            f"crop_percent must be in (0, 100], got {crop_percent}"
        )

    bgr = pil_to_bgr(image)
    orig_h, orig_w = bgr.shape[:2]

    fraction = pct / 100.0
    crop_w = max(1, int(round(orig_w * fraction)))
    crop_h = max(1, int(round(orig_h * fraction)))

    start_x = max(0, (orig_w - crop_w) // 2)
    start_y = max(0, (orig_h - crop_h) // 2)

    cropped = bgr[start_y : start_y + crop_h, start_x : start_x + crop_w]
    restored = cv2.resize(
        cropped, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
    )
    return bgr_to_pil(restored)


_TRANSFORM_FUNCTIONS: dict[str, Callable[..., Image.Image]] = {
    "original": transform_original,
    "gaussian_blur": transform_gaussian_blur,
    "median_blur": transform_median_blur,
    "gaussian_noise": transform_gaussian_noise,
    "jpeg_compression": transform_jpeg_compression,
    "downscale": transform_downscale,
    "brightness": transform_brightness,
    "center_crop_resize": transform_center_crop_resize,
}


def apply_transformation(
    image: Image.Image,
    transform_key: str,
    params: dict[str, Any] | None = None,
    seed: int | None = None,
) -> Image.Image:
    """Dispatch and apply a named OpenCV transformation to a PIL image."""
    if transform_key not in _TRANSFORM_FUNCTIONS:
        raise ValueError(
            f"Unknown transformation '{transform_key}'. "
            f"Supported: {list(_TRANSFORM_FUNCTIONS)}"
        )

    spec = TRANSFORMATION_SPECS[transform_key]
    merged_params = dict(spec.default_params)
    if params:
        merged_params.update(params)

    if transform_key == "gaussian_noise" and seed is not None:
        merged_params.setdefault("seed", seed)

    return _TRANSFORM_FUNCTIONS[transform_key](image, **merged_params)

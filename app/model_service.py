"""Shared model loading, preprocessing, and ensemble inference service.

Preserves the exact architecture, weights, preprocessing, class mapping,
and ensemble prediction logic of the original AI Image Detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

CNN_PATH = MODEL_DIR / "CustomCNN.keras"
VGG_PATH = MODEL_DIR / "VGG16_transfer_best.keras"
RESNET_PATH = MODEL_DIR / "ResNet50_transfer_best.keras"

# Exact ensemble weights used by the original detector
CNN_WEIGHT = 0.20
VGG_WEIGHT = 0.30
RESNET_WEIGHT = 0.50

INPUT_SIZE = (224, 224)
SUPPORTED_IMAGE_EXTENSIONS = ("jpg", "jpeg", "png", "webp")


@dataclass(frozen=True)
class PredictionBreakdown:
    """Detailed prediction probabilities from the three-model ensemble."""

    cnn_fake_prob: float
    vgg_fake_prob: float
    resnet_fake_prob: float
    ensemble_fake_prob: float
    real_probability: float
    fake_probability: float
    predicted_class: str
    confidence_pct: float


def validate_and_open_image(source: Any) -> Image.Image:
    """Validate an uploaded file or path and open it safely as an RGB PIL image.

    Args:
        source: File path, bytes buffer, or Streamlit UploadedFile object.

    Returns:
        A freshly loaded RGB ``PIL.Image.Image`` copy.

    Raises:
        ValueError: If the image is empty, unsupported, corrupted, or unreadable.
    """
    try:
        if isinstance(source, (str, Path)):
            raw_bytes = Path(source).read_bytes()
        elif isinstance(source, (bytes, bytearray)):
            raw_bytes = bytes(source)
        elif hasattr(source, "getvalue"):
            raw_bytes = source.getvalue()
        elif hasattr(source, "read"):
            if hasattr(source, "seek"):
                source.seek(0)
            raw_bytes = source.read()
        else:
            raise ValueError("Unsupported image input source.")
    except OSError as exc:
        raise ValueError(f"Could not read image data: {exc}") from exc

    if not raw_bytes:
        raise ValueError("The uploaded file is empty.")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img.verify()

        with Image.open(BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            rgb_image = img.convert("RGB")
            rgb_image.load()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG, JPEG, PNG, or WEBP image."
        ) from exc

    if rgb_image.width <= 0 or rgb_image.height <= 0:
        raise ValueError("Image has invalid zero dimensions.")

    return rgb_image


def load_keras_models(
    cnn_path: Path = CNN_PATH,
    vgg_path: Path = VGG_PATH,
    resnet_path: Path = RESNET_PATH,
) -> tuple[Any, Any, Any]:
    """Load the three pre-trained Keras detector models without modifying them."""
    import tensorflow as tf

    missing = [str(path) for path in (cnn_path, vgg_path, resnet_path) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing model file(s):\n" + "\n".join(missing))

    cnn = tf.keras.models.load_model(cnn_path, compile=False)
    vgg = tf.keras.models.load_model(vgg_path, compile=False)
    resnet = tf.keras.models.load_model(resnet_path, compile=False)
    return cnn, vgg, resnet


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Apply the exact 224x224 RGB [0, 1] preprocessing used by the original detector."""
    rgb_image = image.convert("RGB")
    resized = rgb_image.resize(INPUT_SIZE)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def result_from_probability(probability: float) -> tuple[str, float]:
    """Map an ensemble FAKE probability in [0, 1] to (class_label, confidence_pct)."""
    if probability >= 0.5:
        return "FAKE", probability * 100.0
    return "REAL", (1.0 - probability) * 100.0


def predict_raw(
    image: Image.Image,
    cnn: Any,
    vgg: Any,
    resnet: Any,
) -> tuple[float, float, float, float]:
    """Run all three models on an image and return individual + ensemble FAKE probabilities."""
    x = preprocess_image(image)

    cnn_prob = float(cnn.predict(x, verbose=0)[0][0])
    vgg_prob = float(vgg.predict(x, verbose=0)[0][0])
    resnet_prob = float(resnet.predict(x, verbose=0)[0][0])

    ensemble_prob = (
        CNN_WEIGHT * cnn_prob
        + VGG_WEIGHT * vgg_prob
        + RESNET_WEIGHT * resnet_prob
    )
    return cnn_prob, vgg_prob, resnet_prob, ensemble_prob


def predict_detailed(
    image: Image.Image,
    cnn: Any,
    vgg: Any,
    resnet: Any,
) -> PredictionBreakdown:
    """Run the ensemble and return structured REAL/FAKE probabilities and confidence."""
    cnn_prob, vgg_prob, resnet_prob, ensemble_prob = predict_raw(
        image, cnn, vgg, resnet
    )
    predicted_class, confidence_pct = result_from_probability(ensemble_prob)
    fake_probability = float(np.clip(ensemble_prob, 0.0, 1.0))
    real_probability = 1.0 - fake_probability

    return PredictionBreakdown(
        cnn_fake_prob=cnn_prob,
        vgg_fake_prob=vgg_prob,
        resnet_fake_prob=resnet_prob,
        ensemble_fake_prob=ensemble_prob,
        real_probability=real_probability,
        fake_probability=fake_probability,
        predicted_class=predicted_class,
        confidence_pct=confidence_pct,
    )

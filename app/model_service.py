"""Shared model loading, preprocessing, and inference adapter for AI Image Detector."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

CNN_PATH = MODEL_DIR / "CustomCNN.keras"
VGG_PATH = MODEL_DIR / "VGG16_transfer_best.keras"
RESNET_PATH = MODEL_DIR / "ResNet50_transfer_best.keras"

# Same ensemble weights used in the training notebook and main app
CNN_WEIGHT = 0.20
VGG_WEIGHT = 0.30
RESNET_WEIGHT = 0.50

INPUT_SIZE: tuple[int, int] = (224, 224)

# Verified against models/fake_detector.ipynb and app/app.py
CLASS_TO_INDEX: dict[str, int] = {"REAL": 0, "FAKE": 1}
INDEX_TO_CLASS: dict[int, str] = {0: "REAL", 1: "FAKE"}

MODEL_TARGETS: tuple[str, ...] = (
    "Weighted Ensemble",
    "Custom CNN",
    "VGG16",
    "ResNet50",
)


@dataclass(frozen=True)
class PredictionDetails:
    """Structured inference result for a single image."""

    predicted_label: str
    predicted_index: int
    prob_real: float
    prob_fake: float
    confidence: float
    confidence_pct: float
    inference_time_sec: float
    cnn_prob: float | None = None
    vgg_prob: float | None = None
    resnet_prob: float | None = None


def load_models_from_disk(
    model_dir: Path = MODEL_DIR,
) -> tuple[tf.keras.Model, tf.keras.Model, tf.keras.Model]:
    """Load the three trained Keras models from disk without compiling."""
    cnn_path = model_dir / CNN_PATH.name
    vgg_path = model_dir / VGG_PATH.name
    resnet_path = model_dir / RESNET_PATH.name

    missing = [
        str(path)
        for path in (cnn_path, vgg_path, resnet_path)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s):\n" + "\n".join(missing)
        )

    cnn = tf.keras.models.load_model(cnn_path, compile=False)
    vgg = tf.keras.models.load_model(vgg_path, compile=False)
    resnet = tf.keras.models.load_model(resnet_path, compile=False)
    return cnn, vgg, resnet


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Convert a PIL image to the (1, 224, 224, 3) float32 tensor expected by the models."""
    rgb_image = image.convert("RGB")
    resized = rgb_image.resize(INPUT_SIZE)

    array = np.asarray(resized, dtype=np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def predict(
    image: Image.Image,
    cnn: Any,
    vgg: Any,
    resnet: Any,
) -> tuple[float, float, float, float]:
    """Run all three models and return individual and weighted-ensemble FAKE probabilities."""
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


def result_from_probability(probability: float) -> tuple[str, float]:
    """Map P(FAKE) in [0, 1] to (predicted_label, confidence_percent)."""
    if probability >= 0.5:
        return "FAKE", probability * 100.0

    return "REAL", (1.0 - probability) * 100.0


def get_model_identifier(model_target: str = "Weighted Ensemble") -> str:
    """Return a concise, traceable identifier for the selected model target."""
    if model_target == "Weighted Ensemble":
        return (
            f"WeightedEnsemble("
            f"{CNN_PATH.name}:{CNN_WEIGHT:.2f}, "
            f"{VGG_PATH.name}:{VGG_WEIGHT:.2f}, "
            f"{RESNET_PATH.name}:{RESNET_WEIGHT:.2f})"
        )
    if model_target == "Custom CNN":
        return CNN_PATH.name
    if model_target == "VGG16":
        return VGG_PATH.name
    if model_target == "ResNet50":
        return RESNET_PATH.name
    raise ValueError(f"Unsupported model target: {model_target}")


def predict_with_details(
    image: Image.Image,
    cnn: Any,
    vgg: Any,
    resnet: Any,
    model_target: str = "Weighted Ensemble",
) -> PredictionDetails:
    """Adapter that runs inference using existing model logic and records timing & class probabilities."""
    start_time = time.perf_counter()

    cnn_prob: float | None = None
    vgg_prob: float | None = None
    resnet_prob: float | None = None

    if model_target == "Weighted Ensemble":
        cnn_prob, vgg_prob, resnet_prob, prob_fake = predict(
            image, cnn, vgg, resnet
        )
    elif model_target == "Custom CNN":
        x = preprocess_image(image)
        prob_fake = float(cnn.predict(x, verbose=0)[0][0])
        cnn_prob = prob_fake
    elif model_target == "VGG16":
        x = preprocess_image(image)
        prob_fake = float(vgg.predict(x, verbose=0)[0][0])
        vgg_prob = prob_fake
    elif model_target == "ResNet50":
        x = preprocess_image(image)
        prob_fake = float(resnet.predict(x, verbose=0)[0][0])
        resnet_prob = prob_fake
    else:
        raise ValueError(f"Unsupported model target: {model_target}")

    elapsed = time.perf_counter() - start_time

    prob_fake = float(np.clip(prob_fake, 0.0, 1.0))
    prob_real = 1.0 - prob_fake
    predicted_label, confidence_pct = result_from_probability(prob_fake)
    predicted_index = CLASS_TO_INDEX[predicted_label]
    confidence = confidence_pct / 100.0

    return PredictionDetails(
        predicted_label=predicted_label,
        predicted_index=predicted_index,
        prob_real=prob_real,
        prob_fake=prob_fake,
        confidence=confidence,
        confidence_pct=confidence_pct,
        inference_time_sec=elapsed,
        cnn_prob=cnn_prob,
        vgg_prob=vgg_prob,
        resnet_prob=resnet_prob,
    )

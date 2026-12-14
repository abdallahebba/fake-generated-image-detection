"""Evaluation metrics calculation for Lab B using scikit-learn."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


@dataclass(frozen=True)
class TransformationMetrics:
    """Aggregated evaluation metrics for a single transformation condition."""

    transformation_key: str
    transformation_label: str
    num_images: int
    accuracy: float
    balanced_accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: list[list[int]]
    tn: int
    fp: int
    fn: int
    tp: int
    avg_confidence: float
    avg_confidence_pct: float
    avg_inference_time_sec: float
    avg_inference_time_ms: float
    prediction_flip_rate: float
    prediction_flip_rate_pct: float
    accuracy_drop: float
    accuracy_drop_pct: float
    warnings: list[str]

    def to_flat_dict(self) -> dict[str, object]:
        """Convert metrics into a tabular dict suitable for CSV/DataFrame export."""
        return {
            "transformation_key": self.transformation_key,
            "transformation": self.transformation_label,
            "num_images": self.num_images,
            "accuracy": round(self.accuracy, 6),
            "accuracy_pct": round(self.accuracy * 100.0, 2),
            "balanced_accuracy": round(self.balanced_accuracy, 6),
            "balanced_accuracy_pct": round(self.balanced_accuracy * 100.0, 2),
            "precision": round(self.precision, 6),
            "recall": round(self.recall, 6),
            "f1_score": round(self.f1_score, 6),
            "tn_real": self.tn,
            "fp_real_as_fake": self.fp,
            "fn_fake_as_real": self.fn,
            "tp_fake": self.tp,
            "avg_confidence": round(self.avg_confidence, 6),
            "avg_confidence_pct": round(self.avg_confidence_pct, 2),
            "avg_inference_time_ms": round(self.avg_inference_time_ms, 3),
            "prediction_flip_rate": round(self.prediction_flip_rate, 6),
            "prediction_flip_rate_pct": round(self.prediction_flip_rate_pct, 2),
            "accuracy_drop": round(self.accuracy_drop, 6),
            "accuracy_drop_pct": round(self.accuracy_drop_pct, 2),
        }


def compute_transformation_metrics(
    transformation_key: str,
    transformation_label: str,
    y_true: Sequence[int],
    y_pred: Sequence[int],
    confidences: Sequence[float],
    inference_times_sec: Sequence[float],
    baseline_pred: Sequence[int] | None = None,
    baseline_accuracy: float | None = None,
) -> TransformationMetrics:
    """Compute scikit-learn classification and robustness metrics for one condition.

    Class convention: 0 = REAL, 1 = FAKE (positive class for precision/recall/F1).
    """
    n = len(y_true)
    if n == 0:
        raise ValueError(
            f"Cannot compute metrics for '{transformation_key}': dataset is empty."
        )

    if not (
        len(y_pred) == n
        and len(confidences) == n
        and len(inference_times_sec) == n
    ):
        raise ValueError(
            "Input sequences y_true, y_pred, confidences, and inference_times_sec "
            "must all have the same length."
        )

    if baseline_pred is not None and len(baseline_pred) != n:
        raise ValueError(
            "baseline_pred must have the same length as y_true and y_pred."
        )

    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    conf_arr = np.asarray(confidences, dtype=float)
    time_arr = np.asarray(inference_times_sec, dtype=float)

    warnings: list[str] = []
    unique_true = set(np.unique(y_true_arr).tolist())
    if unique_true != {0, 1}:
        warnings.append(
            f"Only class index(es) {sorted(unique_true)} present in ground truth; "
            "some binary metrics reflect single-class evaluation."
        )

    acc = float(accuracy_score(y_true_arr, y_pred_arr))

    if len(unique_true) < 2:
        # balanced_accuracy_score warns on single-class y_true; fallback to accuracy cleanly
        bal_acc = acc
    else:
        bal_acc = float(balanced_accuracy_score(y_true_arr, y_pred_arr))

    prec = float(precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0))

    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    avg_conf = float(np.mean(conf_arr))
    avg_time_sec = float(np.mean(time_arr))

    if baseline_pred is None:
        flip_rate = 0.0
    else:
        base_arr = np.asarray(baseline_pred, dtype=int)
        flip_rate = float(np.mean(y_pred_arr != base_arr))

    if baseline_accuracy is None:
        acc_drop = 0.0
    else:
        acc_drop = float(baseline_accuracy - acc)

    return TransformationMetrics(
        transformation_key=transformation_key,
        transformation_label=transformation_label,
        num_images=n,
        accuracy=acc,
        balanced_accuracy=bal_acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        confusion_matrix=cm.tolist(),
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        avg_confidence=avg_conf,
        avg_confidence_pct=avg_conf * 100.0,
        avg_inference_time_sec=avg_time_sec,
        avg_inference_time_ms=avg_time_sec * 1000.0,
        prediction_flip_rate=flip_rate,
        prediction_flip_rate_pct=flip_rate * 100.0,
        accuracy_drop=acc_drop,
        accuracy_drop_pct=acc_drop * 100.0,
        warnings=warnings,
    )

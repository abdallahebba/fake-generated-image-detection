"""Visualization and comparison formatting helpers for Lab B."""

from __future__ import annotations

import altair as alt
import pandas as pd

from app.experiment_runner import DamageExperimentResult, results_to_dataframe


def build_comparison_table(experiment: DamageExperimentResult) -> pd.DataFrame:
    """Format a user-friendly comparison table of original vs transformed predictions."""
    raw_df = results_to_dataframe(experiment)
    if raw_df.empty:
        return raw_df

    status_labels: list[str] = []
    for idx, row in raw_df.iterrows():
        if idx == 0 and row["transformation_key"] == "original":
            status_labels.append("Baseline")
        elif bool(row["prediction_changed"]):
            status_labels.append("Changed (Flipped)")
        else:
            status_labels.append("Unchanged")

    display_df = pd.DataFrame(
        {
            "Transformation": raw_df["variant_label"],
            "Parameters": raw_df["parameters"],
            "Predicted Class": raw_df["predicted_class"],
            "Confidence (%)": raw_df["confidence_pct"].map(lambda v: f"{v:.2f}%"),
            "Delta vs Original": raw_df["confidence_delta_pct"].map(
                lambda v: f"{v:+.2f} pp"
            ),
            "REAL Prob (%)": raw_df["real_prob_pct"].map(lambda v: f"{v:.2f}%"),
            "FAKE Prob (%)": raw_df["fake_prob_pct"].map(lambda v: f"{v:.2f}%"),
            "Prediction Status": status_labels,
            "Inference Time (ms)": raw_df["inference_time_ms"].map(lambda v: f"{v:.1f}"),
        }
    )

    if experiment.ground_truth_label is not None:
        display_df["Matches Reference"] = raw_df["is_correct"].map(
            lambda flag: "Correct" if flag else "Incorrect"
        )

    return display_df


def build_confidence_chart(experiment: DamageExperimentResult) -> alt.Chart:
    """Create a confidence comparison bar chart with a baseline reference line."""
    df = results_to_dataframe(experiment)
    df["status"] = [
        "Baseline"
        if (i == 0 and key == "original")
        else ("Flipped" if changed else "Unchanged")
        for i, (key, changed) in enumerate(
            zip(df["transformation_key"], df["prediction_changed"])
        )
    ]

    order = df["variant_label"].tolist()
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("variant_label:N", sort=order, title="Image Version"),
            y=alt.Y(
                "confidence_pct:Q",
                scale=alt.Scale(domain=[0, 100]),
                title="Confidence (%)",
            ),
            color=alt.Color(
                "status:N",
                title="Status",
                scale=alt.Scale(
                    domain=["Baseline", "Unchanged", "Flipped"],
                    range=["#3b82f6", "#10b981", "#ef4444"],
                ),
            ),
            tooltip=[
                alt.Tooltip("variant_label:N", title="Version"),
                alt.Tooltip("predicted_class:N", title="Prediction"),
                alt.Tooltip("confidence_pct:Q", title="Confidence (%)", format=".2f"),
                alt.Tooltip("confidence_delta_pct:Q", title="Delta (pp)", format="+.2f"),
                alt.Tooltip("status:N", title="Status"),
            ],
        )
    )

    baseline_rule = (
        alt.Chart(pd.DataFrame({"baseline": [experiment.baseline_confidence_pct]}))
        .mark_rule(strokeDash=[5, 5], color="#94a3b8", size=2)
        .encode(y="baseline:Q")
    )

    return (bars + baseline_rule).properties(
        height=320,
        title="Confidence Comparison (Original vs Transformed)",
    )


def build_probability_chart(experiment: DamageExperimentResult) -> alt.Chart:
    """Create a side-by-side REAL vs FAKE probability chart with a 50% threshold line."""
    df = results_to_dataframe(experiment)
    order = df["variant_label"].tolist()

    melted = df.melt(
        id_vars=["variant_label", "predicted_class", "prediction_changed"],
        value_vars=["real_prob_pct", "fake_prob_pct"],
        var_name="class_metric",
        value_name="probability_pct",
    )
    melted["Class"] = melted["class_metric"].map(
        {"real_prob_pct": "REAL (%)", "fake_prob_pct": "FAKE (%)"}
    )

    bars = (
        alt.Chart(melted)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("variant_label:N", sort=order, title="Image Version"),
            xOffset="Class:N",
            y=alt.Y(
                "probability_pct:Q",
                scale=alt.Scale(domain=[0, 100]),
                title="Probability (%)",
            ),
            color=alt.Color(
                "Class:N",
                scale=alt.Scale(
                    domain=["REAL (%)", "FAKE (%)"],
                    range=["#10b981", "#f97316"],
                ),
            ),
            tooltip=[
                alt.Tooltip("variant_label:N", title="Version"),
                alt.Tooltip("Class:N", title="Class"),
                alt.Tooltip("probability_pct:Q", title="Probability (%)", format=".2f"),
                alt.Tooltip("predicted_class:N", title="Ensemble Output"),
            ],
        )
    )

    threshold_rule = (
        alt.Chart(pd.DataFrame({"threshold": [50.0]}))
        .mark_rule(strokeDash=[4, 4], color="#e2e8f0", size=1.5)
        .encode(y="threshold:Q")
    )

    return (bars + threshold_rule).properties(
        height=320,
        title="REAL vs FAKE Probability Distribution (50% Decision Threshold)",
    )


def build_inference_time_chart(experiment: DamageExperimentResult) -> alt.Chart:
    """Create an inference time comparison bar chart (milliseconds)."""
    df = results_to_dataframe(experiment)
    order = df["variant_label"].tolist()

    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#6366f1")
        .encode(
            x=alt.X("variant_label:N", sort=order, title="Image Version"),
            y=alt.Y("inference_time_ms:Q", title="Inference Time (ms)"),
            tooltip=[
                alt.Tooltip("variant_label:N", title="Version"),
                alt.Tooltip("inference_time_ms:Q", title="Time (ms)", format=".2f"),
                alt.Tooltip("inference_time_s:Q", title="Time (s)", format=".4f"),
            ],
        )
        .properties(
            height=280,
            title="Ensemble Inference Time Comparison",
        )
    )

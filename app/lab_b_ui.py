"""Streamlit UI for Lab B – Single Image Damage Lab."""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

from app.experiment_runner import (
    DamageExperimentResult,
    VariantPredictionRecord,
    results_to_csv_bytes,
    results_to_json_bytes,
    run_single_image_experiment,
)
from app.image_transformations import TRANSFORMATION_SPECS
from app.model_service import SUPPORTED_IMAGE_EXTENSIONS, validate_and_open_image
from app.visualization import (
    build_comparison_table,
    build_confidence_chart,
    build_inference_time_chart,
    build_probability_chart,
)

_SESSION_RESULT_KEY = "lab_b_experiment_result"
_SESSION_SIGNATURE_KEY = "lab_b_image_signature"


def _build_image_signature(uploaded_file: Any) -> str:
    """Create a lightweight signature for the currently uploaded file."""
    raw = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else b""
    digest = hashlib.sha256(raw).hexdigest()[:16]
    return f"{getattr(uploaded_file, 'name', 'image')}:{len(raw)}:{digest}"


def _render_transformation_controls() -> list[tuple[str, dict[str, Any]]]:
    """Render checkboxes and parameter controls for all transformations."""
    st.subheader("B. Transformation Selection")
    st.caption(
        "The unmodified Original Image is always evaluated as the baseline. "
        "Select one or more OpenCV transformations to test against it."
    )

    st.checkbox(
        "Original Image (Baseline — always included)",
        value=True,
        disabled=True,
        key="lab_b_cb_original",
    )

    selections: list[tuple[str, dict[str, Any]]] = []
    col_left, col_right = st.columns(2, gap="medium")

    with col_left:
        if st.checkbox(
            "Gaussian Blur",
            value=True,
            key="lab_b_cb_gaussian_blur",
            help=TRANSFORMATION_SPECS["gaussian_blur"].description,
        ):
            k_gauss = st.select_slider(
                "Gaussian Blur kernel size",
                options=[3, 5, 7, 9, 11, 15, 21],
                value=5,
                key="lab_b_param_gaussian_blur",
            )
            selections.append(("gaussian_blur", {"kernel_size": int(k_gauss)}))

        if st.checkbox(
            "Median Blur",
            value=True,
            key="lab_b_cb_median_blur",
            help=TRANSFORMATION_SPECS["median_blur"].description,
        ):
            k_med = st.select_slider(
                "Median Blur kernel size",
                options=[3, 5, 7, 9, 11, 15],
                value=5,
                key="lab_b_param_median_blur",
            )
            selections.append(("median_blur", {"kernel_size": int(k_med)}))

        if st.checkbox(
            "Gaussian Noise",
            value=True,
            key="lab_b_cb_gaussian_noise",
            help=TRANSFORMATION_SPECS["gaussian_noise"].description,
        ):
            sigma = st.slider(
                "Gaussian Noise intensity (sigma)",
                min_value=5,
                max_value=75,
                value=20,
                step=5,
                key="lab_b_param_gaussian_noise",
            )
            selections.append(
                ("gaussian_noise", {"noise_intensity": float(sigma), "seed": 42})
            )

        if st.checkbox(
            "JPEG Compression",
            value=True,
            key="lab_b_cb_jpeg",
            help=TRANSFORMATION_SPECS["jpeg_compression"].description,
        ):
            quality = st.slider(
                "JPEG quality (lower = heavier compression)",
                min_value=5,
                max_value=95,
                value=30,
                step=5,
                key="lab_b_param_jpeg",
            )
            selections.append(("jpeg_compression", {"quality": int(quality)}))

    with col_right:
        if st.checkbox(
            "Image Downscaling",
            value=True,
            key="lab_b_cb_downscale",
            help=TRANSFORMATION_SPECS["downscale"].description,
        ):
            scale = st.slider(
                "Downscale ratio",
                min_value=0.10,
                max_value=0.90,
                value=0.25,
                step=0.05,
                key="lab_b_param_downscale",
            )
            selections.append(("downscale", {"scale": float(scale)}))

        if st.checkbox(
            "Brightness Adjustment",
            value=True,
            key="lab_b_cb_brightness",
            help=TRANSFORMATION_SPECS["brightness"].description,
        ):
            factor = st.slider(
                "Brightness factor (< 1 darkens, > 1 brightens)",
                min_value=0.30,
                max_value=2.00,
                value=1.35,
                step=0.05,
                key="lab_b_param_brightness",
            )
            selections.append(("brightness", {"brightness_factor": float(factor)}))

        if st.checkbox(
            "Center Crop and Resize",
            value=True,
            key="lab_b_cb_center_crop",
            help=TRANSFORMATION_SPECS["center_crop"].description,
        ):
            crop_pct = st.slider(
                "Center area retained (%)",
                min_value=30,
                max_value=95,
                value=70,
                step=5,
                key="lab_b_param_center_crop",
            )
            selections.append(("center_crop", {"crop_percent": float(crop_pct)}))

    return selections


def _render_gallery_card(
    record: VariantPredictionRecord,
    is_baseline: bool,
    has_ground_truth: bool,
) -> None:
    """Render one image card in the Visual Results gallery."""
    with st.container(border=True):
        st.image(record.image, use_container_width=True)
        st.markdown(f"**{record.transformation_name}**")
        st.caption(record.parameters)

        if is_baseline:
            st.info(f"Baseline: **{record.predicted_class}** ({record.confidence_pct:.2f}%)")
        elif record.prediction_changed:
            st.error(
                f"FLIPPED to **{record.predicted_class}** ({record.confidence_pct:.2f}%)"
            )
        else:
            st.success(
                f"Unchanged: **{record.predicted_class}** ({record.confidence_pct:.2f}%)"
            )

        prob_col1, prob_col2 = st.columns(2)
        prob_col1.metric("REAL", f"{record.real_prob_pct:.1f}%")
        prob_col2.metric("FAKE", f"{record.fake_prob_pct:.1f}%")

        st.caption(
            f"Delta vs Original: {record.confidence_delta_pct:+.2f} pp • "
            f"Time: {record.inference_time_ms:.1f} ms"
        )

        if has_ground_truth and record.is_correct is not None:
            verdict = "Matches reference" if record.is_correct else "Differs from reference"
            st.caption(f"Reference check: **{verdict}**")


def _render_results(experiment: DamageExperimentResult) -> None:
    """Render Visual Results Gallery and Comparison Dashboard."""
    st.divider()
    st.subheader("D. Visual Results — Comparison Gallery")

    has_gt = experiment.ground_truth_label is not None
    cols_per_row = 3
    records = experiment.records

    for start in range(0, len(records), cols_per_row):
        row_records = records[start : start + cols_per_row]
        cols = st.columns(cols_per_row, gap="medium")
        for idx, record in enumerate(row_records):
            with cols[idx]:
                is_baseline = (start + idx) == 0 and record.transformation_key == "original"
                _render_gallery_card(record, is_baseline=is_baseline, has_ground_truth=has_gt)

    st.divider()
    st.subheader("E. Comparison Dashboard")

    avg_ms = sum(r.inference_time_ms for r in records) / max(1, len(records))
    total_ms = sum(r.inference_time_ms for r in records)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Original Prediction",
        experiment.baseline_predicted_class,
        f"{experiment.baseline_confidence_pct:.2f}% confidence",
    )
    m2.metric("Versions Evaluated", str(experiment.total_variants_tested))
    m3.metric(
        "Prediction Flips",
        str(experiment.prediction_flips_count),
        "vs Original" if experiment.prediction_flips_count else "All unchanged",
    )
    m4.metric("Avg Inference Time", f"{avg_ms:.1f} ms", f"Total: {total_ms:.0f} ms")

    if experiment.flipped_records:
        flipped_names = ", ".join(
            f"**{rec.variant_label}** ({experiment.baseline_predicted_class} → {rec.predicted_class})"
            for rec in experiment.flipped_records
        )
        st.warning(f"Transformations that flipped the prediction: {flipped_names}")
    else:
        st.success(
            "None of the tested transformations flipped the original prediction "
            f"(**{experiment.baseline_predicted_class}**)."
        )

    st.markdown("#### Original vs Transformed Prediction Comparison")
    comparison_df = build_comparison_table(experiment)
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    chart_col1, chart_col2 = st.columns(2, gap="large")
    with chart_col1:
        st.altair_chart(build_confidence_chart(experiment), use_container_width=True)
    with chart_col2:
        st.altair_chart(build_probability_chart(experiment), use_container_width=True)

    st.altair_chart(build_inference_time_chart(experiment), use_container_width=True)

    st.markdown("#### Export Report")
    stem = experiment.image_name.rsplit(".", 1)[0] or "image"
    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="Download CSV Report",
            data=results_to_csv_bytes(experiment),
            file_name=f"damage_lab_{stem}.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="Download JSON Report",
            data=results_to_json_bytes(experiment),
            file_name=f"damage_lab_{stem}.json",
            mime="application/json",
            use_container_width=True,
        )


def render_image_damage_lab(cnn_model: Any, vgg_model: Any, resnet_model: Any) -> None:
    """Render the dedicated Image Damage Lab section inside Streamlit."""
    st.header("Image Damage Lab")
    st.write(
        "Upload **one image**, apply OpenCV image distortions in memory, and observe "
        "how the existing three-model ensemble reacts to each transformation."
    )

    st.subheader("A. Image Upload")
    uploaded_file = st.file_uploader(
        "Upload a single image for damage testing",
        type=list(SUPPORTED_IMAGE_EXTENSIONS),
        help="Supported formats: JPG, JPEG, PNG, and WEBP",
        key="lab_b_uploader",
    )

    if uploaded_file is None:
        st.info("Upload one image above to start configuring transformations.")
        return

    signature = _build_image_signature(uploaded_file)
    if st.session_state.get(_SESSION_SIGNATURE_KEY) != signature:
        st.session_state[_SESSION_SIGNATURE_KEY] = signature
        st.session_state.pop(_SESSION_RESULT_KEY, None)

    try:
        original_image = validate_and_open_image(uploaded_file)
    except ValueError as err:
        st.error(str(err))
        return

    preview_col, meta_col = st.columns([1, 1], gap="large")
    with preview_col:
        st.image(original_image, caption=f"Original: {uploaded_file.name}", use_container_width=True)
    with meta_col:
        st.write(f"**Filename:** `{uploaded_file.name}`")
        st.write(f"**Dimensions:** `{original_image.width} × {original_image.height}` pixels")
        gt_choice = st.selectbox(
            "Optional: Actual label for this single image",
            options=["Unknown / Not specified", "REAL", "FAKE"],
            index=0,
            key="lab_b_ground_truth",
            help=(
                "Optional single-image reference label. When set, each prediction "
                "shows whether it matches your reference."
            ),
        )
        ground_truth = None if gt_choice.startswith("Unknown") else gt_choice

    st.divider()
    selections = _render_transformation_controls()

    st.divider()
    st.subheader("C. Run Experiment")
    if not selections:
        st.info(
            "No distortions selected — clicking **Run Damage Experiment** will evaluate "
            "the Original Image baseline only."
        )

    run_clicked = st.button(
        "Run Damage Experiment",
        type="primary",
        use_container_width=True,
        key="lab_b_run_button",
    )

    if run_clicked:
        progress_bar = st.progress(0.0, text="Preparing single-image experiment...")
        status_text = st.empty()

        def _on_progress(step: int, total: int, label: str) -> None:
            progress_bar.progress(
                min(step / max(1, total), 1.0),
                text=f"Running ensemble ({step}/{total}): {label}",
            )
            status_text.caption(f"Evaluating: **{label}**")

        try:
            experiment = run_single_image_experiment(
                original_image=original_image,
                image_name=uploaded_file.name,
                selected_transformations=selections,
                models=(cnn_model, vgg_model, resnet_model),
                ground_truth_label=ground_truth,
                progress_callback=_on_progress,
            )
            st.session_state[_SESSION_RESULT_KEY] = experiment
            progress_bar.progress(1.0, text="Damage experiment complete!")
            status_text.empty()
        except Exception as exc:
            progress_bar.empty()
            status_text.empty()
            st.error(f"Experiment failed: {exc}")
            return

    cached_experiment: DamageExperimentResult | None = st.session_state.get(
        _SESSION_RESULT_KEY
    )
    if cached_experiment is not None:
        _render_results(cached_experiment)

"""Streamlit UI for Lab B — Image Damage Lab."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

from dataset_loader import discover_candidate_datasets, inspect_dataset_directory
from experiment_runner import DEFAULT_EXPERIMENTS_DIR, ExperimentResult, run_experiment
from image_transformations import TRANSFORMATION_SPECS
from model_service import BASE_DIR, MODEL_TARGETS
from visualization import (
    plot_accuracy_comparison,
    plot_accuracy_drop,
    plot_confidence_comparison,
    plot_confusion_matrices,
    plot_flip_rate,
    plot_transformation_gallery,
)


def _render_matplotlib_chart(fig: plt.Figure) -> None:
    """Render a Matplotlib figure in Streamlit and close it to prevent memory leaks."""
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _select_dataset_section() -> Path | None:
    """Render dataset path selection and live folder validation."""
    st.subheader("1. Evaluation Dataset")

    candidates = discover_candidate_datasets(BASE_DIR)
    options: list[str] = []
    label_to_path: dict[str, Path] = {}

    for path in candidates:
        try:
            rel = path.relative_to(BASE_DIR)
            display = f"{rel} (auto-discovered)"
        except ValueError:
            display = f"{path.name} ({path})"
        options.append(display)
        label_to_path[display] = path

    custom_option = "Enter custom dataset path..."
    options.append(custom_option)

    selected_option = st.selectbox(
        "Choose evaluation dataset folder (must contain REAL/ and FAKE/ subfolders)",
        options=options,
        index=0,
        key="lab_b_dataset_option",
    )

    if selected_option == custom_option:
        raw_path = st.text_input(
            "Dataset directory path (relative to repo root or full path)",
            value="",
            placeholder="e.g. data/test or ../test",
            key="lab_b_custom_dataset_path",
        ).strip()
        if not raw_path:
            st.info(
                "Provide a folder containing `REAL/` and `FAKE/` subdirectories "
                "from a held-out evaluation or test split."
            )
            return None
        candidate_path = Path(raw_path)
        if not candidate_path.is_absolute():
            candidate_path = (BASE_DIR / candidate_path).resolve()
    else:
        candidate_path = label_to_path[selected_option]

    try:
        info = inspect_dataset_directory(candidate_path)
    except Exception as exc:
        st.error(f"Dataset error: {exc}")
        return None

    counts = info["counts"]
    col1, col2, col3 = st.columns(3)
    col1.metric("REAL Images Found", f"{counts['REAL']:,}")
    col2.metric("FAKE Images Found", f"{counts['FAKE']:,}")
    col3.metric("Total Supported", f"{info['total_supported']:,}")

    if info["unsupported_count"]:
        st.caption(
            f"Note: {info['unsupported_count']} non-image/unsupported file(s) "
            "in the folder will be skipped automatically."
        )

    for warning in info["warnings"]:
        st.warning(warning)

    return candidate_path


def _configure_transformations_section() -> list[tuple[str, dict[str, Any]]]:
    """Render checkboxes and parameter controls for all Lab B transformations."""
    st.subheader("2. Transformations & Parameters")
    st.caption(
        "**Original (Baseline)** is always included automatically so accuracy drop "
        "and prediction flip rate can be measured against unperturbed images."
    )

    selected: list[tuple[str, dict[str, Any]]] = [("original", {})]

    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        if st.checkbox(
            TRANSFORMATION_SPECS["gaussian_blur"].label,
            value=True,
            key="lab_b_use_gaussian_blur",
        ):
            k_gauss = st.select_slider(
                "Gaussian Blur kernel size",
                options=[3, 5, 7, 9, 11],
                value=5,
                key="lab_b_gauss_kernel",
            )
            sigma = st.slider(
                "Gaussian Blur sigma (0 = auto from kernel)",
                min_value=0.0,
                max_value=5.0,
                value=0.0,
                step=0.5,
                key="lab_b_gauss_sigma",
            )
            selected.append(
                ("gaussian_blur", {"kernel_size": k_gauss, "sigma": sigma})
            )

        if st.checkbox(
            TRANSFORMATION_SPECS["median_blur"].label,
            value=True,
            key="lab_b_use_median_blur",
        ):
            k_med = st.select_slider(
                "Median Blur kernel size",
                options=[3, 5, 7, 9],
                value=5,
                key="lab_b_median_kernel",
            )
            selected.append(("median_blur", {"kernel_size": k_med}))

        if st.checkbox(
            TRANSFORMATION_SPECS["gaussian_noise"].label,
            value=True,
            key="lab_b_use_gaussian_noise",
        ):
            noise_std = st.slider(
                "Gaussian Noise intensity (std dev, pixel scale 0-255)",
                min_value=5.0,
                max_value=75.0,
                value=25.0,
                step=5.0,
                key="lab_b_noise_std",
            )
            selected.append(("gaussian_noise", {"noise_std": noise_std}))

        if st.checkbox(
            TRANSFORMATION_SPECS["jpeg_compression"].label,
            value=True,
            key="lab_b_use_jpeg",
        ):
            quality = st.slider(
                "JPEG quality (lower = heavier compression artifacts)",
                min_value=5,
                max_value=95,
                value=30,
                step=5,
                key="lab_b_jpeg_quality",
            )
            selected.append(("jpeg_compression", {"quality": quality}))

    with col_right:
        if st.checkbox(
            TRANSFORMATION_SPECS["downscale"].label,
            value=True,
            key="lab_b_use_downscale",
        ):
            scale = st.slider(
                "Downscale factor",
                min_value=0.15,
                max_value=0.95,
                value=0.50,
                step=0.05,
                key="lab_b_downscale_factor",
            )
            selected.append(("downscale", {"scale": round(scale, 2)}))

        if st.checkbox(
            TRANSFORMATION_SPECS["brightness"].label,
            value=True,
            key="lab_b_use_brightness",
        ):
            brightness_factor = st.slider(
                "Brightness multiplier (<1 darker, >1 brighter)",
                min_value=0.3,
                max_value=2.0,
                value=1.4,
                step=0.1,
                key="lab_b_brightness_factor",
            )
            selected.append(
                ("brightness", {"brightness_factor": round(brightness_factor, 2)})
            )

        if st.checkbox(
            TRANSFORMATION_SPECS["center_crop_resize"].label,
            value=True,
            key="lab_b_use_crop",
        ):
            crop_percent = st.slider(
                "Center Crop percentage (% of width & height retained)",
                min_value=30,
                max_value=95,
                value=70,
                step=5,
                key="lab_b_crop_percent",
            )
            selected.append(
                ("center_crop_resize", {"crop_percent": crop_percent})
            )

    return selected


def _render_results_section(result: ExperimentResult) -> None:
    """Display metrics, visualizations, sample gallery, and CSV/JSON exports."""
    st.divider()
    st.subheader("Experiment Results")

    info = result.dataset_info
    meta1, meta2, meta3, meta4 = st.columns(4)
    meta1.metric("Experiment ID", result.experiment_id)
    meta2.metric("Model Evaluated", result.model_target)
    meta3.metric(
        "Images Evaluated",
        f"{info['evaluated_total']}",
        f"REAL {info['evaluated_counts']['REAL']} • FAKE {info['evaluated_counts']['FAKE']}",
    )
    meta4.metric("Skipped Invalid", f"{info['skipped_invalid_count']}")

    st.caption(
        f"Timestamp (UTC): `{result.timestamp_utc}` • "
        f"Model ID: `{result.model_identifier}` • "
        f"Dataset: `{info['dataset_name']}`"
    )
    if result.output_dir is not None:
        st.caption(f"Saved experiment outputs to `{result.output_dir}`")

    for warning in result.warnings:
        st.warning(warning)

    # Summary Table
    display_cols = [
        "transformation",
        "parameters",
        "num_images",
        "accuracy_pct",
        "balanced_accuracy_pct",
        "precision",
        "recall",
        "f1_score",
        "avg_confidence_pct",
        "prediction_flip_rate_pct",
        "accuracy_drop_pct",
        "avg_inference_time_ms",
    ]
    st.dataframe(
        result.summary_df[display_cols],
        use_container_width=True,
        hide_index=True,
    )

    # Export Buttons
    exp_col1, exp_col2, exp_col3 = st.columns(3)
    with exp_col1:
        st.download_button(
            "Download Summary Metrics (CSV)",
            data=result.summary_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{result.experiment_id}_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col2:
        st.download_button(
            "Download Per-Image Predictions (CSV)",
            data=result.predictions_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{result.experiment_id}_predictions.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with exp_col3:
        if result.output_dir is not None and (result.output_dir / "summary.json").exists():
            json_bytes = (result.output_dir / "summary.json").read_bytes()
            st.download_button(
                "Download Full Report (JSON)",
                data=json_bytes,
                file_name=f"{result.experiment_id}_summary.json",
                mime="application/json",
                use_container_width=True,
            )

    charts_tab, gallery_tab, predictions_tab = st.tabs(
        [
            "Robustness Charts & Confusion Matrices",
            "Sample Original vs. Transformed Inspector",
            "Per-Image Predictions",
        ]
    )

    with charts_tab:
        c1, c2 = st.columns(2)
        with c1:
            _render_matplotlib_chart(plot_accuracy_comparison(result.summary_df))
            _render_matplotlib_chart(plot_confidence_comparison(result.summary_df))
        with c2:
            _render_matplotlib_chart(plot_accuracy_drop(result.summary_df))
            _render_matplotlib_chart(plot_flip_rate(result.summary_df))

        st.subheader("Confusion Matrices (0 = REAL, 1 = FAKE)")
        _render_matplotlib_chart(plot_confusion_matrices(result.summary_metrics))

    with gallery_tab:
        if not result.sample_previews:
            st.info("No sample image previews were captured for this run.")
        else:
            preview_labels = [
                f"{idx + 1}. {p.sample.image_id} (True: {p.sample.true_label})"
                for idx, p in enumerate(result.sample_previews)
            ]
            chosen_idx = st.selectbox(
                "Select sample image to inspect",
                options=list(range(len(preview_labels))),
                format_func=lambda idx: preview_labels[idx],
                key="lab_b_preview_select",
            )
            preview = result.sample_previews[chosen_idx]
            _render_matplotlib_chart(plot_transformation_gallery(preview))

    with predictions_tab:
        filter_transform = st.selectbox(
            "Filter by transformation",
            options=["All"] + result.summary_df["transformation"].tolist(),
            key="lab_b_filter_transform",
        )
        df_view = result.predictions_df
        if filter_transform != "All":
            df_view = df_view[df_view["transformation"] == filter_transform]
        st.dataframe(df_view, use_container_width=True, hide_index=True)


def render_image_damage_lab(cnn_model: Any, vgg_model: Any, resnet_model: Any) -> None:
    """Render the complete Image Damage Lab (Lab B) workflow inside Streamlit."""
    st.markdown(
        """
        <div class="hero">
            <h1>🧪 Image Damage Lab (Lab B)</h1>
            <p>
                Evaluate how robust the existing trained AI Image Detector is when
                held-out evaluation images undergo OpenCV blur, noise, compression,
                resizing, brightness, and cropping transformations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataset_path = _select_dataset_section()

    st.subheader("Experiment Settings")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        model_target = st.selectbox(
            "Model Target",
            options=list(MODEL_TARGETS),
            index=0,
            key="lab_b_model_target",
        )
    with s2:
        sample_choice = st.selectbox(
            "Evaluation Sample Size",
            options=[20, 50, 100, 250, 500, "All"],
            index=1,
            help="Uses deterministic balanced sampling across REAL and FAKE.",
            key="lab_b_sample_size",
        )
        max_samples = None if sample_choice == "All" else int(sample_choice)
    with s3:
        seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=99999,
            value=42,
            step=1,
            key="lab_b_seed",
        )
    with s4:
        save_samples = st.checkbox(
            "Save sample PNGs to disk",
            value=False,
            help="Saves only a few preview samples in experiments/ (never duplicates full datasets).",
            key="lab_b_save_samples",
        )

    transform_configs = _configure_transformations_section()

    if len(transform_configs) == 1:
        st.info(
            "Select at least one image transformation in addition to the Original baseline."
        )

    run_clicked = st.button(
        "🚀 Start Robustness Experiment",
        type="primary",
        use_container_width=True,
        disabled=dataset_path is None,
        key="lab_b_run_button",
    )

    if run_clicked and dataset_path is not None:
        progress_bar = st.progress(0.0, text="Preparing evaluation dataset...")
        status_placeholder = st.empty()

        def _on_progress(done: int, total: int, message: str) -> None:
            ratio = min(1.0, done / max(1, total))
            progress_bar.progress(ratio, text=message)
            status_placeholder.caption(message)

        try:
            with st.spinner("Running Image Damage Lab experiment..."):
                result = run_experiment(
                    dataset_dir=dataset_path,
                    transform_configs=transform_configs,
                    cnn=cnn_model,
                    vgg=vgg_model,
                    resnet=resnet_model,
                    model_target=model_target,
                    max_samples=max_samples,
                    seed=int(seed),
                    output_root=DEFAULT_EXPERIMENTS_DIR,
                    save_sample_images=save_samples,
                    progress_callback=_on_progress,
                )
            st.session_state["lab_b_result"] = result
            progress_bar.progress(1.0, text="Experiment completed.")
            status_placeholder.success(
                f"Completed experiment `{result.experiment_id}` across "
                f"{len(result.summary_metrics)} condition(s)."
            )
        except Exception as exc:
            st.error(f"Experiment failed: {exc}")

    stored_result: ExperimentResult | None = st.session_state.get("lab_b_result")
    if stored_result is not None:
        _render_results_section(stored_result)

# Fake & AI-Generated Image Detection

A deep learning project for detecting whether an image is **Real** or **AI-Generated** using multiple convolutional neural networks and a weighted ensemble model.

The project includes a custom CNN and two transfer learning models: **VGG16** and **ResNet50**. The three models are combined using a weighted ensemble to improve the final prediction.

---

## 🚀 Project Overview

The system takes an input image, preprocesses it to **224×224**, runs it through three trained deep learning models, and combines their predictions to produce the final classification.

### Models

- Custom CNN
- VGG16 Transfer Learning
- ResNet50 Transfer Learning
- Weighted Ensemble

### Ensemble Weights

| Model | Weight |
|---|---:|
| Custom CNN | 20% |
| VGG16 | 30% |
| ResNet50 | 50% |

ResNet50 receives the highest weight because it achieved the best individual performance on the test set.

---

## 📊 Dataset

The dataset is a combination of **CIFAKE** and an **Artwork** dataset.

### Dataset Distribution

| Class | CIFAKE | Artwork | Total |
|---|---:|---:|---:|
| REAL | 10,000 | 1,705 | 11,705 |
| FAKE | 10,000 | 1,721 | 11,721 |
| **Total** | **20,000** | **3,426** | **23,426** |

The data was split using a stratified:

- 70% Training
- 15% Validation
- 15% Testing

---

## 🧠 Preprocessing

All images are processed using the following pipeline:

1. Convert image to RGB
2. Resize to `224 × 224`
3. Normalize pixel values by dividing by `255`
4. Feed the processed image to the trained models

No additional image generation or augmentation was used in the final preprocessing pipeline.

---

## 📈 Model Performance

### Individual Models

| Model | Test Accuracy |
|---|---:|
| Custom CNN | **93.77%** |
| VGG16 | **93.60%** |
| ResNet50 | **95.25%** |
| **Weighted Ensemble** | **96.56%** |

The weighted ensemble achieved the highest accuracy on the test set.

---

## 🔗 Ensemble

The final prediction is calculated from the probability produced by each model:

```text
Ensemble Probability =
    0.20 × CNN Probability
  + 0.30 × VGG16 Probability
  + 0.50 × ResNet50 Probability
```

---

## 🧪 Lab B — Image Damage Lab (Robustness Evaluation)

**Image Damage Lab (Lab B)** extends the existing AI Image Detector to measure how robust the trained models (`CustomCNN.keras`, `VGG16_transfer_best.keras`, `ResNet50_transfer_best.keras`, and their Weighted Ensemble) are when held-out evaluation images undergo common image corruptions and post-processing transformations.

### How It Works

1. **Non-destructive in-memory pipeline**: Original evaluation images are never modified, and large datasets are never duplicated on disk. Each loaded image is transformed in memory using OpenCV (`cv2`), converted back to RGB, and passed directly through the existing `224 × 224` `/ 255.0` preprocessing and prediction pipeline (`app/model_service.py`).
2. **Consistent baseline comparison**: Every experiment evaluates the exact same balanced image subset and ground-truth labels across **Original (Baseline)** and all selected transformations.
3. **Traceable experiment outputs**: Results are stored in `experiments/<experiment_id>/` as `summary.csv`, `predictions.csv`, and `summary.json` (and can also be downloaded directly from the UI as CSV or JSON).

### Supported Transformations

| Transformation | Description | Configurable Parameters |
|---|---|---|
| **Original (Baseline)** | Unmodified evaluation images used as reference | — |
| **Gaussian Blur** | Smooths high-frequency details using an OpenCV Gaussian kernel | `kernel_size` (odd >= 1), `sigma` |
| **Median Blur** | Non-linear median filter suppressing fine textures and impulse noise | `kernel_size` (odd >= 3) |
| **Gaussian Noise** | Adds zero-mean Gaussian pixel noise (`N(0, std²)`) | `noise_std`, deterministic `seed` |
| **JPEG Compression** | Re-encodes and decodes via OpenCV JPEG codec | `quality` (1–100) |
| **Image Resizing / Downscaling** | Downscales spatial resolution using `cv2.INTER_AREA` | `scale` (`0.0 < scale <= 1.0`) |
| **Brightness Adjustment** | Scales pixel intensities via `cv2.convertScaleAbs` | `brightness_factor` (`>= 0.0`) |
| **Center Crop & Resize** | Crops the central percentage of width/height and resizes back to original size | `crop_percent` (`1–100`) |

### Required Evaluation Dataset Structure

Lab B expects a held-out evaluation/test directory containing `REAL` and `FAKE` subfolders (case-insensitive) with `.jpg`, `.jpeg`, `.png`, `.webp`, or `.bmp` images:

```text
evaluation_dataset/
├── REAL/
│   ├── image_001.jpg
│   └── ...
└── FAKE/
    ├── image_002.jpg
    └── ...
```

- **Avoid data leakage**: Use a held-out test or evaluation dataset—never use training data to claim generalization performance.
- Corrupted or unsupported files are skipped gracefully and logged in the experiment summary.

### Interpreting the Metrics

- **Accuracy & Balanced Accuracy**: Overall and class-balanced classification accuracy (`0 = REAL`, `1 = FAKE`).
- **Precision, Recall & F1-Score**: Computed with `FAKE` (`1`) as the positive class using `scikit-learn`.
- **Confusion Matrix**: `[[TN, FP], [FN, TP]]` showing `REAL` vs. `FAKE` errors for each condition.
- **Average Confidence**: Mean predicted probability of the chosen class across evaluated images.
- **Average Inference Time (ms)**: Mean model prediction latency per image.
- **Prediction Flip Rate (%)**: Percentage of images whose predicted class changed after applying a transformation compared to their Original baseline prediction.
- **Accuracy Drop (pp)**: Baseline accuracy minus transformed accuracy (in percentage points). Positive values indicate performance degradation under that transformation.

> **Important Limitation**: Lab B measures model robustness on the specific held-out dataset and transformation parameters evaluated. Strong results on one test set do **not** guarantee that the model can detect every AI-generated image or withstand unseen generators or adversarial attacks.

### Installation & Setup

1. Ensure the three trained model files are present in `models/`:
   - `models/CustomCNN.keras`
   - `models/VGG16_transfer_best.keras`
   - `models/ResNet50_transfer_best.keras`
2. Install dependencies:

```bash
pip install -r requirements.txt
```

### Running the Application & Lab B

Start the Streamlit app from the repository root:

```bash
streamlit run app/app.py
```

In the sidebar under **Navigation**, switch between:
- **AI Image Detector** — single-image upload and ensemble classification.
- **Image Damage Lab** — configure dataset path, sample size, model target, and transformations; run robustness experiments; inspect charts, confusion matrices, and side-by-side sample previews; and export CSV/JSON reports.

### Running Tests

```bash
pytest -v tests/
```

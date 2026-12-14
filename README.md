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

## 🧪 Lab B – Single Image Damage Lab

In addition to the standard **AI Image Detector** tab, the Streamlit application includes the **Image Damage Lab** for interactive single-image experimentation. You upload **one image**, apply OpenCV image distortions in memory, and observe how the existing three-model ensemble responds to each modified version compared with the unmodified original baseline.

### Workflow

1. **Upload One Image**: Open the **Image Damage Lab** tab and upload a single `JPG`, `JPEG`, `PNG`, or `WEBP` image. Corrupted or unreadable files are rejected automatically. Optionally select a reference ground-truth label (`REAL` or `FAKE`) for that single image.
2. **Select Transformations & Parameters**: The **Original Image** is always included as the baseline. Use the checkboxes and parameter sliders to configure any combination of the OpenCV transformations:
   - **Original Image** — Unmodified baseline.
   - **Gaussian Blur** — Configurable odd kernel size (`3` to `21`).
   - **Median Blur** — Configurable odd kernel size (`3` to `15`).
   - **Gaussian Noise** — Configurable noise intensity (`sigma`, `5` to `75`).
   - **JPEG Compression** — In-memory JPEG re-encoding at configurable quality (`5` to `95`).
   - **Image Downscaling** — Downscales resolution by a configurable ratio (`0.10` to `0.90`) and restores original dimensions.
   - **Brightness Adjustment** — Multiplicative brightness factor (`0.30` to `2.00`).
   - **Center Crop and Resize** — Crops the center percentage (`30%` to `95%`) and resizes back to original dimensions.
3. **Run the Experiment**: Click **Run Damage Experiment**. All transformations are generated in memory without altering your uploaded image or saving image copies to disk, and each version runs through the exact same `224 × 224` preprocessing and `0.20 / 0.30 / 0.50` weighted ensemble.
4. **Interpret Prediction Changes**:
   - **Visual Comparison Gallery**: Inspect every image side by side with its predicted class (`REAL` / `FAKE`), confidence percentage, `REAL` and `FAKE` probabilities, inference time, and a clear badge indicating whether the prediction **flipped** or stayed **unchanged** relative to the original image.
   - **Comparison Dashboard**: Review the prediction change summary, comparison table, Confidence Comparison chart, `REAL` vs `FAKE` Probability chart (with 50% decision threshold), and Inference Time chart.
5. **Export Results**: Click **Download CSV Report** or **Download JSON Report** to save the experiment metadata and per-transformation prediction metrics.

---

## ▶️ Running the Application & Tests

Install dependencies:

```bash
pip install -r requirements.txt
```

Launch the Streamlit application:

```bash
streamlit run app/app.py
```

Run the test suite:

```bash
pytest -v
```


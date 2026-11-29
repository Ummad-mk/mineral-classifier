# Mineral Classification System

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ummad-mk/mineral-classifier/blob/main/Mineral_Classification_System.ipynb)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ummad-mk-mineral-classifier.streamlit.app/)
[![Dataset](https://img.shields.io/badge/HuggingFace-Nech--C%2Fmineralimage5K--98-yellow)](https://huggingface.co/datasets/Nech-C/mineralimage5K-98)

An end-to-end Machine Learning system for automated mineral specimen identification from unstructured image data, built for **Machine Learning Fundamentals (AIC354)** at **COMSATS University Islamabad, Lahore Campus**.

- **Author:** Muhammad Ummad Malik (`FA24-BSE-094`)
- **Instructor:** Dr. Rao Muhammad Adeel Nawab
- **Live Web Application:** [ummad-mk-mineral-classifier.streamlit.app](https://ummad-mk-mineral-classifier.streamlit.app/)
- **Dataset:** [`Nech-C/mineralimage5K-98`](https://huggingface.co/datasets/Nech-C/mineralimage5K-98)

---

## System Overview

This project implements and benchmarks **six classical Machine Learning algorithms** on unstructured mineral photography across two complementary workflows:

| Workflow | Scope | Feature Representation | Top Classifier |
| :--- | :--- | :--- | :--- |
| **Full Benchmark ([Notebook](Mineral_Classification_System.ipynb))** | **98 classes**, `18,326` real images (`12,828` train / `2,749` val / `2,749` test) | `2,151-D` Hybrid (**ResNet50 `2,048-D`** + **`103-D`** optical/luster) → `PCA(128)` | **Logistic Regression** (`50%` Acc, `0.39` Macro F1; `1.02%` random baseline) |
| **Live Web App ([`app.py`](app.py))** | **15 core minerals**, lightweight real-time inference | `103-D` Optical, Chromatic, Metallic-Luster & Texture Features | **Logistic Regression** (with live switcher across all 6 models) |

### Six Machine Learning Algorithms Evaluated
1. **Logistic Regression**
2. **Random Forest Classifier**
3. **Support Vector Machine (`LinearSVC` / `SVC`)**
4. **Gaussian Naive Bayes**
5. **K-Nearest Neighbors (`KNN`)**
6. **XGBoost Classifier**

---

## Feature Engineering (`103-D` Optical & Luster Extractor)

Implemented in [`feature_extractor.py`](feature_extractor.py) to capture diagnostic mineralogical properties from specimen images:
- **Global Color Moments (`15-D`):** Mean, standard deviation, and skewness across RGB and HSV channels.
- **Center-Specimen Statistics (`18-D`):** Inner `64×64` crop RGB & HSV mean, standard deviation, and median to isolate the specimen from background mounting.
- **Chromatic & Metallic-Luster Ratios (`8-D`):** `R/G`, `R/B`, `G/B` ratios, brightness percentiles (`P10`, `P90`, contrast), specular highlight fraction, and high-saturation fraction.
- **Fine-Grained HSV Histograms (`44-D`):** `24` Hue + `10` Saturation + `10` Value bins.
- **Texture & Edge Roughness (`6-D`):** Sobel gradient magnitude and Laplacian variance across full and center-cropped regions.
- **Spatial Layout (`12-D`):** `2×2` quadrant RGB channel means.

In the full 98-class Google Colab notebook, these `103-D` features are concatenated with **ResNet50 (`2,048-D`)** deep embeddings (`2,151-D` total) and compressed with **`PCA(128)`** for fast multi-class training.

---

## Repository Structure

```text
mineral-classifier/
├── Mineral_Classification_System.ipynb   # Full 98-class Google Colab notebook (ResNet50 + 103-D + PCA)
├── app.py                                # Streamlit web application with live 6-model switcher
├── train_and_evaluate.py                 # Lightweight CLI training & benchmarking pipeline (15 classes)
├── feature_extractor.py                  # 103-D optical, luster, and texture feature extractor
├── mineral_knowledge.py                  # Mineralogical metadata (formula, Mohs hardness, crystal system, luster)
├── generate_notebook.py                  # Reproducible generator script for the Colab notebook
├── requirements.txt                      # Python dependencies for local & Streamlit Cloud deployment
├── .streamlit/config.toml                # Streamlit UI theme configuration
├── models/                               # Serialized classifiers, scaler, encoder, and benchmark plots
│   ├── best_mineral_classifier.pkl
│   ├── all_models.pkl
│   ├── scaler.pkl
│   ├── label_encoder.pkl
│   ├── mineral_classes.json
│   ├── model_comparison.json
│   ├── model_comparison.png
│   └── confusion_matrix.png
└── samples/                              # Reference mineral specimen images for quick testing
```

---

## Quick Start

### 1. Run the Full 98-Class Experiment on Google Colab
Click the **Open in Colab** badge above, select **Runtime → Change runtime type → GPU (`T4` / `L4` / `A100`)**, and run **Runtime → Run all**.

### 2. Run the Web Application Locally
```bash
git clone https://github.com/Ummad-mk/mineral-classifier.git
cd mineral-classifier
pip install -r requirements.txt
streamlit run app.py
```
Open `http://localhost:8501` in your browser to upload specimen photos or test the built-in sample library, switch between all 6 trained classifiers in the sidebar, and inspect benchmark charts.

### 3. Retrain the Lightweight CLI Pipeline
```bash
python train_and_evaluate.py --no-hf --samples 1500
```

---

## Assignment Checklist
- [x] **Unstructured Data Problem:** Mineral specimen classification from raw RGB images.
- [x] **Full Benchmark Dataset:** [`Nech-C/mineralimage5K-98`](https://huggingface.co/datasets/Nech-C/mineralimage5K-98) (`18,326` images across `98` classes).
- [x] **Feature Extraction:** `103-D` optical/luster features + `2,048-D` ResNet50 embeddings (`PCA 128`).
- [x] **6-Model Evaluation:** Logistic Regression, Random Forest, SVM, Gaussian Naive Bayes, k-NN, and XGBoost compared with Accuracy, Macro Precision/Recall/F1, and Confusion Matrices.
- [x] **Cloud Deployment:** Live interactive web app at [ummad-mk-mineral-classifier.streamlit.app](https://ummad-mk-mineral-classifier.streamlit.app/).

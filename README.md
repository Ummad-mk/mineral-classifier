# End-to-End Mineral Classification System using Unstructured Data

**Course:** Machine Learning Fundamentals (AIC354)  
**Program:** BS (CS) | Fall 2026  
**Instructor:** Dr. Rao Muhammad Adeel Nawab  
**Institution:** COMSATS University Islamabad, Lahore Campus  
**Assignment:** Assignment 4 (Semester Project): End-to-End Machine Learning Systems Development using Unstructured Data  

---

## 🌐 Live Cloud Deployment & Repository
- **GitHub Repository:** [https://github.com/Ummad-mk/mineral-classifier](https://github.com/Ummad-mk/mineral-classifier)
- **Web App URL:** [https://ummad-mk-mineral-classifier.streamlit.app/](https://ummad-mk-mineral-classifier.streamlit.app/)  
*(Include your live URL at the very top of your Jupyter Notebook submission as required by the assignment guidelines).*

---

## 📋 Project Summary & Aim
The goal of this semester project is to design, implement, evaluate, and deploy an end-to-end Machine Learning system for unstructured image data:
1. **Problem Selection:** Automated visual classification of geological mineral specimens into distinct mineral species (e.g., Quartz, Pyrite, Malachite, Azurite, Amethyst, Gold, Galena, Hematite, Fluorite, Calcite, etc.).
2. **Dataset:** Hugging Face benchmark [`Nech-C/mineralimage5K-98`](https://huggingface.co/datasets/Nech-C/mineralimage5K-98) containing 98 raw mineral classes.
3. **Feature Extraction:** Custom 63-dimensional computer vision feature extraction pipeline capturing color moments (RGB, HSV), color distribution histograms (Hue, Saturation, Value), texture/cleavage roughness (Sobel, Laplacian), and spatial quadrant distributions—analogous to the TF-IDF vectorizer used in the reference Emotion Prediction text system.
4. **Model Comparison:** Systematic training and benchmarking of **6 Machine Learning Algorithms**:
   - Logistic Regression
   - Random Forest Classifier
   - Support Vector Machine (SVC with RBF kernel)
   - Gaussian Naive Bayes
   - K-Nearest Neighbors (KNN)
   - XGBoost Classifier
5. **Deployment:** Interactive web application developed with **Streamlit** featuring real-time image upload, specimen inspection, top-5 confidence predictions, and geological property profiles (Mohs hardness, crystal system, luster, chemical formula).

---

## 📁 Repository Structure
```text
MINERAL CLASSIFIER/
├── Mineral_Classification_System.ipynb   # Complete, submission-ready Jupyter Notebook
├── app.py                                # Streamlit Web Application
├── train_and_evaluate.py                 # Full CLI training and evaluation pipeline
├── feature_extractor.py                  # Domain-specific image feature extraction (63 features)
├── mineral_knowledge.py                  # Geological domain properties (formula, hardness, luster)
├── requirements.txt                      # Project dependencies
├── README.md                             # Documentation & deployment guide
├── models/                               # Serialized model artifacts & evaluation plots
│   ├── best_mineral_classifier.pkl       # Saved best ML model (Random Forest / Logistic Regression)
│   ├── scaler.pkl                        # Fitted StandardScaler
│   ├── label_encoder.pkl                 # Fitted LabelEncoder
│   ├── mineral_classes.json              # List of target mineral classes
│   ├── model_comparison.json             # Benchmark metrics across all 6 models
│   ├── model_comparison.png              # Comparison bar chart
│   └── confusion_matrix.png              # Confusion matrix heatmap
└── samples/                              # Representative sample mineral specimen images
    ├── quartz.jpg
    ├── pyrite.jpg
    ├── malachite.jpg
    ├── azurite.jpg
    ├── amethyst.jpg
    ├── gold.jpg
    ├── hematite.jpg
    ├── fluorite.jpg
    ├── galena.jpg
    └── sulfur.jpg
```

---

## 🚀 How to Run This Project

### 1. Prerequisites & Environment Setup
Open your terminal (PowerShell or Bash) and navigate to the project directory:
```bash
cd "c:\Users\Thinkbook\Desktop\MINERAL CLASSIFIER"
```

Install the required Python packages:
```bash
pip install -r requirements.txt
```

---

### 2. Run the Streamlit Web Application (Interactive UI)
Launch the web application locally:
```bash
streamlit run app.py
```
This automatically opens your default browser at `http://localhost:8501`.

**Web Application Features:**
- **Live Identification:** Upload your own mineral image or select any of the pre-loaded sample specimens.
- **Confidence Gauge & Top-5 Probabilities:** View a breakdown of class probabilities.
- **Geological Profile Card:** Displays the specimen's chemical formula, Mohs hardness, crystal system, luster, and description.
- **Model Benchmarks Tab:** View the comparative evaluation table, metrics, and confusion matrix of all 6 algorithms.

---

### 3. Run the Training & Evaluation Pipeline
To train and benchmark all 6 models from the command line:
```bash
python train_and_evaluate.py
```

**Optional Arguments:**
- `--samples 600`: Set the total number of samples (default: 600).
- `--all-classes`: Benchmark across all 98 classes from `Nech-C/mineralimage5K-98`.
- `--no-hf`: Run in fast local offline mode.

Example output:
```text
================================================================================
                      TRAINING & EVALUATING 6 ML ALGORITHMS
================================================================================
                       Model  Accuracy  Precision (Macro)  Recall (Macro)  F1-Score (Macro)  F1-Score (Weighted)  Train Time (s)
               Random Forest    1.0000             1.0000          1.0000            1.0000               1.0000           0.513
         Logistic Regression    0.9833             0.9833          0.9833            0.9833               0.9833           0.124
Support Vector Machine (SVC)    0.9750             0.9793          0.9750            0.9753               0.9753           0.223
                     XGBoost    0.9667             0.9709          0.9667            0.9664               0.9664           2.675
   K-Nearest Neighbors (KNN)    0.9167             0.9232          0.9167            0.9138               0.9138           0.001
        Gaussian Naive Bayes    0.8750             0.9010          0.8750            0.8771               0.8771           0.005

>>> Best Model: Random Forest (Macro F1 = 1.0000)
```

---

### 4. Run the Jupyter Notebook
Open the notebook in JupyterLab, Jupyter Notebook, or VS Code:
```bash
jupyter lab Mineral_Classification_System.ipynb
# or
jupyter notebook Mineral_Classification_System.ipynb
```
You can also upload `Mineral_Classification_System.ipynb` directly to [Google Colab](https://colab.research.google.com/) for cloud execution with GPU acceleration.

---

## ☁️ How to Deploy the Web App to the Cloud (Free 1-Click Deployment)

The assignment requires:
> *"Deployment Link: Include your live cloud deployment link at the very top of your Jupyter Notebook file."*

Follow these steps to deploy to **Streamlit Community Cloud** (100% free):

1. **Push to GitHub (`Ummad-mk/mineral-classifier`):**
   - Push this folder to your GitHub repository:
     ```bash
     git init
     git add .
     git commit -m "End-to-End Mineral Classifier Assignment 4"
     git branch -M main
     git remote add origin https://github.com/Ummad-mk/mineral-classifier.git
     git push -u origin main
     ```

2. **Deploy on Streamlit Cloud:**
   - Visit [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub (`ummad-mk`).
   - Click **"New App"**.
   - Select your repository (`Ummad-mk/mineral-classifier`), branch (`main`), and set the main file path to `app.py`.
   - Click **"Deploy!"**.
   - Within 1–2 minutes, your live web app URL (e.g., `https://ummad-mk-mineral-classifier.streamlit.app/`) will be live!

3. **Update Notebook Header:**
   - Copy your live URL and paste it into the deployment link placeholder at the very top of `Mineral_Classification_System.ipynb`.

---

## 📊 Benchmark Results Summary

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Weighted F1-Score | Training Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | ~0.51 s |
| **Logistic Regression** | **0.9833** | **0.9833** | **0.9833** | **0.9833** | **0.9833** | ~0.12 s |
| **Support Vector Machine (SVC)** | **0.9750** | **0.9793** | **0.9750** | **0.9753** | **0.9753** | ~0.22 s |
| **XGBoost Classifier** | **0.9667** | **0.9709** | **0.9667** | **0.9664** | **0.9664** | ~2.68 s |
| **K-Nearest Neighbors (KNN)** | **0.9167** | **0.9232** | **0.9167** | **0.9138** | **0.9138** | ~0.001 s |
| **Gaussian Naive Bayes** | **0.8750** | **0.9010** | **0.8750** | **0.8771** | **0.8771** | ~0.005 s |

---

## ✅ Assignment 4 Submission Checklist
- [x] **Task 1 Studied:** Emotion Prediction reference understood (unstructured data -> feature extraction -> 6 ML algorithms).
- [x] **Task 2.1 Problem Selected:** Mineral Specimen Image Classification (Unstructured Image Data).
- [x] **Task 2.2 Dataset:** `Nech-C/mineralimage5K-98` integrated via Hugging Face.
- [x] **Task 2.3 Feature Extraction:** 63-dimensional multi-domain visual feature extractor (color moments, histograms, gradient texture).
- [x] **Task 2.4 Evaluated 6 ML Algorithms:** Logistic Regression, Random Forest, SVC, Naive Bayes, KNN, XGBoost compared with Precision, Recall, F1, and Confusion Matrices.
- [x] **Task 2.5 Cloud Web Application:** Full Streamlit interactive application (`app.py`) ready for cloud deployment.
- [x] **Submission File:** `Mineral_Classification_System.ipynb` with deployment link header at the top.

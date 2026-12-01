"""
Script to generate the complete, self-contained Google Colab Jupyter Notebook
'Mineral_Classification_System.ipynb' running on the FULL Nech-C/mineralimage5K-98 dataset.
"""

import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

# Cell 0: Header, Student Info & Live Cloud Deployment Link
c0_text = """# Assignment 4 (Semester Project): End-to-End Machine Learning Systems Development using Unstructured Data

### **Course:** Machine Learning Fundamentals (AIC354)
### **Instructor:** Dr. Rao Muhammad Adeel Nawab
### **Institution:** COMSATS University Islamabad, Lahore Campus
### **Program:** BS Software Engineering | Fall 2026
### **Project Title:** Geological Mineral Specimen Classification System from Unstructured Image Data (Top-20 Core Mineral Classes)

---
## 🌐 **LIVE CLOUD DEPLOYMENT LINK & REPOSITORY**
> **Deployment Web Application URL:** [https://ummad-mk-mineral-classifier.streamlit.app/](https://ummad-mk-mineral-classifier.streamlit.app/)  
> **GitHub Repository:** [https://github.com/Ummad-mk/mineral-classifier](https://github.com/Ummad-mk/mineral-classifier)

---

### **Student Information:**
- **Student Name:** Muhammad Ummad Malik
- **Registration Number / Roll No:** FA24-BSE-094
- **Submission Date:** November 29, 2026
"""
cells.append(nbf.v4.new_markdown_cell(c0_text))

# Cell 1: Overview
c1_text = """## 1. Project Overview & Learning Outcomes

### **Aim of Assignment 4:**
Develop an end-to-end Machine Learning system from unstructured image data using the **Top-20 most frequent mineral classes** from the real-world **`Nech-C/mineralimage5K-98`** dataset.

### **Pipeline Summary:**
1. **Dataset Acquisition & Top-20 Filtering:** Load `Nech-C/mineralimage5K-98` from Hugging Face and filter to the Top-20 most frequent mineral species across `train`, `validation`, and `test`.
2. **Hybrid Visual Feature Extraction:**
   - **Pre-trained ResNet50 Deep Embeddings (2,048-D)** accelerated on Google Colab T4 GPU.
   - **Domain-Specific Optical & Luster Features (103-D)** capturing RGB/HSV moments, center-crop stats, chromatic/metallic-luster ratios, HSV histograms, and Sobel/Laplacian texture.
3. **6-Algorithm Benchmark Comparison:** Train, evaluate, and compare:
   - Logistic Regression
   - Random Forest Classifier
   - Support Vector Machine (SVC)
   - Gaussian Naive Bayes
   - K-Nearest Neighbors (KNN)
   - XGBoost Classifier
4. **Cloud Web Deployment:** Interactive Streamlit web app deployed via GitHub (`Ummad-mk/mineral-classifier`).
"""
cells.append(nbf.v4.new_markdown_cell(c1_text))

# Cell 2: Google Colab Setup & Dependencies
c2_code = """# 1. Google Colab Setup & Dependencies
import os
import sys

if "google.colab" in sys.modules:
    if os.path.basename(os.getcwd()) != "mineral-classifier":
        if not os.path.exists("mineral-classifier"):
            !git clone https://github.com/Ummad-mk/mineral-classifier.git
        %cd mineral-classifier
    !pip install -q datasets xgboost joblib tqdm

print("Working directory:", os.getcwd())
"""
cells.append(nbf.v4.new_code_cell(c2_code))

# Cell 3: Imports
c3_code = """# 2. Imports & Hardware Check
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from tqdm.auto import tqdm
import joblib

import torch
import torchvision.models as models
import torchvision.transforms as transforms

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

from datasets import load_dataset
from feature_extractor import extract_image_features

sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
"""
cells.append(nbf.v4.new_code_cell(c3_code))

# Cell 4: Dataset Acquisition
c4_text = """## 2. Dataset Acquisition & Top-20 Class Filtering: `Nech-C/mineralimage5K-98`

We download `Nech-C/mineralimage5K-98` from Hugging Face and filter to the **Top-20 most frequent mineral species** across the official `train`, `validation`, and `test` splits.
"""
cells.append(nbf.v4.new_markdown_cell(c4_text))

c5_code = """# 3. Load Dataset from Hugging Face & Filter to Top-20 Classes
from collections import Counter

ds = load_dataset("Nech-C/mineralimage5K-98")
orig_names = ds["train"].features["name"].names

top20_counts = Counter(ds["train"]["name"]).most_common(20)
top20_orig_ids = [cid for cid, _ in top20_counts]
id_map = {orig_id: new_id for new_id, orig_id in enumerate(top20_orig_ids)}
class_names = [orig_names[cid] for cid in top20_orig_ids]

def filter_split(split):
    raw_lbls = split["name"]
    keep_idx = [i for i, lbl in enumerate(raw_lbls) if lbl in id_map]
    return split.select(keep_idx)

train_ds = filter_split(ds["train"])
val_ds = filter_split(ds["validation"])
test_ds = filter_split(ds["test"])

print(f"Selected Top-20 Mineral Classes ({len(class_names)}): {class_names}")
print(f"Train Split:      {len(train_ds):,} images")
print(f"Validation Split: {len(val_ds):,} images")
print(f"Test Split:       {len(test_ds):,} images")
print(f"Total Instances:  {len(train_ds) + len(val_ds) + len(test_ds):,} images")
"""
cells.append(nbf.v4.new_code_cell(c5_code))

# Cell 6: EDA & Sample Visualizations
c6_text = """## 3. Exploratory Data Analysis (EDA) & Real Specimen Visualization

Below we inspect the class distribution across the **20 selected mineral species** and visualize real specimen photographs from the training split.
"""
cells.append(nbf.v4.new_markdown_cell(c6_text))

c7_code = """# 4. Class Distribution & Real Specimen Grid (Top-20 Classes)
train_labels = np.array([id_map[lbl] for lbl in train_ds["name"]])
counts = pd.Series(train_labels).value_counts().sort_values(ascending=False)
counts.index = [class_names[i] for i in counts.index]

plt.figure(figsize=(12, 5))
sns.barplot(x=counts.index, y=counts.values, palette="viridis")
plt.title("Class Distribution Across Top-20 Mineral Classes (Training Split)", fontweight="bold")
plt.xlabel("Mineral Species")
plt.ylabel("Image Count")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()

# Display 8 real mineral specimens
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
step = max(1, len(train_ds) // 8)
for idx in range(8):
    ax = axes[idx // 4, idx % 4]
    item = train_ds[idx * step]
    label = class_names[id_map[item["name"]]]
    ax.imshow(item["image"].convert("RGB"))
    ax.set_title(f"{label.capitalize()}", fontsize=11, fontweight="bold")
    ax.axis("off")

plt.suptitle("Real Mineral Specimens from Nech-C/mineralimage5K-98 (Top-20 Classes)", fontsize=14, fontweight="bold", y=0.98)
plt.tight_layout()
plt.show()
"""
cells.append(nbf.v4.new_code_cell(c7_code))

# Cell 8: Hybrid Feature Extraction (Fine-Tuned ResNet50 + Optical/Luster)
c8_text = """## 4. Domain-Adapted Hybrid Feature Extraction on the Full Dataset

To maximize accuracy across all 98 mineral species while keeping all 6 classical ML models:
1. **Fine-Tune ResNet50 on `train` (GPU):** Adapts the ResNet50 backbone to mineral crystal structures, textures, and colors using mixed-precision (`fp16`) training with `validation` monitoring (zero `test` leakage).
2. **Extract Mineral-Adapted Deep Embeddings (2,048-D):** Extracts 2,048-D representations from the fine-tuned ResNet50.
3. **Optical & Luster Feature Extractor (103-D):** Extracts RGB/HSV moments, center-specimen stats, chromatic/metallic-luster ratios, HSV histograms, and Sobel/Laplacian texture.

Combining both yields a **2,151-dimensional feature vector** for every image in `train` (`12,828`) and `test` (`2,749`).
"""
cells.append(nbf.v4.new_markdown_cell(c8_text))

c9_code = """# 5. Fine-Tune ResNet50 on Train Split (Domain Adaptation) & Extract 2,151-D Features
from torch.utils.data import Dataset, DataLoader

train_aug = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(p=0.2),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

class HFMineralDataset(Dataset):
    def __init__(self, hf_split, transform):
        self.ds = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, idx):
        item = self.ds[idx]
        img = item["image"].convert("RGB")
        return self.transform(img), id_map[int(item["name"])]

num_classes = len(class_names)
ft_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
ft_model.fc = torch.nn.Linear(ft_model.fc.in_features, num_classes)
ft_model = ft_model.to(device)

if torch.cuda.is_available():
    train_loader = DataLoader(HFMineralDataset(train_ds, train_aug), batch_size=64, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(HFMineralDataset(val_ds, eval_transform), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    epochs = 6
    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in ft_model.named_parameters() if not n.startswith("fc.")], "lr": 1e-4, "weight_decay": 1e-4},
        {"params": ft_model.fc.parameters(), "lr": 1e-3, "weight_decay": 1e-4},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler_amp = torch.amp.GradScaler("cuda")

    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, epochs + 1):
        ft_model.train()
        running_loss = 0.0
        for imgs, lbls in tqdm(train_loader, desc=f"Fine-tuning Epoch {epoch}/{epochs}"):
            imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits = ft_model(imgs)
                loss = criterion(logits, lbls)
            scaler_amp.scale(loss).backward()
            scaler_amp.step(optimizer)
            scaler_amp.update()
            running_loss += loss.item() * imgs.size(0)
        scheduler.step()

        ft_model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for imgs, lbls in val_loader:
                imgs, lbls = imgs.to(device, non_blocking=True), lbls.to(device, non_blocking=True)
                with torch.amp.autocast("cuda"):
                    preds = ft_model(imgs).argmax(dim=1)
                correct += (preds == lbls).sum().item()
                total += lbls.size(0)
        val_acc = correct / total
        print(f"Epoch {epoch}/{epochs} | Train Loss: {running_loss / len(train_ds):.4f} | Val Acc: {val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu() for k, v in ft_model.state_dict().items()}

    if best_state is not None:
        ft_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    print(f"Best Fine-Tuned ResNet50 Val Accuracy: {best_val_acc:.4%}")

resnet = torch.nn.Sequential(*list(ft_model.children())[:-1]).to(device)
resnet.eval()

def extract_split_features(split_ds, batch_size=64, desc="Extracting"):
    deep_feats = []
    optical_feats = []
    labels = []

    n = len(split_ds)
    for start in tqdm(range(0, n, batch_size), desc=desc):
        end = min(start + batch_size, n)
        batch_tensors = []
        for idx in range(start, end):
            item = split_ds[idx]
            pil_img = item["image"].convert("RGB")
            batch_tensors.append(eval_transform(pil_img))
            optical_feats.append(extract_image_features(pil_img))
            labels.append(id_map[int(item["name"])])

        batch_t = torch.stack(batch_tensors).to(device)
        with torch.no_grad():
            emb = resnet(batch_t).squeeze(-1).squeeze(-1).cpu().numpy()
        deep_feats.append(emb)

    X_deep = np.vstack(deep_feats).astype(np.float32)
    X_opt = np.vstack(optical_feats).astype(np.float32)
    X_combined = np.hstack([X_deep, X_opt])
    y_arr = np.array(labels, dtype=np.int64)
    return X_combined, y_arr

X_train, y_train = extract_split_features(train_ds, batch_size=64, desc=f"Train Split ({len(train_ds):,})")
X_test, y_test = extract_split_features(test_ds, batch_size=64, desc=f"Test Split ({len(test_ds):,})")

print(f"X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
print(f"X_test shape:  {X_test.shape}, y_test shape:  {y_test.shape}")
"""
cells.append(nbf.v4.new_code_cell(c9_code))

# Cell 10: Standardization & PCA
c10_code = """# 6. Feature Standardization & PCA Dimensionality Reduction
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

pca = PCA(n_components=512, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)
print(f"Standardized & reduced to {X_train_pca.shape[1]} PCA components (explained variance: {pca.explained_variance_ratio_.sum():.2%}).")
"""
cells.append(nbf.v4.new_code_cell(c10_code))

# Cell 11: 6 ML Algorithms
c11_text = """## 5. Training & Benchmarking 6 Machine Learning Algorithms (Top-20 Classes)

We evaluate all 6 machine learning algorithms on the official `train` / `test` split across the **Top-20 mineral classes**.
"""
cells.append(nbf.v4.new_markdown_cell(c11_text))

c12_code = """# 7. Train & Evaluate All 6 ML Models
xgb_device = "cuda" if torch.cuda.is_available() else "cpu"

classifiers = {
    "Logistic Regression": LogisticRegression(C=1.0, max_iter=500, n_jobs=-1, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42),
    "Support Vector Machine (LinearSVC)": CalibratedClassifierCV(LinearSVC(C=0.5, max_iter=1500, dual=False, random_state=42), cv=3),
    "Gaussian Naive Bayes": GaussianNB(),
    "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1),
    "XGBoost": XGBClassifier(
        n_estimators=80, max_depth=4, learning_rate=0.12,
        tree_method="hist", device=xgb_device, eval_metric="mlogloss", random_state=42
    ),
}

comparison_records = []
trained_models = {}

for name, clf in classifiers.items():
    print(f"Training {name}...")
    t0 = time.time()
    clf.fit(X_train_pca, y_train)
    train_time = time.time() - t0

    y_pred = clf.predict(X_test_pca)

    acc = accuracy_score(y_test, y_pred)
    prec_m = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_m = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_m = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_w = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    trained_models[name] = clf
    comparison_records.append({
        "Model": name,
        "Accuracy": round(float(acc), 4),
        "Precision (Macro)": round(float(prec_m), 4),
        "Recall (Macro)": round(float(rec_m), 4),
        "F1-Score (Macro)": round(float(f1_m), 4),
        "F1-Score (Weighted)": round(float(f1_w), 4),
        "Train Time (s)": round(float(train_time), 2),
    })

df_metrics = pd.DataFrame(comparison_records).sort_values(by="F1-Score (Macro)", ascending=False).reset_index(drop=True)
display(df_metrics)
"""
cells.append(nbf.v4.new_code_cell(c12_code))

# Cell 13: Visualizations & Classification Report
c13_text = """## 6. Comparative Visualizations, Confusion Matrix & Classification Report
"""
cells.append(nbf.v4.new_markdown_cell(c13_text))

c14_code = """# 8. Model Comparison Bar Chart
metrics_to_plot = ["Accuracy", "F1-Score (Macro)", "F1-Score (Weighted)", "Precision (Macro)"]
x = np.arange(len(df_metrics))
width = 0.2

plt.figure(figsize=(12, 6))
for i, metric in enumerate(metrics_to_plot):
    plt.bar(x + (i - 1.5) * width, df_metrics[metric], width, label=metric)

plt.xlabel("Machine Learning Algorithm", fontweight="bold")
plt.ylabel("Score", fontweight="bold")
plt.title("6-Algorithm Benchmark on Nech-C/mineralimage5K-98 (Top-20 Classes)", fontweight="bold")
plt.xticks(x, df_metrics["Model"], rotation=15, ha="right")
plt.ylim(0, 1.05)
plt.legend(loc="upper right")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
"""
cells.append(nbf.v4.new_code_cell(c14_code))

c15_code = """# 9. Top-20 Classes Confusion Matrix & Full Classification Report
best_model_name = df_metrics.iloc[0]["Model"]
best_clf = trained_models[best_model_name]
best_preds = best_clf.predict(X_test_pca)

# Plot confusion matrix for top 20 most frequent test classes for readability
top20_ids = pd.Series(y_test).value_counts().head(20).index.tolist()
mask_top20 = np.isin(y_test, top20_ids) & np.isin(best_preds, top20_ids)
cm_top20 = confusion_matrix(y_test[mask_top20], best_preds[mask_top20], labels=top20_ids)
top20_names = [class_names[i] for i in top20_ids]

plt.figure(figsize=(12, 10))
sns.heatmap(cm_top20, annot=True, fmt="d", cmap="Blues", xticklabels=top20_names, yticklabels=top20_names)
plt.xlabel("Predicted Mineral", fontweight="bold")
plt.ylabel("True Mineral", fontweight="bold")
plt.title(f"Confusion Matrix (Top 20 Classes) — {best_model_name}", fontweight="bold")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

print(f"\\n--- Classification Report (Top-20 Classes): {best_model_name} ---")
print(classification_report(y_test, best_preds, target_names=class_names, zero_division=0))
"""
cells.append(nbf.v4.new_code_cell(c15_code))

# Cell 16: Export Artifacts
c16_code = """# 10. Save Full-Dataset Trained Models
os.makedirs("colab_models", exist_ok=True)
joblib.dump(best_clf, "colab_models/best_full_98class_model.pkl")
joblib.dump(scaler, "colab_models/full_scaler.pkl")
joblib.dump(pca, "colab_models/full_pca.pkl")

with open("colab_models/full_model_comparison.json", "w") as f:
    json.dump(comparison_records, f, indent=4)

print(f"Saved best full-dataset model ({best_model_name}) to colab_models/!")
"""
cells.append(nbf.v4.new_code_cell(c16_code))

nb.cells = cells

with open("Mineral_Classification_System.ipynb", "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Generated Mineral_Classification_System.ipynb successfully with {len(cells)} cells!")

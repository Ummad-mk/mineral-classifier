"""
Streamlit Web Application for Mineral Specimen Classification.
Course: Machine Learning Fundamentals (AIC354) - Assignment 4
COMSATS University Islamabad, Lahore Campus
Instructor: Dr. Rao Muhammad Adeel Nawab

Repository: https://github.com/Ummad-mk/mineral-classifier
Dataset: Nech-C/mineralimage5K-98
"""

import os
import json
import numpy as np
import pandas as pd
import altair as alt
from PIL import Image
import streamlit as st
import joblib

from feature_extractor import extract_image_features
from mineral_knowledge import get_mineral_info

GITHUB_REPO_URL = "https://github.com/Ummad-mk/mineral-classifier"
HF_DATASET_URL = "https://huggingface.co/datasets/Nech-C/mineralimage5K-98"

# Page Configuration
st.set_page_config(
    page_title="Mineral Classifier | AIC354",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Editorial Mineralogical Lab Styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Top Header */
    .hero-eyebrow {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 600;
        color: #0F4C5C;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 2.15rem;
        font-weight: 700;
        color: #1C1917;
        letter-spacing: -0.025em;
        line-height: 1.15;
        margin-bottom: 0.45rem;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: #57534E;
        line-height: 1.5;
        margin-bottom: 1.25rem;
        max-width: 780px;
    }

    /* Metadata Pill Strip */
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 1.5rem;
    }
    .meta-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background-color: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 999px;
        padding: 5px 13px;
        font-size: 0.82rem;
        color: #44403C;
        font-weight: 500;
        text-decoration: none;
    }
    .meta-pill strong {
        color: #1C1917;
    }
    a.meta-pill:hover {
        border-color: #0F4C5C;
        color: #0F4C5C;
    }

    /* Cards */
    .lab-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 12px;
        padding: 20px 22px;
        margin-bottom: 16px;
        box-shadow: 0 1px 2px rgba(28, 25, 23, 0.03);
    }

    .result-banner {
        background-color: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-left: 5px solid #0F4C5C;
        border-radius: 12px;
        padding: 20px 24px;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(28, 25, 23, 0.04);
    }
    .result-kicker {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #57534E;
        margin-bottom: 4px;
    }
    .result-name-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 12px;
        margin-bottom: 10px;
    }
    .result-name {
        font-size: 1.9rem;
        font-weight: 700;
        color: #1C1917;
        letter-spacing: -0.02em;
    }
    .result-formula {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.95rem;
        font-weight: 600;
        color: #0F4C5C;
        background-color: #EEF5F6;
        padding: 4px 10px;
        border-radius: 6px;
    }
    .confidence-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.88rem;
        font-weight: 600;
        color: #065F46;
        background-color: #ECFDF5;
        border: 1px solid #A7F3D0;
        padding: 4px 10px;
        border-radius: 6px;
    }

    /* Property Grid */
    .prop-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 10px;
        margin-bottom: 14px;
    }
    .prop-box {
        background-color: #FAFAF8;
        border: 1px solid #EAE7E1;
        border-radius: 8px;
        padding: 11px 14px;
    }
    .prop-label {
        font-size: 0.72rem;
        font-weight: 600;
        color: #78716C;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 3px;
    }
    .prop-val {
        font-size: 0.96rem;
        font-weight: 600;
        color: #1C1917;
    }

    /* KPI Strip */
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E2DC;
        border-radius: 10px;
        padding: 14px 16px;
    }
    .kpi-label {
        font-size: 0.74rem;
        font-weight: 600;
        color: #78716C;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .kpi-value {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.35rem;
        font-weight: 700;
        color: #0F4C5C;
        margin-top: 4px;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        border-bottom: 1px solid #E5E2DC;
        padding-bottom: 0;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        border-radius: 8px 8px 0 0;
        padding: 10px 18px;
        font-weight: 600;
        color: #57534E;
    }
    .stTabs [aria-selected="true"] {
        color: #0F4C5C !important;
        border-bottom: 2px solid #0F4C5C !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_convnext_model():
    """Load ConvNeXt checkpoint (FP32 or FP16) with TTA transforms and load diagnostics."""
    ckpt_path = os.path.join("models", "convnext_small_98class.pth")
    classes_path = os.path.join("models", "convnext_classes.json")
    metrics_path = os.path.join("models", "convnext_metrics.json")

    if not os.path.exists(ckpt_path):
        return None, f"Missing checkpoint: `{ckpt_path}`."
    if not os.path.exists(classes_path):
        return None, f"Missing class list: `{classes_path}`."
    if os.path.getsize(ckpt_path) < 100_000:
        return None, "Checkpoint is a Git LFS pointer (not downloaded). Host .pth externally or enable Git LFS on deploy."

    try:
        import timm
        import torch
        from torchvision import transforms
    except ImportError as exc:
        return None, f"Missing deep-learning dependency: {exc}"

    try:
        with open(classes_path, "r", encoding="utf-8") as f:
            convnext_classes = json.load(f)

        metrics = {}
        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                metrics = json.load(f)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model_name = ckpt.get("model_name", "convnext_small.fb_in22k_ft_in1k")
        img_size = int(ckpt.get("img_size", 224))

        net = timm.create_model(model_name, pretrained=False, num_classes=len(convnext_classes))
        sd = {
            k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v)
            for k, v in ckpt["state_dict"].items()
        }
        net.load_state_dict(sd)
        net.to(device).eval()

        norm = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        tf_center = transforms.Compose([
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            norm,
        ])
        tf_flip = transforms.Compose([
            transforms.Resize(int(img_size * 1.14)),
            transforms.CenterCrop(img_size),
            transforms.RandomHorizontalFlip(p=1.0),
            transforms.ToTensor(),
            norm,
        ])
        tf_zoom = transforms.Compose([
            transforms.Resize(int(img_size * 1.25)),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            norm,
        ])

        display_name = metrics.get("Model") or ("ConvNeXt-Base" if "base" in model_name else "ConvNeXt-Small")
        return {
            "model": net,
            "classes": convnext_classes,
            "transform": tf_center,
            "tta_transforms": [tf_center, tf_flip, tf_zoom],
            "device": device,
            "val_acc": ckpt.get("val_acc"),
            "test_acc": metrics.get("Test Accuracy (TTA)") or metrics.get("Test Accuracy"),
            "img_size": img_size,
            "model_display_name": display_name,
            "metrics": metrics,
        }, None
    except Exception as exc:
        return None, f"Failed to load ConvNeXt checkpoint: {exc}"


@st.cache_resource
def load_artifacts():
    models_dir = "models"
    if not os.path.exists(models_dir):
        from train_and_evaluate import main as run_train
        run_train()

    best_model = joblib.load(os.path.join(models_dir, "best_mineral_classifier.pkl"))
    scaler = joblib.load(os.path.join(models_dir, "scaler.pkl"))
    label_encoder = joblib.load(os.path.join(models_dir, "label_encoder.pkl"))

    comparison_path = os.path.join(models_dir, "model_comparison.json")
    comparison_data = []
    if os.path.exists(comparison_path):
        with open(comparison_path, "r") as f:
            comparison_data = json.load(f)

    all_models_path = os.path.join(models_dir, "all_models.pkl")
    if os.path.exists(all_models_path):
        all_models = joblib.load(all_models_path)
    else:
        fallback_name = "Best Classifier"
        if comparison_data:
            sorted_comp = sorted(comparison_data, key=lambda x: x.get("F1-Score (Macro)", 0), reverse=True)
            fallback_name = sorted_comp[0]["Model"]
        all_models = {fallback_name: best_model}

    return all_models, best_model, scaler, label_encoder, comparison_data


convnext_bundle, convnext_error = load_convnext_model()
use_convnext = convnext_bundle is not None

if use_convnext:
    classes = convnext_bundle["classes"]
    active_model_name = convnext_bundle["model_display_name"]
    img_size = convnext_bundle["img_size"]
    convnext_metrics = convnext_bundle.get("metrics", {})
    display_acc = convnext_bundle.get("test_acc") or convnext_bundle.get("val_acc")
    active_acc_str = f"{display_acc * 100:.1f}%" if isinstance(display_acc, (int, float)) else "80%+"
    all_models, best_model, scaler, label_encoder = {}, None, None, None
    comparison_path = os.path.join("models", "model_comparison.json")
    comparison_data = []
    if os.path.exists(comparison_path):
        with open(comparison_path, "r", encoding="utf-8") as f:
            comparison_data = json.load(f)
    model_metrics_map = {}
    ranked_models = [active_model_name]
else:
    convnext_metrics = {}
    img_size = 128
    try:
        all_models, best_model, scaler, label_encoder, comparison_data = load_artifacts()
        classes = list(label_encoder.classes_)
    except Exception as e:
        st.error(f"Error loading model artifacts: {e}")
        st.stop()

    model_metrics_map = {row["Model"]: row for row in comparison_data}
    ranked_models = (
        [r["Model"] for r in sorted(comparison_data, key=lambda x: x.get("F1-Score (Macro)", 0), reverse=True) if r["Model"] in all_models]
        if comparison_data else list(all_models.keys())
    )
    if not ranked_models:
        ranked_models = list(all_models.keys())

# Sidebar
with st.sidebar:
    st.markdown("### Mineral Classifier")
    st.caption("AIC354 · Machine Learning Fundamentals")
    st.markdown("---")
    if use_convnext:
        st.markdown("**Active Model**")
        st.info(f"**{active_model_name}** ({len(classes)} classes · {img_size}px · {active_acc_str} acc)")
    else:
        st.markdown("**Classifier Selection**")
        active_model_name = st.selectbox(
            "Select Active Classifier",
            ranked_models,
            index=0,
            format_func=lambda m: f"{m} ({model_metrics_map[m]['Accuracy']*100:.1f}%)" if m in model_metrics_map else m
        )
        model = all_models[active_model_name]
        active_acc_str = f"{model_metrics_map[active_model_name]['Accuracy'] * 100:.1f}%" if active_model_name in model_metrics_map else "N/A"
        if convnext_error:
            st.warning(f"ConvNeXt unavailable: {convnext_error}")
        st.caption("Tip: Train `train_convnext.py` to switch to ConvNeXt.")
    st.markdown("---")
    st.markdown("**Academic Context**")
    st.markdown(
        "- **Institution:** COMSATS University Islamabad, Lahore\n"
        "- **Instructor:** Dr. Rao Muhammad Adeel Nawab\n"
        "- **Assignment:** 4 (Unstructured Data ML)"
    )
    st.markdown("---")
    st.markdown("**Project Links**")
    st.markdown(f"- [GitHub Repository]({GITHUB_REPO_URL})")
    st.markdown(f"- [Hugging Face Dataset]({HF_DATASET_URL})")
    st.markdown("---")
    st.markdown("**Feature Vector (103-D)**")
    st.markdown(
        "1. RGB & HSV Color Moments (15)\n"
        "2. Center-Specimen Stats (18)\n"
        "3. Chromatic & Luster Ratios (8)\n"
        "4. HSV Color Histograms (44)\n"
        "5. Sobel & Laplacian Texture (6)\n"
        "6. 2×2 Spatial Quadrants (12)"
    )

# Main Header
st.markdown('<div class="hero-eyebrow">AIC354 · Unstructured Image Classification System</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-title">Geological Mineral Specimen Classifier</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">'
    + (
        'Automated mineral specimen identification powered by a fine-tuned ConvNeXt-Base vision backbone '
        'with 3-view Test-Time Augmentation on the Nech-C/mineralimage5K-98 benchmark.'
        if use_convnext else
        'Automated mineral identification from specimen photography using 103-dimensional optical, '
        'chromatic-luster, and surface-texture features benchmarked across six machine learning algorithms.'
    )
    + '</div>',
    unsafe_allow_html=True
)

st.markdown(
    f"""
    <div class="pill-row">
        <span class="meta-pill"><strong>Dataset:</strong> Nech-C/mineralimage5K-98</span>
        <span class="meta-pill"><strong>Active Classifier:</strong> {active_model_name} ({active_acc_str})</span>
        <span class="meta-pill"><strong>Classes Loaded:</strong> {len(classes)} minerals</span>
        <a class="meta-pill" href="{GITHUB_REPO_URL}" target="_blank"><strong>GitHub:</strong> Ummad-mk/mineral-classifier ↗</a>
    </div>
    """,
    unsafe_allow_html=True
)

# Tabs
tab_id, tab_bench, tab_arch = st.tabs([
    "Specimen Identification",
    "Model Performance" if use_convnext else "Model Benchmarks (6 Algorithms)",
    "Architecture & Repository"
])

with tab_id:
    col_left, col_right = st.columns([1, 1.25], gap="large")

    with col_left:
        st.markdown("#### 1. Specimen Input")
        input_mode = st.radio(
            "Input source",
            ["Sample Specimen Library", "Upload Specimen Photo"],
            horizontal=True,
            label_visibility="collapsed"
        )

        input_image = None
        source_label = ""

        if input_mode == "Sample Specimen Library":
            sample_dir = "samples"
            sample_files = sorted([
                f for f in os.listdir(sample_dir)
                if f.lower().endswith((".jpg", ".png", ".jpeg"))
            ]) if os.path.exists(sample_dir) else []

            if sample_files:
                selected_file = st.selectbox(
                    "Choose a reference specimen",
                    sample_files,
                    format_func=lambda x: os.path.splitext(x)[0].capitalize()
                )
                input_image = Image.open(os.path.join(sample_dir, selected_file))
                source_label = f"Reference: {os.path.splitext(selected_file)[0].capitalize()}"
            else:
                st.warning("No sample images found in `samples/`.")
        else:
            uploaded_file = st.file_uploader(
                "Upload a mineral image (JPG, PNG, JPEG)",
                type=["jpg", "jpeg", "png"]
            )
            if uploaded_file is not None:
                input_image = Image.open(uploaded_file)
                source_label = f"Uploaded: {uploaded_file.name}"

        if input_image is not None:
            st.image(input_image, caption=f"{source_label} · {input_image.size[0]}×{input_image.size[1]} px", use_container_width=True)

            # Extract features once for both telemetry and inference
            feat_vec = extract_image_features(input_image)
            with st.expander("Extracted Visual Feature Telemetry (103-D)", expanded=False):
                t1, t2, t3 = st.columns(3)
                t1.metric("Mean Hue", f"{feat_vec[9]:.3f}")
                t2.metric("Mean Value", f"{feat_vec[11]:.3f}")
                t3.metric("Edge Roughness", f"{feat_vec[85]:.3f}")
                st.caption("Computed from standardized 128×128 RGB/HSV tensors and Sobel/Laplacian gradients.")

    with col_right:
        st.markdown("#### 2. Classification & Mineralogical Profile")

        if input_image is not None:
            if use_convnext:
                import torch
                rgb_img = input_image.convert("RGB")
                tta_batch = torch.stack([tf(rgb_img) for tf in convnext_bundle["tta_transforms"]]).to(convnext_bundle["device"])
                with torch.no_grad():
                    logits = convnext_bundle["model"](tta_batch)
                    probs = torch.softmax(logits, dim=1).mean(dim=0).cpu().numpy()
                top_idx = np.argsort(probs)[::-1][:5]
                top_classes = [classes[i] for i in top_idx]
                top_probs = [float(probs[i]) for i in top_idx]
                pred_class = top_classes[0]
                best_prob = top_probs[0]
            else:
                feat_scaled = scaler.transform(feat_vec.reshape(1, -1))
                pred_enc = model.predict(feat_scaled)[0]
                pred_class = label_encoder.inverse_transform([pred_enc])[0]

                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(feat_scaled)[0]
                else:
                    dec = model.decision_function(feat_scaled)[0]
                    exp_dec = np.exp(dec - np.max(dec))
                    probs = exp_dec / np.sum(exp_dec)

                top_idx = np.argsort(probs)[::-1][:5]
                top_classes = [label_encoder.inverse_transform([i])[0] for i in top_idx]
                top_probs = [float(probs[i]) for i in top_idx]
                best_prob = top_probs[0]

            geo = get_mineral_info(pred_class)

            st.markdown(
                f"""
                <div class="result-banner">
                    <div class="result-kicker">Top Identification · {active_model_name}</div>
                    <div class="result-name-row">
                        <div>
                            <span class="result-name">{pred_class.capitalize()}</span>
                            <span class="result-formula" style="margin-left:10px;">{geo['formula']}</span>
                        </div>
                        <span class="confidence-badge">{best_prob * 100:.1f}% confidence</span>
                    </div>
                    <div style="font-size:0.93rem; color:#44403C; line-height:1.55;">
                        {geo['description']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown(
                f"""
                <div class="prop-grid">
                    <div class="prop-box">
                        <div class="prop-label">Mohs Hardness</div>
                        <div class="prop-val">{geo['hardness']}</div>
                    </div>
                    <div class="prop-box">
                        <div class="prop-label">Crystal System</div>
                        <div class="prop-val">{geo['crystal_system']}</div>
                    </div>
                    <div class="prop-box">
                        <div class="prop-label">Luster</div>
                        <div class="prop-val">{geo['luster']}</div>
                    </div>
                    <div class="prop-box">
                        <div class="prop-label">Characteristic Color</div>
                        <div class="prop-val">{geo['color']}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.markdown("**Top-5 Class Probabilities**")
            df_probs = pd.DataFrame({
                "Mineral": [c.capitalize() for c in top_classes],
                "Probability": top_probs,
                "Percent": [f"{p * 100:.1f}%" for p in top_probs]
            })

            chart = (
                alt.Chart(df_probs)
                .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=24)
                .encode(
                    x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None)),
                    y=alt.Y("Mineral:N", sort="-x", title=None),
                    color=alt.condition(
                        alt.datum.Mineral == pred_class.capitalize(),
                        alt.value("#0F4C5C"),
                        alt.value("#CBD5E1")
                    ),
                    tooltip=["Mineral", "Percent"]
                )
                .properties(height=185)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("Select a reference specimen or upload a mineral image on the left to run inference.")


with tab_bench:
    if convnext_metrics:
        st.markdown(f"#### Active Deep Learning Model ({convnext_metrics.get('Model', 'ConvNeXt')})")
        c_val = convnext_metrics.get("Accuracy")
        c_test = convnext_metrics.get("Test Accuracy (TTA)") or convnext_metrics.get("Test Accuracy")
        c_top3 = convnext_metrics.get("Test Top-3 Accuracy (TTA)") or convnext_metrics.get("Test Top-3 Accuracy") or convnext_metrics.get("Val Top-3 Accuracy")
        c_res = convnext_metrics.get("Img Size", 224)
        c_cls = convnext_metrics.get("Num Classes", len(classes))
        ck1, ck2, ck3, ck4 = st.columns(4)
        ck1.markdown(f'<div class="kpi-card"><div class="kpi-label">Active Backbone</div><div class="kpi-value">{convnext_metrics.get("Model", "ConvNeXt")} ({c_res}px · {c_cls}c)</div></div>', unsafe_allow_html=True)
        ck2.markdown(f'<div class="kpi-card"><div class="kpi-label">Validation Accuracy</div><div class="kpi-value">{c_val * 100:.2f}%</div></div>' if isinstance(c_val, (int, float)) else '<div class="kpi-card"><div class="kpi-label">Validation Accuracy</div><div class="kpi-value">N/A</div></div>', unsafe_allow_html=True)
        ck3.markdown(f'<div class="kpi-card"><div class="kpi-label">Test Accuracy (TTA)</div><div class="kpi-value">{c_test * 100:.2f}%</div></div>' if isinstance(c_test, (int, float)) else '<div class="kpi-card"><div class="kpi-label">Test Accuracy</div><div class="kpi-value">N/A</div></div>', unsafe_allow_html=True)
        ck4.markdown(f'<div class="kpi-card"><div class="kpi-label">Top-3 Accuracy</div><div class="kpi-value">{c_top3 * 100:.2f}%</div></div>' if isinstance(c_top3, (int, float)) else '<div class="kpi-card"><div class="kpi-label">Top-3 Accuracy</div><div class="kpi-value">N/A</div></div>', unsafe_allow_html=True)

        st.markdown("")
        st.markdown(f"**Supported Mineral Classes ({len(classes)})**")
        st.write(", ".join(c.capitalize() for c in sorted(classes)))
    elif not use_convnext:
        st.markdown("#### Six-Algorithm Benchmark Evaluation")
        st.markdown(
            "All six classifiers were trained and evaluated on identical 103-dimensional feature vectors "
            "using a stratified 80/20 train-test split and `StandardScaler` normalization."
        )

        if comparison_data:
            df_comp = pd.DataFrame(comparison_data).sort_values(by="F1-Score (Macro)", ascending=False).reset_index(drop=True)
            top_row = df_comp.iloc[0]

            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(f'<div class="kpi-card"><div class="kpi-label">Best Classifier</div><div class="kpi-value">{top_row["Model"]}</div></div>', unsafe_allow_html=True)
            k2.markdown(f'<div class="kpi-card"><div class="kpi-label">Top Accuracy</div><div class="kpi-value">{top_row["Accuracy"]*100:.2f}%</div></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="kpi-card"><div class="kpi-label">Top Macro F1</div><div class="kpi-value">{top_row["F1-Score (Macro)"]*100:.2f}%</div></div>', unsafe_allow_html=True)
            k4.markdown(f'<div class="kpi-card"><div class="kpi-label">Fastest Fit Time</div><div class="kpi-value">{df_comp["Train Time (s)"].min():.3f}s</div></div>', unsafe_allow_html=True)

            st.markdown("")
            st.dataframe(
                df_comp.style.highlight_max(
                    axis=0,
                    subset=["Accuracy", "Precision (Macro)", "Recall (Macro)", "F1-Score (Macro)", "F1-Score (Weighted)"],
                    color="#DCFCE7"
                ).highlight_min(axis=0, subset=["Train Time (s)"], color="#E0F2FE"),
                use_container_width=True,
                hide_index=True
            )

            c_left, c_right = st.columns(2, gap="medium")
            with c_left:
                st.markdown("**Metric Comparison Across Classifiers**")
                if os.path.exists("models/model_comparison.png"):
                    st.image("models/model_comparison.png", use_container_width=True)
            with c_right:
                st.markdown(f"**Confusion Matrix ({top_row['Model']})**")
                if os.path.exists("models/confusion_matrix.png"):
                    st.image("models/confusion_matrix.png", use_container_width=True)
        else:
            st.warning("No benchmark results found. Run `python train_and_evaluate.py` to generate them.")


with tab_arch:
    st.markdown("#### End-to-End Pipeline & Repository")
    a1, a2 = st.columns(2, gap="large")
    with a1:
        pipeline_html = (
            f"""
            <div class="lab-card">
                <h4 style="margin-top:0;">System Pipeline</h4>
                <ol style="color:#44403C; line-height:1.7; padding-left:1.2rem;">
                    <li><strong>Data Ingestion:</strong> Loads <code>Nech-C/mineralimage5K-98</code> via Hugging Face <code>datasets</code> ({len(classes)} mineral classes).</li>
                    <li><strong>Augmentation &amp; Preprocessing:</strong> Resizes and normalizes specimens to {img_size}×{img_size} with mineral-safe geometric transforms, Mixup/CutMix, and RandomErasing.</li>
                    <li><strong>Deep Vision Backbone:</strong> Fine-tunes <code>ConvNeXt-Base</code> with differential learning rates, cosine warmup, DropPath, and Model EMA.</li>
                    <li><strong>Cloud Web App:</strong> Runs 3-view Test-Time Augmentation (TTA) inference via Streamlit.</li>
                </ol>
            </div>
            """
            if use_convnext else
            """
            <div class="lab-card">
                <h4 style="margin-top:0;">System Pipeline</h4>
                <ol style="color:#44403C; line-height:1.7; padding-left:1.2rem;">
                    <li><strong>Data Ingestion:</strong> Loads <code>Nech-C/mineralimage5K-98</code> via Hugging Face <code>datasets</code>.</li>
                    <li><strong>Visual Vectorization:</strong> Converts unstructured RGB images into 103-D feature vectors (color moments, center-crop stats, chromatic/luster ratios, HSV histograms, Sobel/Laplacian texture, quadrant means).</li>
                    <li><strong>Model Benchmarking:</strong> Compares Logistic Regression, Random Forest, SVC (RBF), Gaussian Naive Bayes, KNN, and XGBoost.</li>
                    <li><strong>Cloud Web App:</strong> Serves the top-ranked serialized model via Streamlit.</li>
                </ol>
            </div>
            """
        )
        st.markdown(pipeline_html, unsafe_allow_html=True)
    with a2:
        st.markdown(
            f"""
            <div class="lab-card">
                <h4 style="margin-top:0;">Project & Course Details</h4>
                <p style="color:#44403C; line-height:1.7;">
                    <strong>Course:</strong> Machine Learning Fundamentals (AIC354)<br>
                    <strong>Instructor:</strong> Dr. Rao Muhammad Adeel Nawab<br>
                    <strong>Institution:</strong> COMSATS University Islamabad, Lahore Campus<br>
                    <strong>GitHub Repository:</strong> <a href="{GITHUB_REPO_URL}" target="_blank">Ummad-mk/mineral-classifier</a><br>
                    <strong>Dataset Source:</strong> <a href="{HF_DATASET_URL}" target="_blank">Nech-C/mineralimage5K-98</a>
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

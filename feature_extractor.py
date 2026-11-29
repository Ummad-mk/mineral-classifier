"""
Feature Extraction module for Unstructured Mineral Image Data.
Extracts 103 rich optical, chromatic, metallic-luster, texture, and spatial features
analogous to TF-IDF vectorization in unstructured text systems.
"""

import numpy as np
from PIL import Image


def extract_image_features(image_input):
    """
    Extracts a fixed-dimensional numerical feature vector from an image.
    
    Parameters:
    -----------
    image_input : PIL.Image or numpy.ndarray or file path
        The input mineral specimen image.
        
    Returns:
    --------
    numpy.ndarray : 1D feature vector of shape (103,)
    """
    if isinstance(image_input, str):
        img = Image.open(image_input)
    elif isinstance(image_input, np.ndarray):
        img = Image.fromarray(image_input)
    else:
        img = image_input

    # Standardize image size for consistent spatial & texture calculations
    img_rgb = img.convert("RGB").resize((128, 128))
    rgb_arr = np.array(img_rgb, dtype=np.float32) / 255.0

    # 1. Color Moments in RGB (Mean, Std, Skewness per channel) - 9 features
    rgb_mean = np.mean(rgb_arr, axis=(0, 1))
    rgb_std = np.std(rgb_arr, axis=(0, 1))
    rgb_skew = np.mean(((rgb_arr - rgb_mean) / (rgb_std + 1e-7)) ** 3, axis=(0, 1))

    # 2. HSV Color Space Moments - 6 features
    img_hsv = img_rgb.convert("HSV")
    hsv_arr = np.array(img_hsv, dtype=np.float32) / 255.0
    hsv_mean = np.mean(hsv_arr, axis=(0, 1))
    hsv_std = np.std(hsv_arr, axis=(0, 1))

    # 3. Center-Specimen Region (inner 64x64) RGB & HSV Stats - 18 features
    c_rgb = rgb_arr[32:96, 32:96]
    c_hsv = hsv_arr[32:96, 32:96]
    c_rgb_mean = np.mean(c_rgb, axis=(0, 1))
    c_rgb_std = np.std(c_rgb, axis=(0, 1))
    c_rgb_med = np.median(c_rgb, axis=(0, 1))
    c_hsv_mean = np.mean(c_hsv, axis=(0, 1))
    c_hsv_std = np.std(c_hsv, axis=(0, 1))
    c_hsv_med = np.median(c_hsv, axis=(0, 1))

    # 4. Chromatic Ratios & Metallic Luster Indicators - 8 features
    eps = 1e-4
    rg_ratio = c_rgb_med[0] / (c_rgb_med[1] + eps)
    rb_ratio = c_rgb_med[0] / (c_rgb_med[2] + eps)
    gb_ratio = c_rgb_med[1] / (c_rgb_med[2] + eps)

    c_v = c_hsv[:, :, 2]
    c_s = c_hsv[:, :, 1]
    v_p10 = float(np.percentile(c_v, 10))
    v_p90 = float(np.percentile(c_v, 90))
    v_contrast = v_p90 - v_p10
    specular_frac = float(np.mean(c_v > 0.85))
    high_sat_frac = float(np.mean(c_s > 0.65))
    luster_features = np.array([
        rg_ratio, rb_ratio, gb_ratio,
        v_p10, v_p90, v_contrast, specular_frac, high_sat_frac
    ], dtype=np.float32)

    # 5. Fine-Grained Color Histograms in HSV - 44 features (24 Hue + 10 Saturation + 10 Value)
    h_hist, _ = np.histogram(c_hsv[:, :, 0], bins=24, range=(0.0, 1.0), density=True)
    s_hist, _ = np.histogram(c_hsv[:, :, 1], bins=10, range=(0.0, 1.0), density=True)
    v_hist, _ = np.histogram(c_hsv[:, :, 2], bins=10, range=(0.0, 1.0), density=True)

    # 6. Texture and Edge Gradients (Cleavage, Fractures, Facet Reflection) - 6 features
    gray = np.array(img_rgb.convert("L"), dtype=np.float32) / 255.0
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    grad_mag = np.sqrt(dx[:-1, :] ** 2 + dy[:, :-1] ** 2)
    grad_mean = np.mean(grad_mag)
    grad_std = np.std(grad_mag)

    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
    lap_var = np.var(lap)
    lap_mean = np.mean(np.abs(lap))

    c_grad = grad_mag[32:94, 32:94]
    c_grad_mean = np.mean(c_grad)
    c_grad_std = np.std(c_grad)

    # 7. Spatial Quadrant Distribution (2x2 grid RGB means) - 12 features
    q_features = []
    half_h, half_w = 64, 64
    quads = [
        rgb_arr[:half_h, :half_w],
        rgb_arr[:half_h, half_w:],
        rgb_arr[half_h:, :half_w],
        rgb_arr[half_h:, half_w:]
    ]
    for q in quads:
        q_features.extend(np.mean(q, axis=(0, 1)))
    q_features = np.array(q_features, dtype=np.float32)

    feature_vector = np.concatenate([
        rgb_mean, rgb_std, rgb_skew,                                        # 9
        hsv_mean, hsv_std,                                                  # 6
        c_rgb_mean, c_rgb_std, c_rgb_med,                                   # 9
        c_hsv_mean, c_hsv_std, c_hsv_med,                                   # 9
        luster_features,                                                    # 8
        h_hist, s_hist, v_hist,                                             # 44
        [grad_mean, grad_std, lap_mean, lap_var, c_grad_mean, c_grad_std],  # 6
        q_features                                                          # 12
    ]).astype(np.float32)

    return feature_vector


def get_feature_names():
    """Returns human-readable names for all 103 extracted features."""
    names = []
    names += [f"RGB_Mean_{c}" for c in ["R", "G", "B"]]
    names += [f"RGB_Std_{c}" for c in ["R", "G", "B"]]
    names += [f"RGB_Skew_{c}" for c in ["R", "G", "B"]]
    names += [f"HSV_Mean_{c}" for c in ["H", "S", "V"]]
    names += [f"HSV_Std_{c}" for c in ["H", "S", "V"]]
    names += [f"Center_RGB_Mean_{c}" for c in ["R", "G", "B"]]
    names += [f"Center_RGB_Std_{c}" for c in ["R", "G", "B"]]
    names += [f"Center_RGB_Med_{c}" for c in ["R", "G", "B"]]
    names += [f"Center_HSV_Mean_{c}" for c in ["H", "S", "V"]]
    names += [f"Center_HSV_Std_{c}" for c in ["H", "S", "V"]]
    names += [f"Center_HSV_Med_{c}" for c in ["H", "S", "V"]]
    names += ["Ratio_RG", "Ratio_RB", "Ratio_GB", "V_P10", "V_P90", "V_Contrast", "Specular_Frac", "HighSat_Frac"]
    names += [f"Hue_Bin_{i}" for i in range(24)]
    names += [f"Sat_Bin_{i}" for i in range(10)]
    names += [f"Val_Bin_{i}" for i in range(10)]
    names += ["Gradient_Mean", "Gradient_Std", "Laplacian_Mean", "Laplacian_Var", "Center_Grad_Mean", "Center_Grad_Std"]
    for q in range(1, 5):
        names += [f"Quad{q}_Mean_{c}" for c in ["R", "G", "B"]]
    return names

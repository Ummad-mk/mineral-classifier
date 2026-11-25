"""
Feature Extraction module for Unstructured Mineral Image Data.
Extracts rich color, texture, edge, and spatial distribution features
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
    numpy.ndarray : 1D feature vector of shape (56,)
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

    # 3. Color Histograms in HSV - 32 features (16 Hue + 8 Saturation + 8 Value)
    # Hue captures dominant mineral color (e.g. green malachite vs blue azurite vs yellow sulfur)
    h_hist, _ = np.histogram(hsv_arr[:, :, 0], bins=16, range=(0.0, 1.0), density=True)
    s_hist, _ = np.histogram(hsv_arr[:, :, 1], bins=8, range=(0.0, 1.0), density=True)
    v_hist, _ = np.histogram(hsv_arr[:, :, 2], bins=8, range=(0.0, 1.0), density=True)

    # 4. Texture and Edge Gradients (Cleavage, Fractures, Facet Reflection) - 4 features
    gray = np.array(img_rgb.convert("L"), dtype=np.float32) / 255.0
    
    # Sobel-like discrete gradient approximations
    dx = np.diff(gray, axis=1)
    dy = np.diff(gray, axis=0)
    grad_mag = np.sqrt(dx[:-1, :]**2 + dy[:, :-1]**2)
    grad_mean = np.mean(grad_mag)
    grad_std = np.std(grad_mag)
    
    # Laplacian high-frequency variance (crystalline face sharpness)
    laplacian_kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
    # Fast 3x3 convolution
    h, w = gray.shape
    lap = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
    lap_var = np.var(lap)
    lap_mean = np.mean(np.abs(lap))

    # 5. Spatial Quadrant Distribution (2x2 grid RGB means) - 12 features
    # Captures specimen center vs background boundaries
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

    # Combine all feature vectors into a single 1D representation
    feature_vector = np.concatenate([
        rgb_mean,         # 3
        rgb_std,          # 3
        rgb_skew,         # 3
        hsv_mean,         # 3
        hsv_std,          # 3
        h_hist,           # 16
        s_hist,           # 8
        v_hist,           # 8
        [grad_mean, grad_std, lap_mean, lap_var], # 4
        q_features        # 12
    ]).astype(np.float32)

    return feature_vector

def get_feature_names():
    """Returns human-readable names for all extracted features."""
    names = []
    names += [f"RGB_Mean_{c}" for c in ["R", "G", "B"]]
    names += [f"RGB_Std_{c}" for c in ["R", "G", "B"]]
    names += [f"RGB_Skew_{c}" for c in ["R", "G", "B"]]
    names += [f"HSV_Mean_{c}" for c in ["H", "S", "V"]]
    names += [f"HSV_Std_{c}" for c in ["H", "S", "V"]]
    names += [f"Hue_Bin_{i}" for i in range(16)]
    names += [f"Sat_Bin_{i}" for i in range(8)]
    names += [f"Val_Bin_{i}" for i in range(8)]
    names += ["Gradient_Mean", "Gradient_Std", "Laplacian_Mean", "Laplacian_Var"]
    for q in range(1, 5):
        names += [f"Quad{q}_Mean_{c}" for c in ["R", "G", "B"]]
    return names

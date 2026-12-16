"""Deterministic image feature recipes for CNN training and inference."""
from __future__ import annotations

import numpy as np

FEATURE_RECIPES = {
    "rgb": ("red", "green", "blue"),
    "rgb_indices": ("red", "green", "blue", "exg", "vari", "brightness"),
}


def feature_channels(rgb: np.ndarray, recipe: str = "rgb_indices") -> np.ndarray:
    """Return normalized CHW float features from uint8 RGB.

    ``rgb_indices`` appends excess green (ExG = 2g-r-b), VARI
    ((g-r)/(g+r-b)), and luminance brightness. ExG and VARI are computed
    from RGB values normalized to [0, 1]; VARI is clipped to [-1, 1] and
    undefined near-zero denominators are set to zero. RGB is never discarded.

    These are input features, not standalone log classifiers. Brightness is
    retained as a cue for illumination and shadow, while the color ratios
    reduce sensitivity to overall brightness changes. Their usefulness still
    depends on training labels and should be assessed on reviewed data.
    """
    if recipe not in FEATURE_RECIPES:
        raise ValueError(f"Unknown feature recipe {recipe!r}; choose from {tuple(FEATURE_RECIPES)}")
    array = np.asarray(rgb)
    if array.ndim != 3 or array.shape[0] != 3:
        raise ValueError("RGB input must have shape (3, height, width)")
    if array.dtype != np.uint8:
        raise ValueError("RGB feature recipes require uint8 input bands")
    values = array.astype(np.float32) / 255.0
    if recipe == "rgb":
        return values

    red, green, blue = values
    denominator = green + red - blue
    vari = np.divide(green - red, denominator,
                     out=np.zeros_like(green), where=np.abs(denominator) > 1e-6)
    vari = np.clip(vari, -1.0, 1.0)
    exg = 2.0 * green - red - blue
    brightness = 0.299 * red + 0.587 * green + 0.114 * blue
    return np.stack((red, green, blue, exg, vari, brightness), axis=0).astype(np.float32)

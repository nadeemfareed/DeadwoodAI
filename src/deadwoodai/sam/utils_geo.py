# utils_geo.py
import numpy as np
import cv2
import rasterio
from shapely.geometry import Polygon
from typing import Optional, Dict, Any


def mask_to_polygons(mask: np.ndarray, transform, simplify_tol: float = 0.0):
    """
    Convert a binary mask (H,W) to shapely polygons in map coordinates using raster transform.
    """
    mask_u8 = (mask.astype(np.uint8) * 255)
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    polys = []
    for cnt in contours:
        if len(cnt) < 3:
            continue
        cnt = cnt.reshape(-1, 2)  # (N,2) as (x_col, y_row)

        coords = []
        for x_col, y_row in cnt:
            mx, my = rasterio.transform.xy(transform, y_row, x_col, offset="center")
            coords.append((mx, my))

        poly = Polygon(coords)
        if not poly.is_valid or poly.area == 0:
            continue

        if simplify_tol and simplify_tol > 0:
            poly = poly.simplify(simplify_tol, preserve_topology=True)
            if not poly.is_valid or poly.area == 0:
                continue

        polys.append(poly)

    return polys


def robust_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """
    Convert an RGB array (H,W,3) to uint8 using robust percentile scaling.

    FIXES the RuntimeWarning:
      invalid value encountered in divide/cast

    Why it happens:
      Some tiles can be constant/empty/nodata so p98 ~= p2 (or NaN),
      which makes the normalization divide by ~0 and creates NaNs.

    Behavior:
      - If tile has no finite values or has near-zero dynamic range -> return zeros (black tile)
      - Otherwise -> robust 2-98 scaling to uint8
    """
    if arr.dtype == np.uint8:
        return arr

    a = arr.astype(np.float32)

    # If everything is NaN/inf, return black
    if not np.isfinite(a).any():
        return np.zeros_like(a, dtype=np.uint8)

    p2, p98 = np.percentile(a[np.isfinite(a)], (2, 98))

    # Critical stability guard
    if (not np.isfinite(p2)) or (not np.isfinite(p98)) or ((p98 - p2) < 1e-3):
        return np.zeros_like(a, dtype=np.uint8)

    out = (a - p2) / (p98 - p2)
    out = np.clip(out * 255.0, 0, 255).astype(np.uint8)
    return out


# -----------------------------
# New: YAML-driven preprocessing
# -----------------------------
def _percentile_stretch_uint8(
    img: np.ndarray,
    p_low: float,
    p_high: float,
    per_channel: bool = True
) -> np.ndarray:
    """
    Clip to [p_low, p_high] percentiles and rescale to 0..255.
    img: HxWx3 uint8
    """
    x = img.astype(np.float32)

    # If tile is empty/constant, just return as-is
    if not np.isfinite(x).any():
        return img
    if float(np.nanmax(x) - np.nanmin(x)) < 1e-3:
        return img

    if per_channel:
        out = np.empty_like(x)
        for c in range(3):
            xc = x[..., c]
            finite = np.isfinite(xc)
            if not finite.any():
                out[..., c] = 0
                continue

            lo = np.percentile(xc[finite], p_low)
            hi = np.percentile(xc[finite], p_high)

            if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi <= lo + 1e-6):
                out[..., c] = xc
            else:
                y = np.clip(xc, lo, hi)
                out[..., c] = (y - lo) * (255.0 / (hi - lo))

        return np.clip(out, 0, 255).astype(np.uint8)

    finite = np.isfinite(x)
    lo = np.percentile(x[finite], p_low)
    hi = np.percentile(x[finite], p_high)
    if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi <= lo + 1e-6):
        return img

    y = np.clip(x, lo, hi)
    y = (y - lo) * (255.0 / (hi - lo))
    return np.clip(y, 0, 255).astype(np.uint8)


def _apply_gamma_uint8(img: np.ndarray, gamma: float) -> np.ndarray:
    """
    gamma > 1 darkens (reduces over-bright), gamma < 1 brightens.
    """
    if gamma is None or abs(float(gamma) - 1.0) < 1e-6:
        return img
    g = float(gamma)
    x = img.astype(np.float32) / 255.0
    x = np.power(np.clip(x, 0.0, 1.0), g)
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def _clahe_luminance_uint8(img: np.ndarray, clip_limit: float = 2.0, tile_grid_size: int = 8) -> np.ndarray:
    """
    Apply CLAHE on luminance (LAB L channel). Great for enhancing log/branch visibility.
    """
    clip_limit = float(clip_limit)
    tile_grid_size = int(tile_grid_size)

    # Safety: if image is not 3-channel, return as-is
    if img.ndim != 3 or img.shape[2] != 3:
        return img

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L, A, B = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid_size, tile_grid_size))
    L2 = clahe.apply(L)

    lab2 = cv2.merge([L2, A, B])
    out = cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)
    return out


def _unsharp_mask_uint8(img: np.ndarray, amount: float = 0.5, radius: float = 1.5) -> np.ndarray:
    """
    Mild unsharp mask (edge enhancement). Use sparingly to avoid noise.
    """
    amount = float(amount)
    radius = float(radius)
    if amount <= 0:
        return img

    # Gaussian blur
    # ksize auto from radius; ensure odd and >= 3
    k = max(3, int(round(radius * 4)) | 1)
    blurred = cv2.GaussianBlur(img, (k, k), sigmaX=radius, sigmaY=radius)
    sharp = cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)
    return sharp


def preprocess_rgb_uint8(img_uint8: np.ndarray, preprocess_cfg: Optional[Dict[str, Any]]) -> np.ndarray:
    """
    Config-driven contrast enhancement to:
      - reduce brightness (percentile clip + gamma)
      - enhance local texture (CLAHE)
      - optional mild sharpening (unsharp)

    Expects input uint8 RGB (H,W,3).
    """
    if not preprocess_cfg or not preprocess_cfg.get("enable", False):
        return img_uint8

    out = img_uint8

    # 1) percentile stretch (brightness suppression)
    p_low, p_high = preprocess_cfg.get("clip_percentiles", [1.0, 99.0])
    per_channel = bool(preprocess_cfg.get("per_channel", True))
    out = _percentile_stretch_uint8(out, float(p_low), float(p_high), per_channel=per_channel)

    # 2) gamma correction (darken bright scenes)
    out = _apply_gamma_uint8(out, preprocess_cfg.get("gamma", 1.0))

    # 3) CLAHE (local contrast on luminance)
    clahe_cfg = preprocess_cfg.get("clahe", {}) or {}
    if clahe_cfg.get("enable", True):
        out = _clahe_luminance_uint8(
            out,
            clip_limit=clahe_cfg.get("clip_limit", 2.0),
            tile_grid_size=clahe_cfg.get("tile_grid_size", 8),
        )

    # 4) optional unsharp
    unsharp_cfg = preprocess_cfg.get("unsharp", {}) or {}
    if unsharp_cfg.get("enable", False):
        out = _unsharp_mask_uint8(
            out,
            amount=unsharp_cfg.get("amount", 0.5),
            radius=unsharp_cfg.get("radius", 1.5),
        )

    return out

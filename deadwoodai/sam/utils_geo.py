import numpy as np
import cv2
from shapely.geometry import Polygon
from typing import Optional, Dict, Any


def mask_to_polygons(mask: np.ndarray, transform, simplify_tol: float = 0.0):
    """
    Convert a binary mask (H, W) to Shapely polygons in map coordinates.

    Performance notes
    -----------------
    The original implementation called rasterio.transform.xy() separately
    for every contour vertex. That creates substantial Python-call overhead
    when SAM produces many masks.

    This implementation applies the affine transformation to complete NumPy
    arrays while preserving the original pixel-center convention exactly:

        col_center = col + 0.5
        row_center = row + 0.5

    Therefore this is an execution optimization, not a change to the
    segmentation or geometric interpretation.
    """
    mask_arr = np.asarray(mask)

    if mask_arr.ndim != 2:
        raise ValueError(
            f"mask_to_polygons expects a 2-D mask; got shape={mask_arr.shape}"
        )

    if mask_arr.size == 0:
        return []

    # Avoid an unnecessary copy when SAM already supplies uint8.
    if mask_arr.dtype == np.uint8:
        mask_u8 = mask_arr
        if mask_u8.max(initial=0) <= 1:
            mask_u8 = mask_u8 * 255
    else:
        mask_u8 = mask_arr.astype(np.uint8, copy=False) * 255

    contours, _ = cv2.findContours(
        mask_u8,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return []

    # Rasterio Affine:
    #
    # X = a * col + b * row + c
    # Y = d * col + e * row + f
    #
    # The legacy implementation used:
    #
    # rasterio.transform.xy(..., offset="center")
    #
    # so +0.5 is deliberately retained for both col and row.
    a = float(transform.a)
    b = float(transform.b)
    c = float(transform.c)
    d = float(transform.d)
    e = float(transform.e)
    f = float(transform.f)

    polys = []

    for cnt in contours:
        if cnt is None or len(cnt) < 3:
            continue

        pixels = cnt.reshape(-1, 2)

        if pixels.shape[0] < 3:
            continue

        cols = pixels[:, 0].astype(np.float64, copy=False) + 0.5
        rows = pixels[:, 1].astype(np.float64, copy=False) + 0.5

        map_x = (a * cols) + (b * rows) + c
        map_y = (d * cols) + (e * rows) + f

        coords = np.column_stack((map_x, map_y))

        poly = Polygon(coords)

        if poly.is_empty or (not poly.is_valid) or poly.area == 0:
            continue

        if simplify_tol and simplify_tol > 0:
            poly = poly.simplify(
                float(simplify_tol),
                preserve_topology=True,
            )

            if poly.is_empty or (not poly.is_valid) or poly.area == 0:
                continue

        polys.append(poly)

    return polys


def robust_uint8_rgb(arr: np.ndarray) -> np.ndarray:
    """
    Convert an RGB array (H,W,3) to uint8 using robust percentile scaling.

    Handles constant, empty, NaN, and infinite tiles safely.
    """
    if arr.dtype == np.uint8:
        return arr

    a = arr.astype(np.float32, copy=False)

    finite = np.isfinite(a)

    if not finite.any():
        return np.zeros_like(a, dtype=np.uint8)

    finite_values = a[finite]

    p2, p98 = np.percentile(
        finite_values,
        (2, 98),
    )

    if (
        (not np.isfinite(p2))
        or (not np.isfinite(p98))
        or ((p98 - p2) < 1e-3)
    ):
        return np.zeros_like(a, dtype=np.uint8)

    out = (a - p2) / (p98 - p2)

    return np.clip(
        out * 255.0,
        0,
        255,
    ).astype(np.uint8)


def _percentile_stretch_uint8(
    img: np.ndarray,
    p_low: float,
    p_high: float,
    per_channel: bool = True,
) -> np.ndarray:
    """
    Clip to [p_low, p_high] percentiles and rescale to 0..255.

    img: HxWx3 uint8
    """
    x = img.astype(np.float32, copy=False)

    finite_all = np.isfinite(x)

    if not finite_all.any():
        return img

    if float(np.nanmax(x) - np.nanmin(x)) < 1e-3:
        return img

    if per_channel:
        out = np.empty_like(x)

        for channel in range(3):
            xc = x[..., channel]
            finite = np.isfinite(xc)

            if not finite.any():
                out[..., channel] = 0
                continue

            values = xc[finite]

            lo = np.percentile(values, p_low)
            hi = np.percentile(values, p_high)

            if (
                (not np.isfinite(lo))
                or (not np.isfinite(hi))
                or (hi <= lo + 1e-6)
            ):
                out[..., channel] = xc
            else:
                y = np.clip(xc, lo, hi)
                out[..., channel] = (
                    (y - lo) * (255.0 / (hi - lo))
                )

        return np.clip(
            out,
            0,
            255,
        ).astype(np.uint8)

    values = x[finite_all]

    lo = np.percentile(values, p_low)
    hi = np.percentile(values, p_high)

    if (
        (not np.isfinite(lo))
        or (not np.isfinite(hi))
        or (hi <= lo + 1e-6)
    ):
        return img

    y = np.clip(x, lo, hi)
    y = (y - lo) * (255.0 / (hi - lo))

    return np.clip(
        y,
        0,
        255,
    ).astype(np.uint8)


def _apply_gamma_uint8(
    img: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """
    gamma > 1 darkens; gamma < 1 brightens.
    """
    if gamma is None:
        return img

    g = float(gamma)

    if abs(g - 1.0) < 1e-6:
        return img

    if g <= 0:
        raise ValueError(
            f"gamma must be > 0; received {gamma}"
        )

    x = img.astype(np.float32) / 255.0

    x = np.power(
        np.clip(x, 0.0, 1.0),
        g,
    )

    return np.clip(
        x * 255.0,
        0,
        255,
    ).astype(np.uint8)


def _clahe_luminance_uint8(
    img: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: int = 8,
) -> np.ndarray:
    """
    Apply CLAHE to the LAB luminance channel.
    """
    clip_limit = float(clip_limit)
    tile_grid_size = int(tile_grid_size)

    if img.ndim != 3 or img.shape[2] != 3:
        return img

    if tile_grid_size < 1:
        raise ValueError(
            "CLAHE tile_grid_size must be >= 1"
        )

    lab = cv2.cvtColor(
        img,
        cv2.COLOR_RGB2LAB,
    )

    luminance, channel_a, channel_b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(
            tile_grid_size,
            tile_grid_size,
        ),
    )

    luminance_enhanced = clahe.apply(luminance)

    lab_enhanced = cv2.merge(
        [
            luminance_enhanced,
            channel_a,
            channel_b,
        ]
    )

    return cv2.cvtColor(
        lab_enhanced,
        cv2.COLOR_LAB2RGB,
    )


def _unsharp_mask_uint8(
    img: np.ndarray,
    amount: float = 0.5,
    radius: float = 1.5,
) -> np.ndarray:
    """
    Mild unsharp mask.
    """
    amount = float(amount)
    radius = float(radius)

    if amount <= 0:
        return img

    if radius <= 0:
        return img

    kernel_size = max(
        3,
        int(round(radius * 4)) | 1,
    )

    blurred = cv2.GaussianBlur(
        img,
        (kernel_size, kernel_size),
        sigmaX=radius,
        sigmaY=radius,
    )

    return cv2.addWeighted(
        img,
        1.0 + amount,
        blurred,
        -amount,
        0,
    )


def preprocess_rgb_uint8(
    img_uint8: np.ndarray,
    preprocess_cfg: Optional[Dict[str, Any]],
) -> np.ndarray:
    """
    Config-driven DeadwoodAI RGB preprocessing.

    Processing order is intentionally preserved:

      1. percentile stretch
      2. gamma
      3. CLAHE
      4. optional unsharp mask
    """
    if (
        not preprocess_cfg
        or not preprocess_cfg.get("enable", False)
    ):
        return img_uint8

    out = img_uint8

    p_low, p_high = preprocess_cfg.get(
        "clip_percentiles",
        [1.0, 99.0],
    )

    per_channel = bool(
        preprocess_cfg.get(
            "per_channel",
            True,
        )
    )

    out = _percentile_stretch_uint8(
        out,
        float(p_low),
        float(p_high),
        per_channel=per_channel,
    )

    out = _apply_gamma_uint8(
        out,
        preprocess_cfg.get(
            "gamma",
            1.0,
        ),
    )

    clahe_cfg = (
        preprocess_cfg.get("clahe", {})
        or {}
    )

    if clahe_cfg.get("enable", True):
        out = _clahe_luminance_uint8(
            out,
            clip_limit=clahe_cfg.get(
                "clip_limit",
                2.0,
            ),
            tile_grid_size=clahe_cfg.get(
                "tile_grid_size",
                8,
            ),
        )

    unsharp_cfg = (
        preprocess_cfg.get("unsharp", {})
        or {}
    )

    if unsharp_cfg.get("enable", False):
        out = _unsharp_mask_uint8(
            out,
            amount=unsharp_cfg.get(
                "amount",
                0.5,
            ),
            radius=unsharp_cfg.get(
                "radius",
                1.5,
            ),
        )

    return out

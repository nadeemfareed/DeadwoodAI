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


def _enhance_linear_contrast(img: np.ndarray, strength: float) -> np.ndarray:
    """Boost existing bright and dark ridges using the luminance Hessian."""
    lum = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    response = np.zeros_like(lum)
    for sigma in (1.0, 2.0, 3.0):
        smooth = cv2.GaussianBlur(lum, (0, 0), sigma)
        xx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, scale=0.25)
        yy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, scale=0.25)
        xy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, scale=0.25)
        mean = (xx + yy) * 0.5
        radius = np.hypot((xx - yy) * 0.5, xy)
        # Similar curvature in both directions indicates a blob.
        line = -np.sign(mean) * 2 * np.minimum(np.abs(mean), radius) * sigma**2
        stronger = np.abs(line) > np.abs(response)
        response[stronger] = line[stronger]
    offset = np.clip(response * strength, -18, 18)
    return np.rint(np.clip(img.astype(np.float32) + offset[..., None], 0, 255)).astype(np.uint8)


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

    if preprocess_cfg.get("mode") == "linear-contrast":
        strength = float(preprocess_cfg.get("strength", 0.75))
        if not 0 <= strength <= 1:
            raise ValueError("Linear contrast strength must be between 0 and 1")
        return _enhance_linear_contrast(img_uint8, strength)

    if preprocess_cfg.get("mode") == "illumination-clahe":
        # Experimental P3: illumination correction, CLAHE and 35% blend.
        # This branch deliberately bypasses the legacy gamma/CLAHE chain.
        sigma = float(preprocess_cfg.get("illumination_sigma", 75.0))
        amount = float(preprocess_cfg.get("illumination_amount", 0.50))
        strength = float(preprocess_cfg.get("strength", 0.35))
        clip = float(preprocess_cfg.get("clahe_clip", 1.5))
        grid = int(preprocess_cfg.get("clahe_grid", 8))
        if sigma <= 0 or not 0 <= amount <= 1 or not 0 <= strength <= 1 or clip <= 0 or grid < 1:
            raise ValueError("Invalid illumination-clahe parameters")
        lab = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2LAB)
        lum, aa, bb = cv2.split(lab)
        bg = cv2.GaussianBlur(lum, (0, 0), sigmaX=sigma, sigmaY=sigma).astype(np.float32)
        corrected = np.clip(lum.astype(np.float32) - amount * (bg - float(bg.mean())), 0, 255).astype(np.uint8)
        illum = cv2.cvtColor(cv2.merge((corrected, aa, bb)), cv2.COLOR_LAB2RGB)
        lab2 = cv2.cvtColor(illum, cv2.COLOR_RGB2LAB)
        ll, a2, b2 = cv2.split(lab2)
        enhanced = cv2.cvtColor(cv2.merge((cv2.createCLAHE(clipLimit=clip, tileGridSize=(grid, grid)).apply(ll), a2, b2)), cv2.COLOR_LAB2RGB)
        return cv2.addWeighted(img_uint8, 1.0-strength, enhanced, strength, 0)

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

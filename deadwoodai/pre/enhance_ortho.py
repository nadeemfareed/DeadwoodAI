from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.enums import Resampling

import cv2


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, 0, 255)
    return arr.astype(np.uint8)


def _percentile_stretch_band(b: np.ndarray, p_low: float, p_high: float) -> np.ndarray:
    finite = np.isfinite(b)
    if not np.any(finite):
        return b
    lo = np.percentile(b[finite], p_low)
    hi = np.percentile(b[finite], p_high)
    if hi <= lo:
        return b
    out = (b - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0)


def _apply_gamma01(b01: np.ndarray, gamma: float) -> np.ndarray:
    if gamma is None or gamma == 1.0:
        return b01
    gamma = float(gamma)
    if gamma <= 0:
        return b01
    return np.power(b01, 1.0 / gamma)


def enhance_raster(
    *,
    in_tif: str,
    out_tif: str,
    method: str = "percentile",
    p_low: float = 2.0,
    p_high: float = 98.0,
    gamma: float = 1.0,
    clahe: bool = False,
    compress: str = "deflate",
) -> str:
    """
    Enhancement that works for NAIP + UAV orthos.

    - Reads input as float32
    - Per-band percentile stretch -> 0..1
    - Optional gamma
    - Writes 8-bit GeoTIFF for visualization/segmentation friendliness
      (If you want to preserve original dtype, we can add a flag later.)

    CLAHE is applied per band in uint8.
    """
    in_tif = str(in_tif)
    out_tif = str(out_tif)

    with rasterio.open(in_tif) as src:
        profile = src.profile.copy()
        data = src.read()  # (bands, H, W)

        # Convert to float32 for processing
        data_f = data.astype(np.float32)

        if method != "percentile":
            raise ValueError("Only method='percentile' supported currently.")

        # Stretch each band
        out01 = np.zeros_like(data_f, dtype=np.float32)
        for i in range(data_f.shape[0]):
            b = data_f[i]
            b01 = _percentile_stretch_band(b, p_low, p_high)
            b01 = _apply_gamma01(b01, gamma)
            out01[i] = b01

        # Convert to 8-bit
        out8 = _to_uint8(out01 * 255.0)

        # Optional CLAHE (local contrast)
        if clahe:
            clahe_op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            for i in range(out8.shape[0]):
                out8[i] = clahe_op.apply(out8[i])

        profile.update(
            dtype=rasterio.uint8,
            compress=compress,
            tiled=True,
            blockxsize=512,
            blockysize=512,
            BIGTIFF="IF_SAFER",
        )

        Path(out_tif).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_tif, "w", **profile) as dst:
            dst.write(out8)

    return out_tif
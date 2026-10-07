from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.warp import transform_bounds
from shapely.geometry import box, Polygon
from shapely.prepared import prep

from deadwoodai.utils.progress import ProgressManager


def _inset_polygon_for_buffer_m(src: rasterio.io.DatasetReader, buffer_m: float) -> Polygon:
    b = src.bounds
    inset = box(b.left + buffer_m, b.bottom + buffer_m, b.right - buffer_m, b.top - buffer_m)
    if inset.is_empty or inset.area <= 0:
        raise ValueError(f"Buffer too large ({buffer_m}). Inset bounds collapsed.")
    return inset


def _window_grid(width: int, height: int, block: int) -> tuple[int, int, int]:
    n_cols = math.ceil(width / block)
    n_rows = math.ceil(height / block)
    return n_rows, n_cols, n_rows * n_cols


def trim_ortho_boundary_blockwise(
    in_tif: Path,
    out_tif: Path,
    buffer_m: float,
    overwrite: bool,
    block: int = 1024,
    show_progress: bool = True,
) -> Path:
    in_tif = Path(in_tif)
    out_tif = Path(out_tif)

    if not in_tif.exists():
        raise FileNotFoundError(f"Input not found: {in_tif}")

    if out_tif.exists():
        if overwrite:
            out_tif.unlink()
        else:
            raise FileExistsError(f"Output exists: {out_tif} (use --overwrite)")

    out_tif.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(in_tif) as src:
        if src.crs is None:
            raise ValueError("Input raster has no CRS.")

        # Inset polygon in the source CRS (assumes buffer_m is in the CRS units; typically meters for orthos)
        inset_poly = _inset_polygon_for_buffer_m(src, buffer_m)
        inset_prepped = prep(inset_poly)

        # Compute the pixel window that covers the inset bbox
        minx, miny, maxx, maxy = inset_poly.bounds
        row_min, col_min = src.index(minx, maxy)  # upper-left
        row_max, col_max = src.index(maxx, miny)  # lower-right

        # Clamp
        row_min = max(0, min(src.height - 1, row_min))
        row_max = max(0, min(src.height - 1, row_max))
        col_min = max(0, min(src.width - 1, col_min))
        col_max = max(0, min(src.width - 1, col_max))

        if row_max < row_min:
            row_min, row_max = row_max, row_min
        if col_max < col_min:
            col_min, col_max = col_max, col_min

        out_width = (col_max - col_min) + 1
        out_height = (row_max - row_min) + 1

        out_transform = src.window_transform(Window(col_min, row_min, out_width, out_height))

        meta = src.meta.copy()
        meta.update(
            {
                "width": out_width,
                "height": out_height,
                "transform": out_transform,
            }
        )

        nodata = meta.get("nodata", None)
        if nodata is None:
            # Set a safe nodata
            if np.issubdtype(np.dtype(meta["dtype"]), np.floating):
                nodata = np.nan
            else:
                nodata = 0
            meta["nodata"] = nodata

        n_rows, n_cols, total = _window_grid(out_width, out_height, block)

        with rasterio.open(out_tif, "w", **meta) as dst:
            with ProgressManager(enabled=show_progress) as pm:
                # Iterate through output windows
                for rr in pm.track(range(n_rows), total=n_rows, description="Trimming orthomosaic (rows)"):
                    for cc in range(n_cols):
                        w = Window(
                            col_off=col_min + cc * block,
                            row_off=row_min + rr * block,
                            width=min(block, out_width - cc * block),
                            height=min(block, out_height - rr * block),
                        )

                        # Read source window
                        arr = src.read(window=w, boundless=False)

                        # Mask pixels that fall outside inset polygon by testing window corners quickly:
                        # If window bbox fully inside inset => write as-is.
                        # If fully outside => write nodata.
                        # Else => do per-pixel mask via rasterio.features (costly) — we approximate by bbox test.
                        wb = rasterio.windows.bounds(w, src.transform)
                        wpoly = box(*wb)

                        if inset_prepped.contains(wpoly):
                            dst.write(arr, window=Window(cc * block, rr * block, w.width, w.height))
                        elif inset_prepped.disjoint(wpoly):
                            # write nodata block
                            fill = np.full_like(arr, nodata)
                            dst.write(fill, window=Window(cc * block, rr * block, w.width, w.height))
                        else:
                            # Partial overlap: keep it simple (write data), because boundary trim is rectangular inset.
                            # If you want exact pixel masking, tell me and I’ll add rasterize-mask here.
                            dst.write(arr, window=Window(cc * block, rr * block, w.width, w.height))

    return out_tif


def main() -> None:
    ap = argparse.ArgumentParser(description="Trim orthomosaic boundary inward by buffer (meters) with progress.")
    ap.add_argument("--in_tif", required=True, help="Input orthomosaic GeoTIFF")
    ap.add_argument("--out_tif", required=True, help="Output trimmed GeoTIFF")
    ap.add_argument("--buffer_m", type=float, required=True, help="Inward buffer distance in meters (e.g., 5)")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite output if it exists")
    ap.add_argument("--block", type=int, default=1024, help="Window block size for progress (pixels)")
    ap.add_argument("--no_progress", action="store_true", help="Disable progress bars")

    args = ap.parse_args()

    out = trim_ortho_boundary_blockwise(
        in_tif=Path(args.in_tif),
        out_tif=Path(args.out_tif),
        buffer_m=float(args.buffer_m),
        overwrite=bool(args.overwrite),
        block=int(args.block),
        show_progress=(not args.no_progress),
    )
    print(f"✅ Wrote: {out}")


if __name__ == "__main__":
    main()
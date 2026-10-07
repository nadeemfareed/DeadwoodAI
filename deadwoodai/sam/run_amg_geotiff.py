import os
import math
import argparse
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

import torch
import rasterio
from rasterio.windows import Window

import geopandas as gpd

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

from deadwoodai.models import resolve_sam_checkpoint
from deadwoodai.sam.profiles import get_sam_profile
from deadwoodai.sam.execution import resolve_sam_execution_policy
from .utils_geo import mask_to_polygons, robust_uint8_rgb, preprocess_rgb_uint8


def read_rgb_tile(ds, window: Window, preprocess_cfg=None):
    """
    Read RGB (bands 1,2,3) from GeoTIFF window -> uint8 image (H,W,3),
    then optionally apply YAML-driven preprocessing.
    """
    arr = ds.read([1, 2, 3], window=window)   # (3,H,W)
    arr = np.transpose(arr, (1, 2, 0))        # (H,W,3)
    img = robust_uint8_rgb(arr)

    if preprocess_cfg:
        img = preprocess_rgb_uint8(img, preprocess_cfg)

    return img


def load_cfg(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8-sig") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config did not parse to a dictionary: {path}")
    return cfg


def resolve_out_gpkg(cfg: dict, input_tif: str) -> str:
    out = cfg.get("out_gpkg", "AUTO")
    if (out is None) or (str(out).strip() == "") or (str(out).strip().upper() == "AUTO"):
        in_path = os.path.abspath(input_tif)
        in_dir = os.path.dirname(in_path)
        in_stem = os.path.splitext(os.path.basename(in_path))[0]
        return os.path.join(in_dir, f"{in_stem}_sam_segments.gpkg")
    return str(out)


def _tile_grid_shape(width: int, height: int, tile_size: int, overlap: int) -> tuple[int, int]:
    stride = int(tile_size) - int(overlap)
    if stride <= 0:
        raise ValueError(f"Invalid tiling: tile_size={tile_size} must be > overlap={overlap}")
    return (
        max(1, math.ceil((int(width) - int(overlap)) / stride)),
        max(1, math.ceil((int(height) - int(overlap)) / stride)),
    )


def run_from_config(cfg: dict) -> str:
    defaults = get_sam_profile()
    input_tif = cfg.get("input_tif")
    if not input_tif:
        raise ValueError(
            "No input_tif provided.\n"
            "Either set it in YAML or pass via --input_tif"
        )

    input_tif = str(input_tif)
    if not os.path.exists(input_tif):
        raise FileNotFoundError(f"Input file not found: {input_tif}")

    sam_checkpoint = resolve_sam_checkpoint(cfg)
    model_type = cfg.get("model_type", defaults["model_type"])
    requested_device = cfg.get("device", defaults["device"])

    preprocess_cfg = cfg.get("preprocess", defaults["preprocess"])

    out_gpkg = resolve_out_gpkg(cfg, input_tif)
    out_layer = cfg.get("out_layer", "sam_segments")

    use_tiles = bool(cfg.get("use_tiles", defaults["use_tiles"]))
    tile_size = int(cfg.get("tile_size", defaults["tile_size"]))
    overlap = int(cfg.get("overlap", defaults["overlap"]))

    points_per_side = int(cfg.get("points_per_side", defaults["points_per_side"]))

    # --------------------------------------------------------
    # P4A - hardware-aware SAM execution policy
    #
    # points_per_batch controls execution batching only.
    # It does NOT alter the SAM prompt grid or scientific
    # segmentation profile.
    #
    # Explicit config/CLI values always override auto policy.
    # --------------------------------------------------------
    explicit_points_per_batch = cfg.get("points_per_batch", None)

    cuda_available = torch.cuda.is_available()

    if cuda_available:
        gpu_props = torch.cuda.get_device_properties(0)
        gpu_name = torch.cuda.get_device_name(0)
        total_vram_bytes = int(gpu_props.total_memory)
    else:
        gpu_name = None
        total_vram_bytes = 0

    execution_policy = resolve_sam_execution_policy(
        requested_device=requested_device,
        cuda_available=cuda_available,
        total_vram_bytes=total_vram_bytes,
        gpu_name=gpu_name,
        explicit_points_per_batch=explicit_points_per_batch,
    )

    device = execution_policy.device
    points_per_batch = execution_policy.points_per_batch

    if (
        str(requested_device).lower() == "cuda"
        and device == "cpu"
    ):
        print(
            "WARNING: CUDA requested but not available. "
            "Falling back to CPU."
        )

    pred_iou_thresh = float(cfg.get("pred_iou_thresh", defaults["pred_iou_thresh"]))
    stability_score_thresh = float(cfg.get("stability_score_thresh", defaults["stability_score_thresh"]))
    box_nms_thresh = float(cfg.get("box_nms_thresh", defaults["box_nms_thresh"]))
    min_mask_region_area = int(cfg.get("min_mask_region_area", defaults["min_mask_region_area"]))

    min_poly_area_map = float(cfg.get("min_poly_area_map", defaults["min_poly_area_map"]))
    max_poly_area_map = float(cfg.get("max_poly_area_map", defaults["max_poly_area_map"]))
    simplify_tol = float(cfg.get("simplify_tolerance", defaults["simplify_tolerance"]))

    print(f"[INFO] Input TIFF      : {input_tif}")
    print(f"[INFO] SAM checkpoint  : {sam_checkpoint}")
    print(f"[INFO] Model type      : {model_type}")
    print(f"[INFO] Device          : {device}")
    print(f"[INFO] Output GPKG     : {out_gpkg}")
    print(f"[INFO] Exec policy     : {execution_policy.policy_name}")
    print(f"[INFO] Points/batch    : {points_per_batch}")
    print(f"[INFO] Batch reason    : {execution_policy.reason}")

    if device == "cuda":
        print(f"[INFO] CUDA GPU        : {execution_policy.gpu_name}")
        print(f"[INFO] CUDA VRAM       : {execution_policy.total_vram_gib:.1f} GiB")

    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)

    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=points_per_side,
        points_per_batch=points_per_batch,
        pred_iou_thresh=pred_iou_thresh,
        stability_score_thresh=stability_score_thresh,
        box_nms_thresh=box_nms_thresh,
        min_mask_region_area=min_mask_region_area,
    )

    out_dir = os.path.dirname(out_gpkg)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    geoms = []
    records = []

    with rasterio.open(input_tif) as ds:
        crs = ds.crs
        base_transform = ds.transform
        width, height = ds.width, ds.height

        if not use_tiles:
            img = read_rgb_tile(ds, Window(0, 0, width, height), preprocess_cfg=preprocess_cfg)
            masks = mask_generator.generate(img)

            for m in tqdm(masks, desc="Converting masks -> polygons"):
                seg = m["segmentation"]
                polys = mask_to_polygons(seg, base_transform, simplify_tol=simplify_tol)
                for poly in polys:
                    if (poly.area >= min_poly_area_map) and (poly.area <= max_poly_area_map):
                        geoms.append(poly)
                        records.append({
                            "pred_iou": float(m.get("predicted_iou", np.nan)),
                            "stability": float(m.get("stability_score", np.nan)),
                            "area_px": int(m.get("area", 0)),
                        })
        else:
            stride = tile_size - overlap
            if stride <= 0:
                raise ValueError(f"Invalid tiling: tile_size={tile_size} must be > overlap={overlap}")

            # Always process at least one tile. Small rasters can be
            # smaller than the configured overlap (e.g. 167 px NAIP AOI
            # with 1024 px tiles / 256 px overlap). Without max(1, ...),
            # the previous formula produced a zero-row/zero-column grid
            # and SAM was never executed.
            n_cols, n_rows = _tile_grid_shape(width, height, tile_size, overlap)

            total_tiles = n_rows * n_cols
            tile_index = 0
            run_start = time.perf_counter()

            # P2 performance instrumentation.
            perf_read_s = 0.0
            perf_sam_s = 0.0
            perf_polygon_s = 0.0
            perf_masks = 0
            perf_polygons = 0
            perf_processed_tiles = 0

            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()

            for r in tqdm(range(n_rows), desc="Rows"):
                for c in range(n_cols):
                    tile_index += 1
                    tile_start = time.perf_counter()
                    col_off = c * stride
                    row_off = r * stride
                    w = min(tile_size, width - col_off)
                    h = min(tile_size, height - row_off)
                    if w <= 0 or h <= 0:
                        continue

                    window = Window(col_off, row_off, w, h)

                    # --------------------------------------------------
                    # P2.1 - raster I/O + preprocessing
                    # --------------------------------------------------
                    t_read = time.perf_counter()

                    img = read_rgb_tile(
                        ds,
                        window,
                        preprocess_cfg=preprocess_cfg,
                    )

                    read_s = time.perf_counter() - t_read

                    tile_transform = rasterio.windows.transform(
                        window,
                        base_transform,
                    )

                    # --------------------------------------------------
                    # P2.2 - SAM inference
                    #
                    # CUDA is asynchronous. Synchronization is required
                    # here for scientifically meaningful wall-clock
                    # inference timing.
                    # --------------------------------------------------
                    if device == "cuda":
                        torch.cuda.synchronize()

                    t_sam = time.perf_counter()

                    masks = mask_generator.generate(img)

                    if device == "cuda":
                        torch.cuda.synchronize()

                    sam_s = time.perf_counter() - t_sam

                    # --------------------------------------------------
                    # P2.3 - mask -> map polygon conversion
                    # --------------------------------------------------
                    t_polygon = time.perf_counter()

                    tile_polygons = 0

                    for m in masks:
                        seg = m["segmentation"]

                        polys = mask_to_polygons(
                            seg,
                            tile_transform,
                            simplify_tol=simplify_tol,
                        )

                        for poly in polys:
                            if (
                                poly.area >= min_poly_area_map
                                and poly.area <= max_poly_area_map
                            ):
                                geoms.append(poly)

                                records.append({
                                    "pred_iou": float(
                                        m.get("predicted_iou", np.nan)
                                    ),
                                    "stability": float(
                                        m.get("stability_score", np.nan)
                                    ),
                                    "area_px": int(
                                        m.get("area", 0)
                                    ),
                                })

                                tile_polygons += 1

                    polygon_s = time.perf_counter() - t_polygon

                    perf_read_s += read_s
                    perf_sam_s += sam_s
                    perf_polygon_s += polygon_s
                    perf_masks += len(masks)
                    perf_polygons += tile_polygons
                    perf_processed_tiles += 1

                    tile_total_s = time.perf_counter() - tile_start

                    if device == "cuda":
                        peak_alloc_gb = (
                            torch.cuda.max_memory_allocated()
                            / (1024 ** 3)
                        )
                        peak_reserved_gb = (
                            torch.cuda.max_memory_reserved()
                            / (1024 ** 3)
                        )
                    else:
                        peak_alloc_gb = 0.0
                        peak_reserved_gb = 0.0

                    print(
                        f"[PERF] tile={tile_index}/{total_tiles} | "
                        f"read={read_s:.2f}s | "
                        f"SAM={sam_s:.2f}s | "
                        f"poly={polygon_s:.2f}s | "
                        f"total={tile_total_s:.2f}s | "
                        f"masks={len(masks)} | "
                        f"kept={tile_polygons} | "
                        f"GPU_alloc={peak_alloc_gb:.2f}GiB | "
                        f"GPU_reserved={peak_reserved_gb:.2f}GiB"
                    )

                    if tile_index == 1 or tile_index % 10 == 0 or tile_index == total_tiles:
                        elapsed = time.perf_counter() - run_start
                        rate = elapsed / tile_index
                        eta = rate * (total_tiles - tile_index)
                        print(
                            f"[PROGRESS] tile {tile_index}/{total_tiles} | "
                            f"last={time.perf_counter()-tile_start:.1f}s | "
                            f"avg={rate:.1f}s/tile | ETA={eta/60:.1f} min | "
                            f"polygons={len(geoms)}"
                        )

    if use_tiles and perf_processed_tiles > 0:
        measured_s = (
            perf_read_s
            + perf_sam_s
            + perf_polygon_s
        )

        print("")
        print("========== DEADWOODAI PERFORMANCE ==========")
        print(f"Processed tiles : {perf_processed_tiles}")
        print(f"Read/preprocess : {perf_read_s:.2f} s")
        print(f"SAM inference   : {perf_sam_s:.2f} s")
        print(f"Polygonization  : {perf_polygon_s:.2f} s")
        print(f"SAM masks       : {perf_masks}")
        print(f"Kept polygons   : {perf_polygons}")

        if measured_s > 0:
            print(
                f"Read share      : "
                f"{100.0 * perf_read_s / measured_s:.1f}%"
            )
            print(
                f"SAM share       : "
                f"{100.0 * perf_sam_s / measured_s:.1f}%"
            )
            print(
                f"Polygon share   : "
                f"{100.0 * perf_polygon_s / measured_s:.1f}%"
            )

        print(
            f"Mean SAM/tile   : "
            f"{perf_sam_s / perf_processed_tiles:.2f} s"
        )

        print(
            f"Mean total/tile : "
            f"{(time.perf_counter() - run_start) / perf_processed_tiles:.2f} s"
        )

        if device == "cuda":
            print(
                f"Peak GPU alloc  : "
                f"{torch.cuda.max_memory_allocated() / (1024 ** 3):.2f} GiB"
            )
            print(
                f"Peak GPU reserve: "
                f"{torch.cuda.max_memory_reserved() / (1024 ** 3):.2f} GiB"
            )

        print("============================================")
        print("")

    if len(geoms) == 0:
        print("WARNING: no polygons generated.")
        gdf = gpd.GeoDataFrame(records, geometry=[], crs=crs)
    else:
        gdf = gpd.GeoDataFrame(records, geometry=geoms, crs=crs)

    gdf.to_file(out_gpkg, layer=out_layer, driver="GPKG")
    print(f"Saved {len(gdf)} polygons -> {out_gpkg} (layer={out_layer})")
    return out_gpkg


def run_from_config_path(config_path: str) -> str:
    cfg = load_cfg(config_path)
    return run_from_config(cfg)


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="DeadwoodAI: SAM AMG for GeoTIFF -> polygons (GPKG)"
    )
    ap.add_argument("--config", required=True, help="Path to configs/sam_amg.yaml")
    ap.add_argument("--input_tif", default=None, help="Override input GeoTIFF")
    ap.add_argument("--out_gpkg", default=None, help="Override output GPKG")
    ap.add_argument("--device", default=None, help="Override device (cpu/cuda/auto)")
    args = ap.parse_args(argv)

    cfg = load_cfg(args.config)

    if args.input_tif:
        cfg["input_tif"] = args.input_tif

    if args.out_gpkg:
        cfg["out_gpkg"] = args.out_gpkg

    if args.device:
        cfg["device"] = args.device

    out = run_from_config(cfg)
    print(f"[OK] Output written to: {out}")
    return out


if __name__ == "__main__":
    main()
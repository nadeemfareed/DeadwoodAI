import os
import math
import argparse
import numpy as np
from tqdm import tqdm

import torch
import rasterio
from rasterio.windows import Window

import geopandas as gpd

from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

from .utils_geo import mask_to_polygons, robust_uint8_rgb, preprocess_rgb_uint8


def read_rgb_tile(ds, window: Window, preprocess_cfg=None):
    """
    Read RGB (bands 1,2,3) from GeoTIFF window -> uint8 image (H,W,3),
    then optionally apply YAML-driven preprocessing (brightness suppression + contrast enhancement).
    """
    arr = ds.read([1, 2, 3], window=window)   # (3,H,W)
    arr = np.transpose(arr, (1, 2, 0))        # (H,W,3)
    img = robust_uint8_rgb(arr)

    # Optional preprocessing (CLAHE/percentile/gamma/unsharp)
    if preprocess_cfg:
        img = preprocess_rgb_uint8(img, preprocess_cfg)

    return img


def load_cfg(path: str) -> dict:
    import yaml
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_out_gpkg(cfg: dict, input_tif: str) -> str:
    """
    If cfg['out_gpkg'] is missing/empty/"AUTO", save next to input tif:
      <input_dir>/<input_stem>_sam_segments.gpkg
    Otherwise use cfg['out_gpkg'] as provided.
    """
    out = cfg.get("out_gpkg", "AUTO")
    if (out is None) or (str(out).strip() == "") or (str(out).strip().upper() == "AUTO"):
        in_path = os.path.abspath(input_tif)
        in_dir = os.path.dirname(in_path)
        in_stem = os.path.splitext(os.path.basename(in_path))[0]
        return os.path.join(in_dir, f"{in_stem}_sam_segments.gpkg")
    return str(out)


def main():
    ap = argparse.ArgumentParser(description="DeadwoodSeg: SAM AMG for GeoTIFF -> polygons (GPKG)")
    ap.add_argument("--config", required=True, help="Path to configs/sam_amg.yaml")
    args = ap.parse_args()

    cfg = load_cfg(args.config)

    input_tif = cfg["input_tif"]
    sam_checkpoint = cfg["sam_checkpoint"]
    model_type = cfg.get("model_type", "vit_h")
    device = cfg.get("device", "auto")
    # device can be: 'cpu', 'cuda', or 'auto'
    d = str(device).lower()
    if d in ('auto','cuda_if_available','gpu'):
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    elif d == 'cuda' and (not torch.cuda.is_available()):
        print('WARNING: CUDA requested but not available. Falling back to CPU.')
        device = 'cpu'

    # NEW: preprocessing config block from YAML
    preprocess_cfg = cfg.get("preprocess", None)

    # NEW: auto output next to input (if out_gpkg missing or "AUTO")
    out_gpkg = resolve_out_gpkg(cfg, input_tif)
    out_layer = cfg.get("out_layer", "sam_segments")

    use_tiles = bool(cfg.get("use_tiles", True))
    tile_size = int(cfg.get("tile_size", 1024))
    overlap = int(cfg.get("overlap", 128))

    points_per_side = int(cfg.get("points_per_side", 32))
    pred_iou_thresh = float(cfg.get("pred_iou_thresh", 0.88))
    stability_score_thresh = float(cfg.get("stability_score_thresh", 0.92))
    box_nms_thresh = float(cfg.get("box_nms_thresh", 0.7))
    min_mask_region_area = int(cfg.get("min_mask_region_area", 300))

    min_poly_area_map = float(cfg.get("min_poly_area_map", 0.0))
    max_poly_area_map = float(cfg.get("max_poly_area_map", 1.0e12))
    simplify_tol = float(cfg.get("simplify_tolerance", 0.0))

    if device == "cuda" and not torch.cuda.is_available():
        print("WARNING: CUDA requested but not available. Falling back to CPU.")
        device = "cpu"

    # Load SAM
    sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
    sam.to(device=device)

    mask_generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=points_per_side,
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

            n_cols = math.ceil((width - overlap) / stride)
            n_rows = math.ceil((height - overlap) / stride)

            for r in tqdm(range(n_rows), desc="Rows"):
                for c in range(n_cols):
                    col_off = c * stride
                    row_off = r * stride
                    w = min(tile_size, width - col_off)
                    h = min(tile_size, height - row_off)
                    if w <= 0 or h <= 0:
                        continue

                    window = Window(col_off, row_off, w, h)
                    img = read_rgb_tile(ds, window, preprocess_cfg=preprocess_cfg)

                    tile_transform = rasterio.windows.transform(window, base_transform)
                    masks = mask_generator.generate(img)

                    for m in masks:
                        seg = m["segmentation"]
                        polys = mask_to_polygons(seg, tile_transform, simplify_tol=simplify_tol)
                        for poly in polys:
                            if (poly.area >= min_poly_area_map) and (poly.area <= max_poly_area_map):
                                geoms.append(poly)
                                records.append({
                                    "pred_iou": float(m.get("predicted_iou", np.nan)),
                                    "stability": float(m.get("stability_score", np.nan)),
                                    "area_px": int(m.get("area", 0)),
                                    "tile_r": r,
                                    "tile_c": c,
                                })

    gdf = gpd.GeoDataFrame(records, geometry=geoms, crs=crs)
    if "class" not in gdf.columns:
        gdf["class"] = ""  # ArcGIS labeling field

    # overwrite output if exists
    if os.path.exists(out_gpkg):
        os.remove(out_gpkg)

    gdf.to_file(out_gpkg, layer=out_layer, driver="GPKG")

    print(f"Saved polygons: {out_gpkg} (layer={out_layer})")
    print(f"Total segments: {len(gdf)}")
    print("Next: Open the GPKG in ArcGIS, fill 'class', dissolve by class.")


if __name__ == "__main__":
    main()

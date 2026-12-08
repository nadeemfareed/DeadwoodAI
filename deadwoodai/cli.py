from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

from deadwoodai.sam.profiles import get_sam_profile
from deadwoodai.post.profiles import get_post_profile



def build_parser() -> argparse.ArgumentParser:
    sam_defaults = get_sam_profile()
    post_defaults = get_post_profile()

    p = argparse.ArgumentParser(
        prog="deadwoodai",
        description="DeadwoodAI: geospatial deadwood segmentation, log extraction, and analysis"
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    from deadwoodai.assessment.cli import add_parser as add_assessment_parser
    add_assessment_parser(sub)

    # -------------------------------------------------
    # info
    # -------------------------------------------------
    info = sub.add_parser("info", help="Print package info")
    info.add_argument("--version", action="store_true", help="Print version and exit")

    # -------------------------------------------------
    # doctor
    # -------------------------------------------------
    sub.add_parser("doctor", help="Check DeadwoodAI runtime, geospatial stack, SAM checkpoint, and GPU")

    cnn = sub.add_parser("cnn", help="Prepare labels, train U-Net, predict probability, and vectorize candidates")
    cnn_sub = cnn.add_subparsers(dest="cnn_cmd", required=True)
    cnn_prepare = cnn_sub.add_parser("prepare", help="Build contracted wood labels and reviewed background")
    cnn_prepare.add_argument("--manifest", required=True, type=Path)
    cnn_prepare.add_argument("--output", required=True, type=Path)
    cnn_prepare.add_argument("--inset-m", type=float, default=0.03)
    cnn_prepare.add_argument("--boundary-ring-m", type=float, default=0.0,
                             help="Opt-in provisional background band outside training SAM polygons, in metres")
    cnn_prepare.add_argument("--boundary-guard-m", type=float, default=0.0,
                             help="Unknown gap between training polygons and the exterior background band")
    cnn_train = cnn_sub.add_parser("train", help="Train a compact U-Net with masked noise-tolerant loss")
    cnn_train.add_argument("--dataset", required=True, type=Path)
    cnn_train.add_argument("--output", required=True, type=Path)
    cnn_train.add_argument("--epochs", type=int, default=20)
    cnn_train.add_argument("--tile-size", type=int, default=256)
    cnn_train.add_argument("--batch-size", type=int, default=4)
    cnn_train.add_argument("--base-channels", type=int, default=16)
    cnn_train.add_argument("--learning-rate", type=float, default=0.001)
    cnn_train.add_argument("--loss-q", type=float, default=0.7, help="GCE noise tolerance; zero uses cross entropy")
    cnn_train.add_argument("--pseudo-weight", type=float, default=0.5)
    cnn_train.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cnn_train.add_argument("--seed", type=int, default=0)
    cnn_train.add_argument("--resume", type=Path)
    cnn_predict = cnn_sub.add_parser("predict", help="Write a georeferenced wood-probability GeoTIFF")
    cnn_predict.add_argument("--input", required=True, type=Path)
    cnn_predict.add_argument("--checkpoint", required=True, type=Path)
    cnn_predict.add_argument("--output", required=True, type=Path)
    cnn_predict.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cnn_predict.add_argument("--tile-size", type=int, default=256)
    cnn_predict.add_argument("--halo", type=int, default=32)
    cnn_vectorize = cnn_sub.add_parser(
        "vectorize", help="Convert a wood-probability raster to candidate polygons"
    )
    cnn_vectorize.add_argument("--probability", required=True, type=Path)
    cnn_vectorize.add_argument("--output", required=True, type=Path)
    cnn_vectorize.add_argument("--threshold", type=float, default=0.5)
    cnn_vectorize.add_argument("--min-area-m2", type=float, default=0.1)
    cnn_vectorize.add_argument("--mask-output", type=Path,
                               help="Optional binary-mask GeoTIFF path (default: next to output)")
    cnn_vectorize.add_argument("--overwrite", action="store_true",
                               help="Replace existing vector and mask outputs")
    cnn_quantify = cnn_sub.add_parser("quantify", help="Keep wood polygons unsplit; measure stem profiles and 10/30 m area-volume grids")
    cnn_quantify.add_argument("--polygons", required=True, type=Path)
    cnn_quantify.add_argument("--reference-raster", required=True, type=Path)
    cnn_quantify.add_argument("--output", required=True, type=Path)
    cnn_quantify.add_argument("--stem-axes", type=Path, help="Optional reviewed axes with unique stem_id and one-based source_id")
    cnn_quantify.add_argument("--coverage-reference", type=Path, help="Raster whose NoData mask defines observed coverage")
    cnn_quantify.add_argument("--grid-reference", type=Path, help="30 m Landsat/HLS raster defining exact grid alignment")
    cnn_quantify.add_argument("--profile-spacing-m", type=float, default=.2)
    cnn_quantify.add_argument("--min-length-m", type=float, default=1.)
    cnn_quantify.add_argument("--diameter-scale", type=float, default=1., help="Optional reference-calibrated multiplier of measured diameters")
    cnn_quantify.add_argument("--split-junctions", action="store_true", help="Export a separate optional split set; primary polygons stay intact")
    cnn_sam = cnn_sub.add_parser("refine-sam", help="Use CNN candidate boxes to prompt native SAM boundaries")
    cnn_sam.add_argument("--input", required=True, type=Path)
    cnn_sam.add_argument("--probability", required=True, type=Path)
    cnn_sam.add_argument("--sam-checkpoint", required=True, type=Path)
    cnn_sam.add_argument("--output", required=True, type=Path)
    cnn_sam.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    cnn_sam.add_argument("--model-type", choices=["vit_h", "vit_l", "vit_b"], default="vit_h")
    cnn_sam.add_argument("--threshold", type=float, default=.5)
    cnn_sam.add_argument("--min-area-m2", type=float, default=.1)
    cnn_sam.add_argument("--min-length-m", type=float, default=1.)
    cnn_sam.add_argument("--tile-size", type=int, default=1024)
    cnn_sam.add_argument("--overlap", type=int, default=256)
    cnn_sam.add_argument("--box-margin", type=int, default=4)
    cnn_sam.add_argument("--batch-size", type=int, default=4)
    cnn_sam.add_argument("--resume", action="store_true")

    # -------------------------------------------------
    # model
    # -------------------------------------------------
    model = sub.add_parser(
        "sam-model",
        help="Download, inspect, and verify managed SAM checkpoints",
    )
    model_sub = model.add_subparsers(dest="model_cmd", required=True)

    model_download = model_sub.add_parser(
        "download",
        help="Download a pretrained SAM checkpoint",
    )
    model_download.add_argument(
        "--model",
        default="vit_h",
        choices=["vit_h", "vit_l", "vit_b"],
    )
    model_download.add_argument(
        "--force",
        action="store_true",
        help="Redownload even if the model already exists",
    )

    model_status = model_sub.add_parser(
        "status",
        help="Show model installation status",
    )
    model_status.add_argument(
        "--model",
        default="vit_h",
        choices=["vit_h", "vit_l", "vit_b"],
    )

    model_verify = model_sub.add_parser(
        "verify",
        help="Verify the local model file",
    )
    model_verify.add_argument(
        "--model",
        default="vit_h",
        choices=["vit_h", "vit_l", "vit_b"],
    )

    model_path = model_sub.add_parser(
        "path",
        help="Print the expected local model path",
    )
    model_path.add_argument(
        "--model",
        default="vit_h",
        choices=["vit_h", "vit_l", "vit_b"],
    )

    model_export = model_sub.add_parser("export", help="Copy a verified model into a migration bundle")
    model_export.add_argument("--model", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    model_export.add_argument("--destination", required=True, help="Destination directory or .pth path")

    model_import = model_sub.add_parser("import", help="Import a checkpoint from a migration bundle")
    model_import.add_argument("--model", default="vit_h", choices=["vit_h", "vit_l", "vit_b"])
    model_import.add_argument("--source", required=True, help="Source .pth checkpoint")

    # -------------------------------------------------
    # predict: local GeoTIFF -> segmentation -> logs -> analysis
    # -------------------------------------------------
    pred = sub.add_parser("predict", help="Run the complete DeadwoodAI workflow on a local GeoTIFF")
    pred.add_argument("--input", required=True, help="Input georeferenced RGB GeoTIFF")
    pred.add_argument("--output", required=True, help="Output directory")
    pred.add_argument("--device", default="auto", help="auto/cpu/cuda")
    pred.add_argument(
        "--points_per_batch",
        type=int,
        default=None,
        help=(
            "SAM prompt batch size. Default: automatic hardware-aware "
            "selection. Explicit values override the execution policy."
        ),
    )
    pred.add_argument("--no_analysis", action="store_true", help="Skip statistics, distributions, and CWD indicators")
    pred.add_argument("--swinir-weights", type=Path, help="Local lightweight SwinIR-S 2× checkpoint")
    pred.add_argument("--swinir-architecture", type=Path, help="Trusted local upstream network_swinir.py")
    pred.add_argument("--preprocess-mode", choices=["baseline", "illumination-clahe", "linear-contrast"], default="baseline",
                      help="Opt-in experimental P3 illumination/CLAHE instead of baseline preprocessing")

    # -------------------------------------------------
    # timeseries
    # -------------------------------------------------
    ts = sub.add_parser(
        "timeseries",
        help="Run DeadwoodAI across temporal UAS/local imagery",
    )

    src = ts.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--input-folder",
        default=None,
        help="Folder containing temporal GeoTIFF imagery",
    )
    src.add_argument(
        "--manifest",
        default=None,
        help="Explicit temporal JSON manifest",
    )
    src.add_argument(
        "--source",
        choices=["naip"],
        default=None,
        help="Remote temporal imagery source",
    )

    ts.add_argument(
        "--aoi-path",
        default=None,
        help="AOI vector used for remote temporal discovery",
    )
    ts.add_argument(
        "--year-min",
        type=int,
        default=None,
        help="First acquisition year",
    )
    ts.add_argument(
        "--year-max",
        type=int,
        default=None,
        help="Last acquisition year",
    )
    ts.add_argument(
        "--max-items",
        type=int,
        default=500,
        help="Maximum STAC items returned during discovery",
    )
    ts.add_argument(
        "--list-only",
        action="store_true",
        help="Discover acquisitions and write manifest without processing imagery",
    )

    ts.add_argument(
        "--output",
        required=True,
        help="Temporal project output directory",
    )
    ts.add_argument(
        "--device",
        default="auto",
        help="auto/cpu/cuda",
    )
    ts.add_argument(
        "--points_per_batch",
        type=int,
        default=None,
        help="Explicit SAM prompt batch size; default uses hardware policy",
    )
    ts.add_argument(
        "--no-resume",
        action="store_true",
        help="Reprocess acquisitions even when completion markers exist",
    )
    ts.add_argument(
        "--no-analysis",
        action="store_true",
        help="Skip per-acquisition statistical/CWD analysis",
    )

    # -------------------------------------------------
    # acquire-naip
    # -------------------------------------------------
    acq = sub.add_parser("acquire-naip", help="Download NAIP imagery from AOI/KML/KMZ/CSV/bbox")
    acq.add_argument("--aoi_path", default=None, help="AOI path (.shp/.gpkg/.kml/.kmz/.csv)")
    acq.add_argument("--bbox", default=None, help="BBox EPSG:4326 as 'minx,miny,maxx,maxy'")

    acq.add_argument("--acquire_root", default=None, help="Output root folder")
    acq.add_argument("--aoi_name", default=None, help="AOI display name for folder naming")
    acq.add_argument("--filename", default="naip_clip.tif", help="Output clip filename")

    acq.add_argument("--lon_col", default=None)
    acq.add_argument("--lat_col", default=None)
    acq.add_argument("--x_col", default=None)
    acq.add_argument("--y_col", default=None)
    acq.add_argument("--csv_crs", default="EPSG:4326")
    acq.add_argument("--csv_mode", choices=["points_bbox", "points_hull", "polygon"], default="points_bbox")

    acq.add_argument("--year_min", type=int, default=2018)
    acq.add_argument("--year_max", type=int, default=2025)
    acq.add_argument("--prefer", choices=["best", "all", "gsd"], default="best")
    acq.add_argument("--target_gsd", type=float, default=None)
    acq.add_argument("--target_year", type=int, default=None)
    acq.add_argument("--max_items", type=int, default=500)

    g = acq.add_mutually_exclusive_group()
    g.add_argument("--all_touched", dest="all_touched", action="store_true")
    g.add_argument("--no_all_touched", dest="all_touched", action="store_false")
    acq.set_defaults(all_touched=True)

    acq.add_argument("--compress", default="deflate")
    acq.add_argument("--list_only", action="store_true")
    acq.add_argument("--no_quiet_warnings", action="store_true")

    acq.add_argument("--enhance", action="store_true")
    acq.add_argument("--enhance_method", default="percentile", choices=["percentile"])
    acq.add_argument("--p_low", type=float, default=2.0)
    acq.add_argument("--p_high", type=float, default=98.0)
    acq.add_argument("--gamma", type=float, default=1.0)
    acq.add_argument("--clahe", action="store_true")

    # -------------------------------------------------
    # sam
    # -------------------------------------------------
    sam = sub.add_parser("sam", help="Run SAM AMG on one GeoTIFF")
    sam.add_argument("--config", default=None, help="Path to SAM YAML config")
    sam.add_argument("--in_tif", default=None, help="Input GeoTIFF. If omitted, uses remembered last imagery path.")
    sam.add_argument("--out_gpkg", default="AUTO", help="Output GPKG path or AUTO")
    sam.add_argument("--out_layer", default="sam_segments")
    sam.add_argument("--sam_checkpoint", default="AUTO", help="SAM checkpoint path, or AUTO to use the managed pretrained model")
    sam.add_argument("--model_type", default=sam_defaults["model_type"], choices=["vit_h", "vit_l", "vit_b"])
    sam.add_argument("--device", default=sam_defaults["device"], help="auto/cpu/cuda")

    sam.add_argument("--use_tiles", action="store_true", default=True)
    sam.add_argument("--no_tiles", dest="use_tiles", action="store_false")
    sam.add_argument("--tile_size", type=int, default=sam_defaults["tile_size"])
    sam.add_argument("--overlap", type=int, default=sam_defaults["overlap"])

    sam.add_argument("--points_per_side", type=int, default=sam_defaults["points_per_side"])
    sam.add_argument(
        "--points_per_batch",
        type=int,
        default=None,
        help=(
            "SAM prompt batch size. Default: automatic hardware-aware "
            "selection. Explicit values override the execution policy."
        ),
    )
    sam.add_argument("--pred_iou_thresh", type=float, default=sam_defaults["pred_iou_thresh"])
    sam.add_argument("--stability_score_thresh", type=float, default=sam_defaults["stability_score_thresh"])
    sam.add_argument("--box_nms_thresh", type=float, default=sam_defaults["box_nms_thresh"])
    sam.add_argument("--min_mask_region_area", type=int, default=sam_defaults["min_mask_region_area"])

    sam.add_argument("--min_poly_area_map", type=float, default=sam_defaults["min_poly_area_map"])
    sam.add_argument("--max_poly_area_map", type=float, default=sam_defaults["max_poly_area_map"])
    sam.add_argument("--simplify_tolerance", type=float, default=sam_defaults["simplify_tolerance"])

    sam.add_argument("--preprocess", dest="preprocess", action="store_true", help="Enable SAM input preprocessing")
    sam.add_argument("--no_preprocess", dest="preprocess", action="store_false", help="Disable SAM input preprocessing")
    sam.set_defaults(preprocess=bool(sam_defaults["preprocess"]["enable"]))
    sam.add_argument("--clip_percentiles", default=",".join(str(x) for x in sam_defaults["preprocess"]["clip_percentiles"]), help="Two comma-separated values, e.g. 1,99")
    sam.add_argument("--gamma_pre", type=float, default=sam_defaults["preprocess"]["gamma"])
    sam.add_argument("--per_channel", dest="per_channel", action="store_true")
    sam.add_argument("--no_per_channel", dest="per_channel", action="store_false")
    sam.set_defaults(per_channel=bool(sam_defaults["preprocess"]["per_channel"]))

    sam.add_argument("--clahe_pre", dest="clahe_pre", action="store_true")
    sam.add_argument("--no_clahe_pre", dest="clahe_pre", action="store_false")
    sam.set_defaults(clahe_pre=bool(sam_defaults["preprocess"]["clahe"]["enable"]))
    sam.add_argument("--clahe_clip_limit", type=float, default=sam_defaults["preprocess"]["clahe"]["clip_limit"])
    sam.add_argument("--clahe_tile_grid_size", type=int, default=sam_defaults["preprocess"]["clahe"]["tile_grid_size"])

    sam.add_argument("--unsharp", dest="unsharp", action="store_true")
    sam.add_argument("--no_unsharp", dest="unsharp", action="store_false")
    sam.set_defaults(unsharp=bool(sam_defaults["preprocess"]["unsharp"]["enable"]))
    sam.add_argument("--unsharp_amount", type=float, default=sam_defaults["preprocess"]["unsharp"]["amount"])
    sam.add_argument("--unsharp_radius", type=float, default=sam_defaults["preprocess"]["unsharp"]["radius"])

    # -------------------------------------------------
    # sam-batch
    # -------------------------------------------------
    sb = sub.add_parser("sam-batch", help="Run SAM on one image or a folder of GeoTIFFs")
    sb.add_argument("--in_tif", default=None)
    sb.add_argument("--in_dir", default=None)
    sb.add_argument("--recursive", action="store_true")
    sb.add_argument("--out_dir", default=None)
    sb.add_argument("--overwrite", action="store_true")
    sb.add_argument("--confirm", action="store_true")
    sb.add_argument("--yes", action="store_true")
    sb.add_argument("--config", default=None)
    sb.add_argument("--device", default=None)

    # -------------------------------------------------
    # post
    # -------------------------------------------------
    post = sub.add_parser("post", help="Refine candidate polygons into final log products")
    post.add_argument("--in", dest="inp", required=True, help="Input .gpkg or .shp")
    post.add_argument("--out_dir", required=True, help="Output directory")

    post.add_argument("--rect_fill_min", type=float, default=post_defaults["rect_fill_min"])
    post.add_argument("--box_max_elong", type=float, default=post_defaults["box_max_elong"])
    post.add_argument("--box_min_area", type=float, default=post_defaults["box_min_area"])
    post.add_argument("--max_area", type=float, default=post_defaults["max_area"])
    post.add_argument("--max_wid", type=float, default=post_defaults["max_wid"])
    post.add_argument("--max_len", type=float, default=post_defaults["max_len"])

    post.add_argument("--min_area", type=float, default=post_defaults["min_area"])
    post.add_argument("--min_len", type=float, default=post_defaults["min_len"])
    post.add_argument("--log_max_wid", type=float, default=post_defaults["log_max_wid"])
    post.add_argument("--min_lw", type=float, default=post_defaults["min_lw"])
    post.add_argument("--min_elong", type=float, default=post_defaults["min_elong"])
    post.add_argument("--max_compact", type=float, default=post_defaults["max_compact"])

    post.add_argument("--overlap_ratio", type=float, default=post_defaults["overlap_ratio"])
    post.add_argument("--straighten", action="store_true")
    post.add_argument("--no_progress", action="store_true")
    post.add_argument("--split-junctions", action="store_true", help="Split medial junctions and sharp bends before shape filtering")
    post.add_argument("--reference-raster", type=Path, help="Native raster grid for junction splitting")
    post.add_argument("--continuation-angle", type=float, default=25.)
    post.add_argument("--bend-angle", type=float, default=35.)
    post.add_argument("--min-arm-widths", type=float, default=1.5,
                      help="Minimum departing-arm length in local widths; suppresses frayed-edge splits")
    post.add_argument("--junction-lookahead-m", type=float, default=.5)
    post.add_argument("--min-spur-m", type=float, default=.2)

    # -------------------------------------------------
    # workflow
    # -------------------------------------------------
    wf = sub.add_parser("workflow", help="Run acquire -> sam -> post in one command")
    wf.add_argument("--aoi_path", required=True, help="AOI path (.kml/.kmz/.shp/.gpkg/.csv)")
    wf.add_argument("--acquire_root", required=True, help="Root folder for NAIP download")
    wf.add_argument("--aoi_name", default=None)
    wf.add_argument("--filename", default="naip_clip.tif")

    wf.add_argument("--year_min", type=int, default=2018)
    wf.add_argument("--year_max", type=int, default=2025)
    wf.add_argument("--prefer", choices=["best", "all", "gsd"], default="best")
    wf.add_argument("--target_gsd", type=float, default=None)
    wf.add_argument("--target_year", type=int, default=None)
    wf.add_argument("--max_items", type=int, default=500)
    wf.add_argument("--compress", default="deflate")
    wf.add_argument("--enhance", action="store_true")
    wf.add_argument("--enhance_method", default="percentile", choices=["percentile"])
    wf.add_argument("--p_low", type=float, default=2.0)
    wf.add_argument("--p_high", type=float, default=98.0)
    wf.add_argument("--gamma", type=float, default=1.0)
    wf.add_argument("--clahe", action="store_true")

    wf.add_argument("--sam_checkpoint", default="AUTO", help="SAM checkpoint path, or AUTO to use the managed pretrained model")
    wf.add_argument("--model_type", default=sam_defaults["model_type"], choices=["vit_h", "vit_l", "vit_b"])
    wf.add_argument("--device", default=sam_defaults["device"])
    wf.add_argument("--tile_size", type=int, default=sam_defaults["tile_size"])
    wf.add_argument("--overlap", type=int, default=sam_defaults["overlap"])
    wf.add_argument("--points_per_side", type=int, default=sam_defaults["points_per_side"])
    wf.add_argument("--pred_iou_thresh", type=float, default=sam_defaults["pred_iou_thresh"])
    wf.add_argument("--stability_score_thresh", type=float, default=sam_defaults["stability_score_thresh"])
    wf.add_argument("--box_nms_thresh", type=float, default=sam_defaults["box_nms_thresh"])
    wf.add_argument("--min_mask_region_area", type=int, default=sam_defaults["min_mask_region_area"])

    wf.add_argument("--min_poly_area_map", type=float, default=sam_defaults["min_poly_area_map"])
    wf.add_argument("--max_poly_area_map", type=float, default=sam_defaults["max_poly_area_map"])
    wf.add_argument("--simplify_tolerance", type=float, default=sam_defaults["simplify_tolerance"])

    wf.add_argument("--sam_preprocess", dest="sam_preprocess", action="store_true")
    wf.add_argument("--no_sam_preprocess", dest="sam_preprocess", action="store_false")
    wf.set_defaults(sam_preprocess=bool(sam_defaults["preprocess"]["enable"]))
    wf.add_argument("--clip_percentiles", default=",".join(str(x) for x in sam_defaults["preprocess"]["clip_percentiles"]))
    wf.add_argument("--gamma_pre", type=float, default=sam_defaults["preprocess"]["gamma"])
    wf.add_argument("--clahe_pre", dest="clahe_pre", action="store_true")
    wf.add_argument("--no_clahe_pre", dest="clahe_pre", action="store_false")
    wf.set_defaults(clahe_pre=bool(sam_defaults["preprocess"]["clahe"]["enable"]))
    wf.add_argument("--clahe_clip_limit", type=float, default=sam_defaults["preprocess"]["clahe"]["clip_limit"])
    wf.add_argument("--clahe_tile_grid_size", type=int, default=sam_defaults["preprocess"]["clahe"]["tile_grid_size"])

    wf.add_argument("--post_out_dir", required=True)
    wf.add_argument("--rect_fill_min", type=float, default=0.92)
    wf.add_argument("--box_max_elong", type=float, default=1.6)
    wf.add_argument("--box_min_area", type=float, default=10.0)
    wf.add_argument("--max_area", type=float, default=500.0)
    wf.add_argument("--max_wid", type=float, default=8.0)
    wf.add_argument("--max_len", type=float, default=50.0)
    wf.add_argument("--min_area", type=float, default=0.5)
    wf.add_argument("--min_len", type=float, default=1.0)
    wf.add_argument("--log_max_wid", type=float, default=2.5)
    wf.add_argument("--min_lw", type=float, default=6.0)
    wf.add_argument("--min_elong", type=float, default=6.0)
    wf.add_argument("--max_compact", type=float, default=0.30)
    wf.add_argument("--overlap_ratio", type=float, default=0.70)
    wf.add_argument("--straighten", action="store_true")
    wf.add_argument("--no_progress", action="store_true")

    return p


def _parse_percentiles(text: str) -> tuple[float, float]:
    parts = [x.strip() for x in str(text).split(",")]
    if len(parts) != 2:
        raise ValueError(f"Expected two comma-separated percentiles, got: {text}")
    return float(parts[0]), float(parts[1])


def _resolve_tif_or_state(in_tif: Optional[str]) -> Path:
    if in_tif:
        p = Path(in_tif).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Input GeoTIFF not found: {p}")
        return p

    from deadwoodai.utils.state import get_last_imagery_path

    last = get_last_imagery_path()
    if not last:
        raise FileNotFoundError(
            "No --in_tif provided and no remembered last_imagery_path found. "
            "Run acquire-naip first or pass --in_tif explicitly."
        )

    p = Path(last).expanduser().resolve()
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Remembered last_imagery_path is not a valid file: {p}")
    return p


def _build_sam_cfg_dict(args, input_tif: Path) -> dict:
    p_low, p_high = _parse_percentiles(args.clip_percentiles)

    return {
        "input_tif": str(input_tif),
        "sam_checkpoint": str(args.sam_checkpoint),
        "model_type": str(args.model_type),
        "device": str(args.device),
        "out_gpkg": str(args.out_gpkg),
        "out_layer": str(args.out_layer),
        "use_tiles": bool(args.use_tiles),
        "tile_size": int(args.tile_size),
        "overlap": int(args.overlap),
        "points_per_side": int(args.points_per_side),
        "pred_iou_thresh": float(args.pred_iou_thresh),
        "stability_score_thresh": float(args.stability_score_thresh),
        "box_nms_thresh": float(args.box_nms_thresh),
        "min_mask_region_area": int(args.min_mask_region_area),
        "min_poly_area_map": float(args.min_poly_area_map),
        "max_poly_area_map": float(args.max_poly_area_map),
        "simplify_tolerance": float(args.simplify_tolerance),
        "preprocess": {
            "enable": bool(args.preprocess),
            "clip_percentiles": [float(p_low), float(p_high)],
            "gamma": float(args.gamma_pre),
            "per_channel": bool(args.per_channel),
            "clahe": {
                "enable": bool(args.clahe_pre),
                "clip_limit": float(args.clahe_clip_limit),
                "tile_grid_size": int(args.clahe_tile_grid_size),
            },
            "unsharp": {
                "enable": bool(args.unsharp),
                "amount": float(args.unsharp_amount),
                "radius": float(args.unsharp_radius),
            },
        },
    }


def _run_sam_from_args(args) -> str:
    from deadwoodai.sam.run_amg_geotiff import run_from_config, run_from_config_path

    if args.config:
        cfg_path = Path(args.config).expanduser().resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"SAM config not found: {cfg_path}")
        return run_from_config_path(str(cfg_path))

    input_tif = _resolve_tif_or_state(args.in_tif)
    cfg = _build_sam_cfg_dict(args, input_tif)

    if args.points_per_batch is not None:
        cfg["points_per_batch"] = int(args.points_per_batch)

    return run_from_config(cfg)


def main() -> int:
    p = build_parser()
    args = p.parse_args()
    if args.cmd == "assess":
        from deadwoodai.assessment.cli import run as run_assessment
        return run_assessment(args)

    if args.cmd == "cnn":
        if args.cnn_cmd == "prepare":
            from deadwoodai.learning.labels import prepare_labels

            print(prepare_labels(args.manifest, args.output, inset_m=args.inset_m,
                                 boundary_ring_m=args.boundary_ring_m,
                                 boundary_guard_m=args.boundary_guard_m))
        elif args.cnn_cmd == "train":
            from deadwoodai.learning.run import train

            print(train(args.dataset, args.output, epochs=args.epochs, tile_size=args.tile_size,
                        batch_size=args.batch_size, base_channels=args.base_channels,
                        learning_rate=args.learning_rate, q=args.loss_q,
                        pseudo_weight=args.pseudo_weight, device=args.device,
                        seed=args.seed, resume=args.resume))
        elif args.cnn_cmd == "predict":
            from deadwoodai.learning.run import predict as cnn_predict

            print(cnn_predict(args.input, args.checkpoint, args.output, device=args.device,
                              tile_size=args.tile_size, halo=args.halo))
        elif args.cnn_cmd == "vectorize":
            from deadwoodai.learning.vectorize import vectorize_probability

            print(vectorize_probability(
                args.probability, args.output, threshold=args.threshold,
                min_area_m2=args.min_area_m2, mask_path=args.mask_output,
                overwrite=args.overwrite,
            ))
        elif args.cnn_cmd == "quantify":
            from deadwoodai.post.stem_volume import quantify

            print(quantify(args.polygons,args.reference_raster,args.output,axes_path=args.stem_axes,
                coverage_reference=args.coverage_reference,grid_reference=args.grid_reference,
                spacing_m=args.profile_spacing_m,min_length_m=args.min_length_m,
                diameter_scale=args.diameter_scale,split_junctions=args.split_junctions))
        elif args.cnn_cmd == "refine-sam":
            from deadwoodai.learning.prompt_sam import prompt_sam

            print(prompt_sam(args.input, args.probability, args.sam_checkpoint, args.output,
                  device=args.device, model_type=args.model_type, threshold=args.threshold,
                  min_area_m2=args.min_area_m2, min_length_m=args.min_length_m,
                  tile_size=args.tile_size, overlap=args.overlap, box_margin=args.box_margin,
                  batch_size=args.batch_size, resume=args.resume))
        return 0

    if args.cmd == "info":
        from deadwoodai import __version__
        if args.version:
            print(__version__)
            return 0
        print("DeadwoodAI installed OK")
        return 0

    if args.cmd == "doctor":
        import importlib
        import platform
        from deadwoodai import __version__
        print(f"DeadwoodAI : {__version__}")
        print(f"Python     : {platform.python_version()}")
        for mod in ("numpy", "cv2", "rasterio", "geopandas", "shapely"):
            try:
                m = importlib.import_module(mod)
                print(f"{mod:<11}: {getattr(m, '__version__', 'OK')}")
            except Exception as exc:
                print(f"{mod:<11}: FAIL ({exc})")
        try:
            import torch
            print(f"torch      : {torch.__version__}")
            print(f"CUDA       : {torch.cuda.is_available()}")
            print(f"GPU        : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
        except Exception as exc:
            print(f"torch      : FAIL ({exc})")
        try:
            import segment_anything  # noqa: F401
            print("SAM import : PASS")
        except Exception as exc:
            print(f"SAM import : FAIL ({exc})")
        try:
            from deadwoodai.models import verify_model
            m = verify_model("vit_h")
            print(f"SAM model  : {'VERIFIED' if m['verified'] else 'NOT VERIFIED'}")
            print(f"Model path : {m['path']}")
        except Exception as exc:
            print(f"SAM model  : FAIL ({exc})")
        return 0

    if args.cmd == "sam-model":
        from deadwoodai.models import (
            download_model,
            get_model_path,
            model_status,
            verify_model,
            export_model,
            import_model,
        )

        if args.model_cmd == "download":
            path = download_model(
                model=args.model,
                force=bool(args.force),
            )
            print(path)
            return 0

        if args.model_cmd == "status":
            s = model_status(args.model)
            print(f"Backend       : {s['backend']}")
            print(f"Model         : {s['display_name']}")
            print(f"Installed     : {'yes' if s['installed'] else 'no'}")
            print(f"Default       : {'yes' if s['validated_default'] else 'no'}")
            print(f"Size bytes    : {s['size_bytes']}")
            print(f"Location      : {s['path']}")
            return 0

        if args.model_cmd == "verify":
            s = verify_model(args.model)
            print(f"Model         : {s['display_name']}")
            print(f"Installed     : {'yes' if s['installed'] else 'no'}")
            print(f"Verified      : {'yes' if s['verified'] else 'no'}")
            print(f"Location      : {s['path']}")
            print(f"SHA256        : {s['sha256'] or 'N/A'}")
            print(f"Reason        : {s['reason']}")
            return 0 if s["verified"] else 2

        if args.model_cmd == "path":
            print(get_model_path(args.model))
            return 0

        if args.model_cmd == "export":
            print(export_model(args.destination, args.model))
            return 0

        if args.model_cmd == "import":
            path = import_model(args.source, args.model)
            print(path)
            return 0

        p.error("Unknown sam-model command")
        return 2

    if args.cmd == "predict":
        from deadwoodai.pipeline import predict
        if (args.swinir_weights is None) != (args.swinir_architecture is None):
            p.error("--swinir-weights and --swinir-architecture must be supplied together")
        result = predict(Path(args.input), Path(args.output), device=args.device, points_per_batch=args.points_per_batch, run_analysis=not args.no_analysis,
                         preprocess_mode=args.preprocess_mode,
                         **({"swinir_weights": args.swinir_weights, "swinir_architecture": args.swinir_architecture}
                            if args.swinir_weights is not None else {}))
        print("\n[OK] DeadwoodAI complete workflow finished")
        print(f"  Output: {Path(args.output).expanduser().resolve()}")
        print(f"  SAM profile : {result['sam_profile']}")
        print(f"  Post profile: {result['post_profile']}")
        return 0

    if args.cmd == "timeseries":
        from deadwoodai.timeseries import (
            discover_naip_manifest,
            print_temporal_catalog,
            run_timeseries,
            save_manifest,
        )

        output = Path(args.output).expanduser().resolve()
        output.mkdir(parents=True, exist_ok=True)

        if args.source == "naip":
            if not args.aoi_path:
                p.error("timeseries --source naip requires --aoi-path")

            if args.year_min is None or args.year_max is None:
                p.error(
                    "timeseries --source naip requires "
                    "--year-min and --year-max"
                )

            result = discover_naip_manifest(
                aoi_path=Path(args.aoi_path),
                year_min=int(args.year_min),
                year_max=int(args.year_max),
                max_items=int(args.max_items),
            )

            manifest_path = output / "timeseries_manifest.json"
            save_manifest(result, manifest_path)

            print_temporal_catalog(result)

            print()
            print(f"Manifest: {manifest_path}")
            print(
                f"Acquisitions discovered: "
                f"{len(result.get('acquisitions', []))}"
            )

            if args.list_only:
                return 0

            print()
            print(
                "[INFO] Starting NAIP temporal processing. "
                "Each acquisition will be downloaded and processed "
                "independently."
            )

            result = run_timeseries(
                output=output,
                manifest_path=manifest_path,
                device=args.device,
                points_per_batch=args.points_per_batch,
                resume=not args.no_resume,
                run_analysis=not args.no_analysis,
            )

            print()
            print("[OK] DeadwoodAI NAIP temporal workflow complete")
            print(f"  Output       : {output}")
            print(
                f"  Acquisitions : "
                f"{result.get('n_completed', 0)}"
            )
            return 0

        result = run_timeseries(
            output=output,
            input_folder=(
                Path(args.input_folder)
                if args.input_folder
                else None
            ),
            manifest_path=(
                Path(args.manifest)
                if args.manifest
                else None
            ),
            device=args.device,
            points_per_batch=args.points_per_batch,
            resume=not args.no_resume,
            run_analysis=not args.no_analysis,
        )

        print()
        print("[OK] DeadwoodAI temporal workflow complete")
        print(f"  Output       : {output}")
        print(f"  Acquisitions : {result.get('n_completed', 0)}")
        return 0

    if args.cmd == "acquire-naip":
        from deadwoodai.acquire.naip_download import (
            configure_warnings,
            read_aoi_any,
            list_naip_availability,
            download_naip_to_acquire,
        )

        quiet = not args.no_quiet_warnings
        configure_warnings(quiet=quiet)

        aoi_gs = read_aoi_any(
            aoi_path=args.aoi_path,
            bbox=args.bbox,
            lon_col=args.lon_col,
            lat_col=args.lat_col,
            x_col=args.x_col,
            y_col=args.y_col,
            csv_crs=args.csv_crs,
            csv_mode=args.csv_mode,
        )

        if args.list_only:
            counts = list_naip_availability(aoi_gs, args.year_min, args.year_max, max_items=args.max_items)
            if not counts:
                print("No NAIP items found.")
                return 0
            print("Availability (year, gsd_m) -> count")
            for (y, gsd), c in sorted(counts.items(), key=lambda kv: (kv[0][0] or 0, kv[0][1] or 999.0)):
                print(f"  ({y}, {gsd}) -> {c}")
            return 0

        out = download_naip_to_acquire(
            aoi_path=args.aoi_path,
            bbox=args.bbox,
            year_min=args.year_min,
            year_max=args.year_max,
            prefer=args.prefer,
            target_gsd=args.target_gsd,
            target_year=args.target_year,
            max_items=args.max_items,
            all_touched=args.all_touched,
            compress=args.compress,
            acquire_root=args.acquire_root,
            aoi_name=args.aoi_name,
            filename=args.filename,
            lon_col=args.lon_col,
            lat_col=args.lat_col,
            x_col=args.x_col,
            y_col=args.y_col,
            csv_crs=args.csv_crs,
            csv_mode=args.csv_mode,
            quiet_warnings=quiet,
            enhance=args.enhance,
            enhance_method=args.enhance_method,
            p_low=args.p_low,
            p_high=args.p_high,
            gamma=args.gamma,
            clahe=args.clahe,
        )
        print(f"\n[OK] NAIP output: {out}")
        return 0

    if args.cmd == "sam":
        out = _run_sam_from_args(args)
        print(f"\n[OK] SAM output: {out}")
        return 0

    if args.cmd == "sam-batch":
        from deadwoodai.sam.run_sam_folder import main as sam_batch_main

        argv = []
        if args.in_tif:
            argv += ["--in_tif", str(args.in_tif)]
        if args.in_dir:
            argv += ["--in_dir", str(args.in_dir)]
        if args.recursive:
            argv += ["--recursive"]
        if args.out_dir:
            argv += ["--out_dir", str(args.out_dir)]
        if args.overwrite:
            argv += ["--overwrite"]
        if args.confirm:
            argv += ["--confirm"]
        if args.yes:
            argv += ["--yes"]
        if args.config:
            argv += ["--config", str(args.config)]
        if args.device:
            argv += ["--device", str(args.device)]

        return int(sam_batch_main(argv))

    if args.cmd == "post":
        from deadwoodai.post.postprocess_pipeline import run_pipeline

        if args.split_junctions and args.reference_raster is None:
            raise ValueError("--split-junctions requires --reference-raster")

        run_pipeline(
            in_path=Path(args.inp),
            out_dir=Path(args.out_dir),
            rect_fill_min=float(args.rect_fill_min),
            box_max_elong=float(args.box_max_elong),
            box_min_area=float(args.box_min_area),
            max_area=float(args.max_area),
            max_wid=float(args.max_wid),
            max_len=float(args.max_len),
            min_area=float(args.min_area),
            min_len=float(args.min_len),
            log_max_wid=float(args.log_max_wid),
            min_lw=float(args.min_lw),
            min_elong=float(args.min_elong),
            max_compact=float(args.max_compact),
            overlap_ratio=float(args.overlap_ratio),
            do_straighten=bool(args.straighten),
            show_progress=(not args.no_progress),
            junction_split=({"raster": args.reference_raster,
                             "continuation_angle": args.continuation_angle,
                             "bend_angle": args.bend_angle,
                             "min_arm_widths": args.min_arm_widths,
                             "lookahead_m": args.junction_lookahead_m,
                             "min_spur_m": args.min_spur_m} if args.split_junctions else None),
        )
        return 0

    if args.cmd == "workflow":
        from deadwoodai.acquire.naip_download import download_naip_to_acquire
        from deadwoodai.sam.run_amg_geotiff import run_from_config
        from deadwoodai.post.postprocess_pipeline import run_pipeline

        naip_out = download_naip_to_acquire(
            aoi_path=args.aoi_path,
            bbox=None,
            year_min=args.year_min,
            year_max=args.year_max,
            prefer=args.prefer,
            target_gsd=args.target_gsd,
            target_year=args.target_year,
            max_items=args.max_items,
            all_touched=True,
            compress=args.compress,
            acquire_root=args.acquire_root,
            aoi_name=args.aoi_name,
            filename=args.filename,
            lon_col=None,
            lat_col=None,
            x_col=None,
            y_col=None,
            csv_crs="EPSG:4326",
            csv_mode="points_bbox",
            quiet_warnings=True,
            enhance=args.enhance,
            enhance_method=args.enhance_method,
            p_low=args.p_low,
            p_high=args.p_high,
            gamma=args.gamma,
            clahe=args.clahe,
        )

        p_low, p_high = _parse_percentiles(args.clip_percentiles)
        sam_cfg = {
            "input_tif": str(naip_out),
            "sam_checkpoint": str(args.sam_checkpoint),
            "model_type": str(args.model_type),
            "device": str(args.device),
            "out_gpkg": "AUTO",
            "out_layer": "sam_segments",
            "use_tiles": True,
            "tile_size": int(args.tile_size),
            "overlap": int(args.overlap),
            "points_per_side": int(args.points_per_side),
            "pred_iou_thresh": float(args.pred_iou_thresh),
            "stability_score_thresh": float(args.stability_score_thresh),
            "box_nms_thresh": float(args.box_nms_thresh),
            "min_mask_region_area": int(args.min_mask_region_area),
            "min_poly_area_map": float(args.min_poly_area_map),
            "max_poly_area_map": float(args.max_poly_area_map),
            "simplify_tolerance": float(args.simplify_tolerance),
            "preprocess": {
                "enable": bool(args.sam_preprocess),
                "clip_percentiles": [float(p_low), float(p_high)],
                "gamma": float(args.gamma_pre),
                "per_channel": True,
                "clahe": {
                    "enable": bool(args.clahe_pre),
                    "clip_limit": float(args.clahe_clip_limit),
                    "tile_grid_size": int(args.clahe_tile_grid_size),
                },
                "unsharp": {
                    "enable": False,
                    "amount": 0.5,
                    "radius": 1.5,
                },
            },
        }

        sam_out = run_from_config(sam_cfg)

        run_pipeline(
            in_path=Path(sam_out),
            out_dir=Path(args.post_out_dir),
            rect_fill_min=float(args.rect_fill_min),
            box_max_elong=float(args.box_max_elong),
            box_min_area=float(args.box_min_area),
            max_area=float(args.max_area),
            max_wid=float(args.max_wid),
            max_len=float(args.max_len),
            min_area=float(args.min_area),
            min_len=float(args.min_len),
            log_max_wid=float(args.log_max_wid),
            min_lw=float(args.min_lw),
            min_elong=float(args.min_elong),
            max_compact=float(args.max_compact),
            overlap_ratio=float(args.overlap_ratio),
            do_straighten=bool(args.straighten),
            show_progress=(not args.no_progress),
        )

        print("\n[OK] Workflow complete")
        print(f"  NAIP : {naip_out}")
        print(f"  SAM  : {sam_out}")
        print(f"  POST : {Path(args.post_out_dir).resolve()}")
        return 0

    p.error("Unknown command")
    return 2

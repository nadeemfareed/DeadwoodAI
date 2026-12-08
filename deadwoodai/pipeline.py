"""High-level reproducible DeadwoodAI workflows."""
from __future__ import annotations
from pathlib import Path
import json
from datetime import datetime, timezone

from deadwoodai import __version__
from deadwoodai.sam.profiles import DEFAULT_SAM_PROFILE, get_sam_profile
from deadwoodai.post.profiles import DEFAULT_POST_PROFILE, get_post_profile


def _sam_feature_count(path: Path) -> int:
    path = Path(path)
    if not path.exists():
        return 0
    import geopandas as gpd
    try:
        return int(len(gpd.read_file(path)))
    except Exception as exc:
        raise RuntimeError(f"Could not read SAM output: {path}") from exc


def _write_zero_analysis(out_dir: Path) -> None:
    import pandas as pd
    out_dir = Path(out_dir)
    distributions = out_dir / "distributions"
    cwd_dir = out_dir / "cwd_indicators"
    distributions.mkdir(parents=True, exist_ok=True)
    cwd_dir.mkdir(parents=True, exist_ok=True)

    common = {
        "n_features": 0, "length_m_sum": 0.0, "length_m_median": 0.0,
        "length_m_p90": 0.0, "orient_mean_deg_0_180": float("nan"),
        "orient_circ_var": float("nan"), "orient_R": float("nan"),
        "orient_rayleigh_p": float("nan"), "area_hull_m2": 0.0,
        "nni": float("nan"), "nn_mean_m": float("nan"), "grid_cell_m": 10.0,
        "grid_occupied_fraction": 0.0, "grid_length_density_cv": 0.0,
        "grid_length_density_gini": 0.0, "grid_length_density_shannon": 0.0,
        "largest_patch_area_m2": 0.0,
    }
    poly = {
        "width_m_median": 0.0, "aspect_median": 0.0,
        "volume_proxy_m3_sum": 0.0, "length_shannon_diversity": 0.0,
        "volume_gini_inequality": 0.0,
    }
    rows=[]
    for layer in ("logs_merged", "logs_merged_straightened"):
        rows.append({"layer": layer, **common, **poly})
    rows.append({"layer": "logs_centerlines", **common})
    pd.DataFrame(rows).to_csv(cwd_dir / "cwd_summary.csv", index=False)
    pd.DataFrame([
        {"layer":"logs_merged","n_features":0},
        {"layer":"logs_merged_straightened","n_features":0},
        {"layer":"logs_centerlines","n_features":0},
    ]).to_csv(distributions / "summary_stats.csv", index=False)
    (cwd_dir / "cwd_outputs_readme.txt").write_text(
        "DeadwoodAI CWD Indicators outputs\n"
        "This acquisition completed successfully with zero detected deadwood features.\n",
        encoding="utf-8",
    )


def predict(input_tif: Path, out_dir: Path, device: str = "auto", points_per_batch: int | None = None, run_analysis: bool = True, preprocess_mode: str = "baseline", *, swinir_weights: Path | None = None, swinir_architecture: Path | None = None) -> dict:
    """Run local imagery through SAM, log extraction, and publication analysis."""
    from deadwoodai.sam.run_amg_geotiff import run_from_config
    from deadwoodai.post.postprocess_pipeline import run_pipeline

    input_tif = Path(input_tif).expanduser().resolve()
    if not input_tif.exists():
        raise FileNotFoundError(f"Input GeoTIFF not found: {input_tif}")
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sam_dir = out_dir / "segmentation"
    post_dir = out_dir / "deadwood"
    sam_dir.mkdir(exist_ok=True)
    post_dir.mkdir(exist_ok=True)

    if preprocess_mode not in ("baseline", "illumination-clahe", "linear-contrast"):
        raise ValueError("Unknown preprocessing mode")
    if (swinir_weights is None) != (swinir_architecture is None):
        raise ValueError("SwinIR requires both weights and architecture")
    sam_input = input_tif
    restoration = None
    if swinir_weights is not None:
        from deadwoodai.pre.super_resolution import restore_rgb
        sam_input = out_dir / "preprocessing" / "swinir_x2.tif"
        if sam_input.resolve() == input_tif:
            raise ValueError("Use a different output folder for super-resolution")
        sam_input.parent.mkdir(exist_ok=True)
        restoration = restore_rgb(input_tif, sam_input, swinir_weights, swinir_architecture, device)
    sam_cfg = get_sam_profile()
    if preprocess_mode == "linear-contrast":
        sam_cfg["preprocess"] = {"enable": True, "mode": "linear-contrast", "strength": 0.75}
    if preprocess_mode == "illumination-clahe":
        sam_cfg["preprocess"] = {"enable": True, "mode": "illumination-clahe",
                                  "illumination_sigma": 75.0, "illumination_amount": 0.50,
                                  "strength": 0.35, "clahe_clip": 1.5, "clahe_grid": 8}

    # points_per_batch in the versioned SAM profile is the reference/
    # benchmark value, not an instruction to bypass runtime hardware policy.
    # Remove it unless the caller explicitly supplies an override.
    sam_cfg.pop("points_per_batch", None)

    sam_cfg.update({
        "input_tif": str(sam_input),
        "sam_checkpoint": "AUTO",
        "device": device,
        "out_gpkg": str(sam_dir / "sam_candidates.gpkg"),
        "out_layer": "sam_segments",
    })
    if points_per_batch is not None:
        sam_cfg["points_per_batch"] = int(points_per_batch)

    sam_out = Path(run_from_config(sam_cfg))
    sam_candidates = _sam_feature_count(sam_out)

    post = get_post_profile()
    analysis_dir = out_dir / "analysis"
    status = "complete"

    if sam_candidates == 0:
        status = "complete_zero_detections"
        print("[OK] SAM completed with zero candidate polygons.")
        print("     Post-processing skipped; writing explicit zero-result summaries.")
        if run_analysis:
            _write_zero_analysis(analysis_dir)
    else:
        run_pipeline(
            in_path=sam_out, out_dir=post_dir,
            rect_fill_min=post["rect_fill_min"], box_max_elong=post["box_max_elong"],
            box_min_area=post["box_min_area"], max_area=post["max_area"],
            max_wid=post["max_wid"], max_len=post["max_len"], min_area=post["min_area"],
            min_len=post["min_len"], log_max_wid=post["log_max_wid"], min_lw=post["min_lw"],
            min_elong=post["min_elong"], max_compact=post["max_compact"],
            overlap_ratio=post["overlap_ratio"], do_straighten=True, show_progress=True,
        )

        if run_analysis:
            from deadwoodai.post.stats_and_viz import run_stats
            from deadwoodai.post.cwd_indicators import run as run_cwd
            run_stats(post_dir, report_dir=analysis_dir / "distributions", bins=40, compare=True)
            run_cwd(
                post_dir / "logs_merged.shp",
                post_dir / "logs_merged_straightened.shp",
                post_dir / "logs_centerlines.shp",
                analysis_dir / "cwd_indicators",
            )

    manifest = {
        "deadwoodai_version": __version__,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_tif": str(input_tif),
        "sam_profile": DEFAULT_SAM_PROFILE,
        "post_profile": DEFAULT_POST_PROFILE,
        "sam_config": sam_cfg,
        "post_config": post,
        "sam_output": str(sam_out),
        "post_output_dir": str(post_dir),
        "analysis_enabled": bool(run_analysis),
        "preprocessing_mode": preprocess_mode,
        "status": status,
        "sam_candidates": int(sam_candidates),
        "zero_detections": bool(sam_candidates == 0),
    }
    if restoration is not None:
        manifest["super_resolution"] = restoration
    manifest_path = out_dir / "processing_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest

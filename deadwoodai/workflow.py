"""Single-command local-image workflow from SAM pseudo-labels to CWD products."""
from __future__ import annotations

import json
import math
import re
import shutil
import warnings
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from deadwoodai import __version__


@contextmanager
def _timed_stage(state: dict, name: str):
    """Record wall-clock stage duration, including failed stages."""
    started = datetime.now(timezone.utc).isoformat()
    tick = perf_counter()
    status = "complete"
    try:
        yield
    except BaseException:
        status = "failed"
        raise
    finally:
        state["timing"]["stages"][name] = {
            "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": perf_counter() - tick,
            "status": status,
        }


def _write_manifest(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def _feature_count(path: Path) -> int:
    import geopandas as gpd

    if not path.is_file():
        return 0
    frame = gpd.read_file(path)
    return int((frame.geometry.notna() & ~frame.geometry.is_empty).sum())


def _candidate_shapefile(path: Path, count: int) -> Path | None:
    if not count:
        return None
    import geopandas as gpd

    target = path.with_suffix(".shp")
    gpd.read_file(path).rename(columns={"candidate_id": "cand_id"}).to_file(
        target, driver="ESRI Shapefile", index=False
    )
    return target


def _validated_image(path: Path) -> tuple[list[int], float]:
    import rasterio
    from pyproj import CRS

    from deadwoodai.learning.labels import rgb_bands

    with rasterio.open(path) as image:
        if image.crs is None:
            raise ValueError("Input GeoTIFF must have a georeferenced projected CRS in metres")
        crs = CRS.from_user_input(image.crs)
        if not crs.is_projected or not crs.axis_info:
            raise ValueError("Input GeoTIFF CRS must be projected with metre units")
        if any(abs(float(axis.unit_conversion_factor or 0) - 1.0) > 1e-9
               for axis in crs.axis_info[:2]):
            raise ValueError("Input GeoTIFF horizontal CRS units must be metres")
        bands = rgb_bands(image)
        determinant = abs(
            float(image.transform.a) * float(image.transform.e)
            - float(image.transform.b) * float(image.transform.d)
        )
        if not math.isfinite(determinant) or determinant <= 0:
            raise ValueError("Input GeoTIFF has an invalid pixel transform")
        tr = image.transform
        if tr.b or tr.d or tr.a <= 0 or tr.e >= 0 or abs(tr.a+tr.e)/tr.a > 1e-3:
            raise ValueError("Workflow requires a north-up square-pixel GeoTIFF")
        return bands, math.sqrt(determinant)


def _export_rgb_extent(source_path: Path, output_path: Path, bands: list[int]) -> None:
    """Save the exact RGB pixels and validity mask used by the workflow."""
    import numpy as np
    import rasterio
    from rasterio.enums import ColorInterp

    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(source_path) as src:
        profile = dict(driver="GTiff", width=src.width, height=src.height, count=3,
                       dtype="uint8", crs=src.crs, transform=src.transform, tiled=True,
                       blockxsize=256, blockysize=256, compress="deflate", BIGTIFF="IF_SAFER")
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue)
            for _, window in dst.block_windows(1):
                dst.write(src.read(bands, window=window), window=window)
                valid = np.all(src.read_masks(bands, window=window) > 0, axis=0)
                dst.write_mask(valid.astype("uint8") * 255, window=window)


def _cnn_device(requested: str, torch) -> str:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu, or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch installation cannot access CUDA")
    return "cuda" if requested == "cuda" or (
        requested == "auto" and torch.cuda.is_available()
    ) else "cpu"


def _candidate_frame(paths: list[tuple[Path, str]], target_crs):
    import geopandas as gpd

    records = []
    for vector_path, source_name in paths:
        if not vector_path.is_file():
            continue
        frame = gpd.read_file(vector_path)
        if frame.empty:
            continue
        if frame.crs is None:
            raise ValueError(f"Candidate polygons have no CRS: {vector_path}")
        frame = frame.to_crs(target_crs)
        for source_id, geometry in enumerate(frame.geometry, start=1):
            if geometry is None or geometry.is_empty:
                continue
            if geometry.geom_type not in {"Polygon", "MultiPolygon"}:
                continue
            records.append({"source": source_name, "source_id": source_id,
                            "geometry": geometry})
    if not records:
        import pandas as pd

        return gpd.GeoDataFrame(
            {"source": pd.Series(dtype="object"),
             "source_id": pd.Series(dtype="int64"),
             "geometry": gpd.GeoSeries([], crs=target_crs)},
            geometry="geometry", crs=target_crs,
        )
    return gpd.GeoDataFrame(records, geometry="geometry", crs=target_crs)


def _write_zero_reports(report_dir: Path) -> None:
    import pandas as pd

    distributions = report_dir / "deadwood"
    cwd = report_dir / "cwd_indicators"
    distributions.mkdir(parents=True, exist_ok=True)
    cwd.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([
        {"layer": name, "n_features": 0}
        for name in ("logs_merged", "logs_merged_straightened", "logs_centerlines")
    ]).to_csv(distributions / "summary_stats.csv", index=False)
    pd.DataFrame([
        {"layer": name, "n_features": 0}
        for name in ("logs_merged", "logs_merged_straightened", "logs_centerlines")
    ]).to_csv(cwd / "cwd_summary.csv", index=False)
    (cwd / "cwd_outputs_readme.txt").write_text(
        "No log polygons passed the configured GIS selection in this run.\n",
        encoding="utf-8",
    )


def _run_geometry_refinement(in_path: Path, out_dir: Path, reference_raster: Path, profile: dict) -> None:
    """Run the versioned GIS selection/refinement profile on one model's polygons."""
    from deadwoodai.post.postprocess_pipeline import run_pipeline

    run_pipeline(
        in_path=in_path, out_dir=out_dir,
        rect_fill_min=profile["rect_fill_min"],
        box_max_elong=profile["box_max_elong"], box_min_area=profile["box_min_area"],
        max_area=profile["max_area"], max_wid=profile["max_wid"],
        max_len=profile["max_len"], min_area=profile["min_area"],
        min_len=profile["min_len"], log_max_wid=profile["log_max_wid"],
        min_lw=profile["min_lw"], min_elong=profile["min_elong"],
        max_compact=profile["max_compact"], overlap_ratio=profile["overlap_ratio"],
        do_straighten=True, show_progress=True,
        junction_split={
            "raster": reference_raster, "continuation_angle": 25.0,
            "bend_angle": 35.0, "min_arm_widths": 1.5,
            "lookahead_m": 0.5, "min_spur_m": 0.2,
        },
    )


def run_workflow(
    input_image,
    output_dir,
    *,
    device="auto",
    epochs=20,
    tile_size=128,
    batch_size=4,
    max_tiles=2000,
    inset_m=None,
    boundary_ring_m=0.4,
    boundary_guard_m=None,
    pseudo_weight=0.5,
    background_weight=1.0,
    threshold=0.35,
    min_area_m2=0.0,
    min_object_probability=None,
    cnn_feature_recipe="rgb",
    refine_outputs=True,
    product_set="all",
    seed=32,
    label_scheme="rgb_distribution_refined",
    compare_label_schemes=False,
    grid_cell_m=10.0,
    ripley=True,
) -> dict:
    """Run SAM, train a same-image U-Net from selected SAM logs, and export CWD.

    SAM-derived labels are pseudo-labels. This workflow deliberately does not
    report validation metrics; independent reviewed labels are required for
    accuracy assessment. CNN probability polygons are always retained before
    GIS refinement. Set ``refine_outputs=False`` to skip downstream selection,
    merging, straightening, and CWD reporting; SAM's log selection still runs
    because its polygons provide the CNN training labels.
    """
    if product_set not in {"all", "sam", "scores", "unet", "combined"}:
        raise ValueError(f"Unknown product set: {product_set}")
    if not refine_outputs and product_set != "all":
        raise ValueError("--skip-refinement is only available with --product-set all")
    if product_set == "sam" and compare_label_schemes:
        raise ValueError("--compare-label-schemes requires a U-Net product set")
    if product_set in {"sam", "scores", "unet"} and min_object_probability is not None:
        raise ValueError("--min-object-probability applies to the all or combined product set")
    input_image = Path(input_image).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not input_image.is_file():
        raise FileNotFoundError(f"Input image not found: {input_image}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    if epochs < 1 or tile_size < 32 or batch_size < 1 or max_tiles < 2:
        raise ValueError("Use epochs >= 1, tile_size >= 32, batch_size >= 1 and max_tiles >= 2")
    from deadwoodai.learning.features import FEATURE_RECIPES
    if product_set != "sam":
        try:
            from deadwoodai.learning.pseudo_labels import LABEL_FILES, SCHEMES, prepare_initial
            from deadwoodai.learning.refinement import refine as refine_labels
        except ImportError as exc:
            raise RuntimeError(
                "The U-Net workflow requires scikit-image. Install with "
                "`python -m pip install -e '.[cnn,refinement]'`."
            ) from exc
        if label_scheme not in SCHEMES:
            raise ValueError(f"Unknown label scheme: {label_scheme}")
    if inset_m is not None:
        warnings.warn("inset_m is unused by the label schemes", DeprecationWarning, stacklevel=2)
    if not 0 < background_weight <= 1 or not 0 < pseudo_weight <= 1:
        raise ValueError("Label weights must be in (0, 1]")
    if cnn_feature_recipe not in FEATURE_RECIPES:
        raise ValueError(f"Unknown CNN feature recipe: {cnn_feature_recipe}")
    if not 0 <= threshold <= 1 or min_area_m2 < 0:
        raise ValueError("threshold must be in [0, 1] and min_area_m2 must be nonnegative")
    if min_object_probability is not None and (
        not math.isfinite(float(min_object_probability))
        or not 0 <= float(min_object_probability) <= 1
    ):
        raise ValueError("min_object_probability must be between 0 and 1")
    if not math.isfinite(grid_cell_m) or grid_cell_m <= 0:
        raise ValueError("grid_cell_m must be positive and finite")

    output_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    total_tick = perf_counter()
    manifest_path = output_dir / "workflow_manifest.json"
    state = {
        "deadwoodai_version": __version__, "created_utc": started,
        "input_image": str(input_image), "output_dir": str(output_dir),
        "product_set": product_set,
        "status": "running", "stage": "preflight",
        "timing": {"stages": {}},
    }
    _write_manifest(manifest_path, state)

    try:
        import rasterio

        source_image = input_image
        source_rgb_indexes, ground_sample_distance_m = _validated_image(source_image)
        if device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                "The automated workflow requires PyTorch. Install the CPU or CUDA build "
                "recommended in the README, then run `python -m pip install -e '.[cnn]'`."
            ) from exc
        cnn_device = _cnn_device(device, torch)
        guard_m = .03 if boundary_guard_m is None else boundary_guard_m
        if (not math.isfinite(guard_m) or not math.isfinite(boundary_ring_m)
                or not 0 <= guard_m <= boundary_ring_m or boundary_ring_m <= 0):
            raise ValueError("Use 0 <= boundary guard <= positive background ring")

        rgb_extent = output_dir / "rgb.tif"
        state.update(stage="export_rgb_extent", rgb_extent=str(rgb_extent),
                     source_rgb_band_indexes=source_rgb_indexes)
        _write_manifest(manifest_path, state)
        with _timed_stage(state, "export_rgb_extent"):
            _export_rgb_extent(source_image, rgb_extent, source_rgb_indexes)
        input_image = rgb_extent
        rgb_indexes = [1, 2, 3]

        from deadwoodai.pipeline import predict as run_sam

        state.update(stage="sam_segmentation_and_log_selection")
        _write_manifest(manifest_path, state)
        sam_dir = output_dir / "sam"
        with _timed_stage(state, "sam_segmentation_and_log_selection"):
            sam_result = run_sam(input_image, sam_dir, device=device, run_analysis=False)
        sam_vector = Path(sam_result["post_output_dir"]) / "logs_merged_straightened.shp"
        if _feature_count(sam_vector) == 0:
            sam_vector = sam_vector.with_name("logs_merged.shp")
        sam_post_dir = Path(sam_result["post_output_dir"])
        sam_selected_vector = sam_post_dir / "logs_only.shp"
        selected_sam_logs = _feature_count(sam_selected_vector)
        raw_sam = Path(sam_result["sam_output"])
        raw_sam_count = _feature_count(raw_sam)
        state["sam"] = {
            "raw_candidate_vector": str(raw_sam), "raw_candidate_count": raw_sam_count,
            "selected_log_vector": str(sam_selected_vector),
            "selected_log_count": selected_sam_logs,
            "refined_polygon_vector": str(sam_vector),
            "refined_polygon_count": _feature_count(sam_vector),
            "centerline_vector": str(sam_post_dir / "logs_centerlines.shp"),
            "centerline_count": _feature_count(sam_post_dir / "logs_centerlines.shp"),
        }
        sam_outputs = {
            "rgb_extent": str(rgb_extent),
            "sam_raw_candidate_vector": str(raw_sam) if raw_sam.is_file() else None,
            "sam_selected_log_polygons": str(sam_selected_vector) if sam_selected_vector.is_file() else None,
            "sam_refined_log_polygons": str(sam_vector) if sam_vector.is_file() else None,
            "sam_centerlines": str(sam_post_dir / "logs_centerlines.shp")
            if (sam_post_dir / "logs_centerlines.shp").is_file() else None,
        }
        if product_set == "sam":
            state.update(status="complete", stage="complete_sam", outputs=sam_outputs)
            _write_manifest(manifest_path, state)
            return state
        if selected_sam_logs == 0:
            state.update(
                status="complete_no_sam_log_candidates",
                stage="cnn_skipped_no_pseudo_positive_labels",
                note="SAM completed, but its GIS log-selection stage returned no polygons; CNN training and inference were skipped.",
            )
            _write_manifest(manifest_path, state)
            return state

        from deadwoodai.learning.run import predict_blended
        from deadwoodai.learning.run import train
        from deadwoodai.learning.vectorize import (
            select_candidates_by_mean_probability,
            vectorize_probability,
        )

        training_dir = output_dir / "cnn" / "training"
        training_dir.mkdir(parents=True)
        input_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", source_image.stem).strip("_-") or "scene"
        scene_id = f"{input_stem}_sam_pseudo"
        preparation_dir = training_dir / "label_preparation"
        refined_labels_dir = training_dir / "rgb_refinement"
        state.update(stage="prepare_initial_labels", training_labels=str(training_dir / "labels"))
        _write_manifest(manifest_path, state)
        with _timed_stage(state, "prepare_initial_labels"):
            prepare_initial(input_image, sam_selected_vector, preparation_dir,
                            background_ring_m=boundary_ring_m, boundary_guard_m=guard_m)
        state.update(stage="refine_rgb_labels")
        _write_manifest(manifest_path, state)
        with _timed_stage(state, "refine_rgb_labels"):
            refine_labels(input_image, preparation_dir / "retained_sections.gpkg",
                          preparation_dir / "retained_centerlines.gpkg",
                          preparation_dir / "base_full.tif", preparation_dir / "base_train.tif",
                          refined_labels_dir)

        def make_dataset(scheme, folder):
            labels = folder / "labels" / scene_id / "labels.tif"
            labels.parent.mkdir(parents=True, exist_ok=True)
            source = (preparation_dir if scheme == "initial" else refined_labels_dir) / LABEL_FILES[scheme]
            shutil.copyfile(source, labels)
            dataset = folder / "dataset.json"
            _write_manifest(dataset, {"format_version": 1,
                "classes": {"background": 0, "wood": 1, "unknown": 255},
                "scenes": [{"scene_id": scene_id, "site_id": input_stem, "split": "train",
                            "label_source": "pseudo", "image": str(input_image),
                            "labels": str(labels), "rgb_bands": rgb_indexes,
                            "background_weight": background_weight}]})
            return dataset

        dataset_path = make_dataset(label_scheme, training_dir)

        model_dir = training_dir / "model"
        state.update(stage="train_same_image_unet", dataset=str(dataset_path), model_dir=str(model_dir))
        _write_manifest(manifest_path, state)
        with _timed_stage(state, "train_same_image_unet"):
            checkpoint = train(
                dataset_path, model_dir, epochs=epochs, tile_size=tile_size,
                batch_size=batch_size, base_channels=16, learning_rate=0.001,
                q=0.7, pseudo_weight=pseudo_weight, device=cnn_device, seed=seed,
                pseudo_only=True, max_tiles=max_tiles, feature_recipe=cnn_feature_recipe,
            )
        with rasterio.open(input_image) as source:
            target_crs = source.crs

        probability_path = output_dir / "cnn" / "wood_probability.tif"
        state.update(stage="full_image_cnn_inference", checkpoint=str(checkpoint),
                     probability_raster=str(probability_path), cnn_device=cnn_device)
        _write_manifest(manifest_path, state)
        with _timed_stage(state, "full_image_cnn_inference"):
            predict_blended(input_image, checkpoint, probability_path, device=cnn_device,
                            core=256, stride=192, halo=64)

        from deadwoodai.post.probability_classes import export_jenks_classes
        state.update(stage="classify_wood_scores")
        _write_manifest(manifest_path, state)
        with _timed_stage(state, "classify_wood_scores"):
            score_classes = export_jenks_classes(probability_path, output_dir / "cnn" / "score_classes")

        unet_products_dir = output_dir / "cnn" / "unet_products_t050"
        if refine_outputs and product_set != "scores":
            from deadwoodai.post.unet_products import export_unet_products
            state.update(stage="export_unet_pools_and_logs")
            _write_manifest(manifest_path, state)
            with _timed_stage(state, "export_unet_pools_and_logs"):
                state["unet_products_t050"] = export_unet_products(probability_path, unet_products_dir)

        state["label_schemes"] = {"primary": label_scheme, "alternatives": {}}
        if compare_label_schemes:
            import numpy as np
            for scheme in SCHEMES:
                if scheme == label_scheme:
                    continue
                alt_dir = output_dir / "cnn" / "alternatives" / scheme
                dataset = make_dataset(scheme, alt_dir / "training")
                labels_path = dataset.parent / "labels" / scene_id / "labels.tif"
                counts = np.zeros(2, dtype=np.int64)
                with rasterio.open(labels_path) as src:
                    for _, window in src.block_windows(1):
                        values = src.read(1, window=window)
                        counts += [np.count_nonzero(values == k) for k in (0, 1)]
                if not counts.all():
                    state["label_schemes"]["alternatives"][scheme] = {
                        "status": "skipped_missing_training_class", "training_counts": counts.tolist()}
                    continue
                alt_model = alt_dir / "training" / "model"
                with _timed_stage(state, f"train_{scheme}"):
                    alt_checkpoint = train(
                        dataset, alt_model, epochs=epochs, tile_size=tile_size,
                        batch_size=batch_size, base_channels=16, learning_rate=.001,
                        q=.7, pseudo_weight=pseudo_weight, device=cnn_device, seed=seed,
                        pseudo_only=True, max_tiles=max_tiles, feature_recipe=cnn_feature_recipe,
                    )
                alt_probability = alt_dir / "wood_probability.tif"
                with _timed_stage(state, f"infer_{scheme}"):
                    predict_blended(input_image, alt_checkpoint, alt_probability, device=cnn_device,
                                    core=256, stride=192, halo=64)
                with _timed_stage(state, f"classify_{scheme}"):
                    export_jenks_classes(alt_probability, alt_dir / "score_classes")
                if refine_outputs and product_set != "scores":
                    with _timed_stage(state, f"unet_pools_and_logs_{scheme}"):
                        export_unet_products(alt_probability, alt_dir / "unet_products_t050")
                if product_set in {"scores", "unet"}:
                    state["label_schemes"]["alternatives"][scheme] = {
                        "status": "complete", "checkpoint": str(alt_checkpoint),
                        "probability_raster": str(alt_probability),
                        "score_classes": str(alt_dir / "score_classes"),
                        "unet_products": str(alt_dir / "unet_products_t050") if product_set == "unet" else None,
                    }
                    continue
                alt_candidates = alt_dir / "cnn_candidates.gpkg"
                with _timed_stage(state, f"vectorize_{scheme}"):
                    vectorize_probability(alt_probability, alt_candidates, threshold=threshold,
                                          min_area_m2=min_area_m2, image_path=input_image)
                    if threshold != .20:
                        vectorize_probability(alt_probability, alt_dir / "cnn_candidates_t020.gpkg",
                                              threshold=.20, min_area_m2=min_area_m2,
                                              image_path=input_image)
                    alt_count = _feature_count(alt_candidates)
                    alt_shp = _candidate_shapefile(alt_candidates, alt_count)
                if refine_outputs and alt_count and product_set == "all":
                    from deadwoodai.post.profiles import get_post_profile
                    with _timed_stage(state, f"gis_{scheme}"):
                        _run_geometry_refinement(alt_candidates, alt_dir / "refined", input_image,
                                                 get_post_profile("deadwoodai-cnn-conservative-v1"))
                state["label_schemes"]["alternatives"][scheme] = {
                    "status": "complete", "checkpoint": str(alt_checkpoint),
                    "probability_raster": str(alt_probability), "score_classes": str(alt_dir / "score_classes"),
                    "candidate_vector": str(alt_candidates), "candidate_count": alt_count,
                    "candidate_shapefile": str(alt_shp) if alt_shp else None,
                    "refined_directory": str(alt_dir / "refined") if refine_outputs and alt_count and product_set == "all" else None,
                }
            _write_manifest(manifest_path, state)

        if product_set in {"scores", "unet"}:
            state["cnn"] = {
                "checkpoint": str(checkpoint), "probability_raster": str(probability_path),
                "label_scheme": label_scheme, "score_thresholds": score_classes["thresholds"],
            }
            state.update(status="complete", stage=f"complete_{product_set}", outputs={
                **sam_outputs,
                "training_dataset_manifest": str(dataset_path), "model_checkpoint": str(checkpoint),
                "cnn_wood_probability_raster": str(probability_path),
                "cnn_wood_score_classes": str(output_dir / "cnn" / "score_classes" / "wood_score_classes.tif"),
                "cnn_score_classification": str(output_dir / "cnn" / "score_classes" / "classification.json"),
                "unet_pools_and_logs_directory": str(unet_products_dir) if product_set == "unet" else None,
            })
            _write_manifest(manifest_path, state)
            return state

        if refine_outputs:
            from deadwoodai.post.combine_log_candidates import combine_logs
            combined_logs_dir = output_dir / "outputs" / "combined_logs_t050"
            with _timed_stage(state, "combine_sam_unet_logs"):
                state["combined_logs_t050"] = combine_logs(
                    sam_post_dir / "logs_merged.shp", unet_products_dir / "logs_Unet.shp",
                    probability_path, combined_logs_dir)

        candidate_path = output_dir / "cnn" / "cnn_candidates.gpkg"
        state.update(stage="cnn_vectorization", cnn_candidate_vector=str(candidate_path))
        _write_manifest(manifest_path, state)
        with _timed_stage(state, "cnn_vectorization"):
            vectorize_probability(
                probability_path, candidate_path, threshold=threshold,
                min_area_m2=min_area_m2, image_path=input_image,
            )
            if threshold != .20:
                vectorize_probability(probability_path, output_dir / "cnn" / "cnn_candidates_t020.gpkg",
                                      threshold=.20, min_area_m2=min_area_m2, image_path=input_image)
        cnn_candidate_count = _feature_count(candidate_path)
        candidate_shapefile = _candidate_shapefile(candidate_path, cnn_candidate_count)
        state["cnn"] = {
            "checkpoint": str(checkpoint), "probability_raster": str(probability_path),
            "label_scheme": label_scheme, "score_classes": str(output_dir / "cnn" / "score_classes"),
            "score_thresholds": score_classes["thresholds"],
            "raw_candidate_vector": str(candidate_path),
            "raw_candidate_shapefile": str(candidate_shapefile) if cnn_candidate_count else None,
            "candidate_vector": str(candidate_path),
            "candidate_count": int(cnn_candidate_count),
            "raw_candidate_count": int(cnn_candidate_count),
            "training_labels": str(dataset_path.parent),
            "training_manifest": str(model_dir / "training_manifest.json"),
        }

        cnn_refinement_input = candidate_path
        evidence_selected_candidate_path = None
        if min_object_probability is not None and cnn_candidate_count:
            selected_candidate_path = output_dir / "cnn" / "cnn_candidates_selected.gpkg"
            selection = select_candidates_by_mean_probability(
                candidate_path, selected_candidate_path,
                minimum_mean_probability=min_object_probability,
            )
            cnn_refinement_input = selected_candidate_path
            evidence_selected_candidate_path = selected_candidate_path
            state["cnn"].update({
                "evidence_selected_vector": str(selected_candidate_path),
                "evidence_selected_count": selection["selected_count"],
                "minimum_mean_probability": selection["minimum_mean_probability"],
            })

        state.update(stage="write_unrefined_combined_candidates")
        _write_manifest(manifest_path, state)
        raw_dir = output_dir / "outputs" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        combined = _candidate_frame(
            [(raw_sam, "SAM"), (candidate_path, "CNN")], target_crs
        )
        if combined.empty:
            state.update(status="complete_no_candidates", stage="no_raw_candidates")
            _write_manifest(manifest_path, state)
            return state
        combined_gpkg = raw_dir / "sam_cnn_candidates.gpkg"
        combined_shp = raw_dir / "sam_cnn_candidates.shp"
        combined.to_file(combined_gpkg, layer="sam_cnn_candidates", driver="GPKG", index=False)
        combined.to_file(combined_shp, driver="ESRI Shapefile", index=False)
        state["raw_combined"] = {
            "vector_gpkg": str(combined_gpkg), "vector_shp": str(combined_shp),
            "feature_count": int(len(combined)),
            "sam_feature_count": int((combined["source"] == "SAM").sum()),
            "cnn_feature_count": int((combined["source"] == "CNN").sum()),
        }

        combined_refinement_input = combined_gpkg
        selected_combined_gpkg = None
        if min_object_probability is not None:
            raw_combined_frame = _candidate_frame(
                [(raw_sam, "SAM"), (cnn_refinement_input, "CNN")], target_crs
            )
            selected_dir = output_dir / "outputs" / "selected"
            selected_dir.mkdir(parents=True, exist_ok=True)
            selected_combined_gpkg = selected_dir / "sam_cnn_candidates.gpkg"
            raw_combined_frame.to_file(
                selected_combined_gpkg, layer="sam_cnn_candidates_selected",
                driver="GPKG", index=False,
            )
            combined_refinement_input = selected_combined_gpkg
            state["selected_combined"] = {
                "vector_gpkg": str(selected_combined_gpkg),
                "feature_count": len(raw_combined_frame),
                "cnn_minimum_mean_probability": float(min_object_probability),
            }

        base_outputs = {
            "rgb_extent": str(rgb_extent),
            "sam_raw_candidate_vector": str(raw_sam),
            "sam_selected_log_polygons": str(sam_selected_vector),
            "sam_refined_log_polygons": str(sam_vector),
            "sam_centerlines": str(sam_post_dir / "logs_centerlines.shp"),
            "cnn_raw_candidate_polygons_gpkg": str(candidate_path),
            "cnn_raw_candidate_polygons_shp": str(candidate_shapefile) if cnn_candidate_count else None,
            "cnn_evidence_selected_candidates_gpkg": (
                str(evidence_selected_candidate_path)
                if evidence_selected_candidate_path is not None else None
            ),
            "cnn_wood_probability_raster": str(probability_path),
            "cnn_wood_score_classes": str(output_dir / "cnn" / "score_classes" / "wood_score_classes.tif"),
            "cnn_score_classification": str(output_dir / "cnn" / "score_classes" / "classification.json"),
            "unet_pools_and_logs_directory": str(unet_products_dir) if refine_outputs else None,
            "combined_sam_unet_logs_directory": str(combined_logs_dir) if refine_outputs else None,
            "combined_unrefined_candidates_gpkg": str(combined_gpkg),
            "combined_unrefined_candidates_shp": str(combined_shp),
            "combined_evidence_selected_candidates_gpkg": (
                str(selected_combined_gpkg) if selected_combined_gpkg is not None else None
            ),
        }

        if not refine_outputs:
            state.update(
                status="complete", stage="complete_refinement_skipped",
                refinement={
                    "enabled": False,
                    "note": "CNN and combined outputs are retained before GIS refinement. "
                    "SAM log selection remains enabled to create CNN pseudo-labels.",
                },
                outputs=base_outputs,
            )
            _write_manifest(manifest_path, state)
            return state

        from deadwoodai.post.profiles import get_post_profile

        profile = get_post_profile("deadwoodai-cnn-conservative-v1")
        state["cnn"]["post_profile"] = "deadwoodai-cnn-conservative-v1"
        cnn_refined_dir = output_dir / "cnn" / "refined"
        state.update(
            stage="cnn_geometry_refinement",
            cnn_refined_products=str(cnn_refined_dir),
        )
        _write_manifest(manifest_path, state)
        cnn_refinement_count = _feature_count(cnn_refinement_input) if product_set == "all" else 0
        if cnn_refinement_count:
            with _timed_stage(state, "cnn_geometry_refinement"):
                _run_geometry_refinement(cnn_refinement_input, cnn_refined_dir, input_image, profile)
            cnn_selected_vector = cnn_refined_dir / "logs_only.shp"
            cnn_refined_vector = cnn_refined_dir / "logs_merged_straightened.shp"
            cnn_centerlines = cnn_refined_dir / "logs_centerlines.shp"
            state["cnn"].update({
                "selected_log_vector": str(cnn_selected_vector),
                "selected_log_count": _feature_count(cnn_selected_vector),
                "refined_polygon_vector": str(cnn_refined_vector),
                "refined_polygon_count": _feature_count(cnn_refined_vector),
                "centerline_vector": str(cnn_centerlines),
                "centerline_count": _feature_count(cnn_centerlines),
            })
        else:
            state["cnn"].update({
                "selected_log_vector": None, "selected_log_count": 0,
                "refined_polygon_vector": None, "refined_polygon_count": 0,
                "centerline_vector": None, "centerline_count": 0,
                "refinement_note": (
                    "Standalone CNN GIS refinement was not requested."
                    if product_set == "combined" else
                    "No CNN candidates met the requested mean-probability threshold."
                    if cnn_candidate_count else "No CNN candidate polygons were generated."
                ),
            })

        final_dir = output_dir / "outputs" / "refined"
        final_dir.mkdir(parents=True)
        state.update(stage="gis_geometry_refinement", final_products=str(final_dir))
        _write_manifest(manifest_path, state)
        with _timed_stage(state, "combined_geometry_refinement"):
            _run_geometry_refinement(combined_refinement_input, final_dir, input_image, profile)

        report_dir = output_dir / "reports"
        state.update(stage="deadwood_and_cwd_reporting", reports=str(report_dir))
        _write_manifest(manifest_path, state)
        final_polygons = final_dir / "logs_merged_straightened.shp"
        final_lines = final_dir / "logs_centerlines.shp"
        final_merged = final_dir / "logs_merged.shp"
        final_count = _feature_count(final_polygons)
        with _timed_stage(state, "deadwood_and_cwd_reporting"):
            if final_count:
                from deadwoodai.post.cwd_indicators import run as run_cwd
                from deadwoodai.post.stats_and_viz import run_stats

                run_stats(final_dir, report_dir=report_dir / "deadwood", compare=True)
                run_cwd(final_merged, final_polygons, final_lines,
                        report_dir / "cwd_indicators", grid_cell_m=grid_cell_m,
                        ripley=ripley, pdf=True)
            else:
                _write_zero_reports(report_dir)

        state.update(
            status="complete", stage="complete",
            outputs={
                **base_outputs,
                "cnn_selected_log_polygons": str(cnn_refined_dir / "logs_only.shp") if cnn_refinement_count else None,
                "cnn_refined_log_polygons": str(cnn_refined_dir / "logs_merged_straightened.shp") if cnn_refinement_count else None,
                "cnn_refined_centerlines": str(cnn_refined_dir / "logs_centerlines.shp") if cnn_refinement_count else None,
                "cnn_refined_stage_directory": str(cnn_refined_dir) if cnn_refinement_count else None,
                "training_label_raster": str(dataset_path.parent / scene_id / "labels.tif"),
                "training_dataset_manifest": str(dataset_path),
                "model_checkpoint": str(checkpoint),
                "wood_probability_raster": str(probability_path),
                "unrefined_combined_candidates_gpkg": str(combined_gpkg),
                "unrefined_combined_candidates_shp": str(combined_shp),
                "refined_log_polygons_shp": str(final_polygons),
                "refined_centerlines_shp": str(final_lines),
                "deadwood_reports": str(report_dir / "deadwood"),
                "cwd_reports": str(report_dir / "cwd_indicators"),
            },
            refinement={
                "enabled": True,
                "cnn_post_profile": "deadwoodai-cnn-conservative-v1",
                "cnn_minimum_mean_probability": min_object_probability,
                "cnn_refinement_directory": str(cnn_refined_dir) if cnn_refinement_count else None,
                "combined_refinement_directory": str(final_dir),
                "sam_log_selection_remains_separate": True,
            },
            refined_polygon_count=final_count,
            centerline_count=_feature_count(final_lines),
            parameters={
                "rgb_band_indexes": rgb_indexes,
                "source_rgb_band_indexes": source_rgb_indexes,
                "ground_sample_distance_m": ground_sample_distance_m,
                "pseudo_label_inset_m": inset_m,
                "provisional_background_ring_m": boundary_ring_m,
                "boundary_guard_m": guard_m,
                "training_epochs": epochs, "training_tile_size_px": tile_size,
                "training_tile_limit": max_tiles, "batch_size": batch_size,
                "learning_rate": 0.001, "generalized_cross_entropy_q": 0.7,
                "pseudo_label_weight": pseudo_weight,
                "background_label_weight": background_weight, "label_scheme": label_scheme,
                "compare_label_schemes": compare_label_schemes,
                "inference_core_px": 256, "inference_stride_px": 192, "inference_halo_px": 64,
                "cnn_feature_recipe": cnn_feature_recipe,
                "threshold": threshold, "minimum_candidate_area_m2": min_area_m2,
                "minimum_object_mean_probability": min_object_probability,
                "cwd_grid_cell_m": grid_cell_m,
                "independent_accuracy_assessment": "not performed",
            },
        )
        _write_manifest(manifest_path, state)
        return state
    except (KeyboardInterrupt, SystemExit) as exc:
        state.update(status="interrupted", error_type=type(exc).__name__)
        raise
    except Exception as exc:
        state.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        state["timing"]["elapsed_seconds"] = perf_counter() - total_tick
        state["timing"]["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _write_manifest(manifest_path, state)

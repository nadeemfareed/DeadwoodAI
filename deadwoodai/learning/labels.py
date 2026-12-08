"""Prepare sparse wood/background labels on the input RGB raster grid."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from shapely.geometry import box


UNKNOWN = 255


def validate_splits(scenes, strategy="site", buffer_m=0.0):
    if strategy not in ("site", "spatial"):
        raise ValueError("split_strategy must be site or spatial")
    if not math.isfinite(buffer_m) or buffer_m < 0:
        raise ValueError("split_buffer_m must be finite and nonnegative")
    seen = []
    for scene in scenes:
        for previous in seen:
            if scene["site_id"] != previous["site_id"] or scene["split"] == previous["split"]:
                continue
            if strategy == "site":
                raise ValueError(f"Site {scene['site_id']} appears in multiple splits")
            with rasterio.open(scene["image"]) as current, rasterio.open(previous["image"]) as other:
                if (current.crs != other.crs or current.crs is None or
                        not current.crs.is_projected or
                        not math.isclose(current.crs.linear_units_factor[1], 1.0)):
                    raise ValueError("Spatial split images must use the same projected metre CRS")
                a = box(*current.bounds)
                b = box(*other.bounds)
                if a.intersection(b).area > 0 or a.distance(b) < buffer_m:
                    raise ValueError("Spatial train/validation/test areas overlap or violate split_buffer_m")
        seen.append(scene)


def rgb_bands(src):
    colors = [color.name for color in src.colorinterp]
    if src.count < 3 or any(dtype != "uint8" for dtype in src.dtypes[:3]):
        raise ValueError("CNN inputs require an RGB uint8 GeoTIFF with at least three bands")
    if all(channel in colors for channel in ("red", "green", "blue")):
        return [colors.index(channel) + 1 for channel in ("red", "green", "blue")]
    return [1, 2, 3]


def read_polygons(path, crs):
    frame = gpd.read_file(path)
    if frame.crs is None:
        raise ValueError(f"Annotation CRS is missing: {path}")
    frame = frame.to_crs(crs)
    if frame.geometry.isna().any() or (~frame.geometry.is_valid).any():
        raise ValueError(f"Annotations contain missing or invalid geometry: {path}")
    if not frame.geom_type.isin(["Polygon", "MultiPolygon"]).all():
        raise ValueError(f"Annotations must be polygons: {path}")
    return frame.loc[~frame.geometry.is_empty].copy()


def rasterize_window(frame, src, window):
    height, width = int(window.height), int(window.width)
    bounds = box(*rasterio.windows.bounds(window, src.transform))
    selected = frame.iloc[frame.sindex.query(bounds, predicate="intersects")]
    if selected.empty:
        return np.zeros((height, width), dtype=bool)
    return rasterize(
        [(geometry, 1) for geometry in selected.geometry],
        out_shape=(height, width), transform=src.window_transform(window),
        fill=0, dtype="uint8",
    ).astype(bool)


def prepare_labels(manifest_path, output, *, inset_m=0.03,
                   boundary_ring_m=0.0, boundary_guard_m=0.0):
    """Write 0=reviewed background, 1=wood interior, 255=unknown.

    Each scene has an explicit site ID and split. Site separation is the
    default; explicit spatial pilots validate separation of cropped extents.
    Reviewed validation/test masks retain their annotated boundaries.
    Pseudo-label contraction and optional exterior background rings apply to
    training only. Rings are provisional labels: missed neighbouring logs can
    contaminate them. A guard band stays unknown and every supplied positive
    polygon is excluded, including positives belonging to other objects.
    """
    if not math.isfinite(inset_m) or inset_m < 0:
        raise ValueError("inset_m must be finite and nonnegative")
    if any(not math.isfinite(value) or value < 0
           for value in (boundary_ring_m, boundary_guard_m)):
        raise ValueError("Boundary ring and guard widths must be finite and nonnegative")
    manifest_path = Path(manifest_path).resolve()
    output = Path(output).resolve()
    raw = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    scenes = raw.get("scenes", [])
    if not scenes:
        raise ValueError("The manifest requires a nonempty scenes list")
    site_splits, scene_ids, specs = {}, set(), []
    for scene in scenes:
        site_id = str(scene["site_id"])
        scene_id = str(scene.get("scene_id", site_id))
        split = scene["split"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", scene_id) or scene_id in scene_ids:
            raise ValueError("Scene IDs must be unique and contain letters, numbers, _ or -")
        if split not in ("train", "validation", "test"):
            raise ValueError("Split must be train, validation or test")
        if raw.get("split_strategy", "site") == "site" and site_id in site_splits and site_splits[site_id] != split:
            raise ValueError(f"Site {site_id} appears in multiple splits")
        reviewed = scene.get("label_source", "pseudo") == "reviewed"
        if not site_id.strip():
            raise ValueError("Each scene requires a nonempty site_id")
        if scene.get("label_source", "pseudo") not in ("pseudo", "reviewed"):
            raise ValueError("label_source must be pseudo or reviewed")
        if split != "train" and not reviewed:
            raise ValueError("Validation and test annotations must be independently reviewed")
        background_weight = float(scene.get("background_weight", 1.0))
        if not 0 < background_weight <= 1:
            raise ValueError("background_weight must lie in (0, 1]")
        if split != "train" and background_weight != 1:
            raise ValueError("Validation and test background must be reviewed with full weight")
        paths = {}
        for key in ("image", "positives", "background"):
            value = scene.get(key)
            if key != "background" and not value:
                raise ValueError(f"Scene {scene_id} requires {key}")
            if key != "background" or value:
                path = Path(value).expanduser()
                paths[key] = (manifest_path.parent / path).resolve()
                if not paths[key].is_file():
                    raise FileNotFoundError(paths[key])
        specs.append(dict(scene_id=scene_id, site_id=site_id, split=split,
                          reviewed=reviewed, background_weight=background_weight, paths=paths))
        scene_ids.add(scene_id)
        site_splits[site_id] = split
    strategy = raw.get("split_strategy", "site")
    buffer_m = float(raw.get("split_buffer_m", 0))
    validate_splits([dict(site_id=s["site_id"], split=s["split"], image=s["paths"]["image"])
                     for s in specs], strategy, buffer_m)
    output.mkdir(parents=True, exist_ok=False)
    prepared = []
    for spec in specs:
        directory = output / spec["scene_id"]
        directory.mkdir()
        image = spec["paths"]["image"]
        label_path = directory / "labels.tif"
        with rasterio.open(image) as src:
            indexes = rgb_bands(src)
            if src.crs is None or not src.crs.is_projected or not math.isclose(
                src.crs.linear_units_factor[1], 1.0
            ):
                raise ValueError("Training-label contraction requires a projected metre CRS")
            positives = read_polygons(spec["paths"]["positives"], src.crs)
            cores = positives.copy()
            contraction = 0.0 if spec["reviewed"] else inset_m
            if contraction:
                cores.geometry = cores.geometry.buffer(-contraction)
                cores = cores.loc[~cores.geometry.is_empty].copy()
            use_ring = spec["split"] == "train" and not spec["reviewed"] and boundary_ring_m > 0
            if use_ring:
                exterior = positives.copy()
                exterior.geometry = exterior.geometry.buffer(boundary_guard_m + boundary_ring_m)
                protected = positives.copy()
                if boundary_guard_m:
                    protected.geometry = protected.geometry.buffer(boundary_guard_m)
            background_path = spec["paths"].get("background")
            background = read_polygons(background_path, src.crs) if background_path else (
                gpd.GeoDataFrame(geometry=[], crs=src.crs)
            )
            profile = dict(driver="GTiff", width=src.width, height=src.height, count=1,
                           dtype="uint8", crs=src.crs, transform=src.transform,
                           nodata=UNKNOWN, tiled=True, compress="deflate", BIGTIFF="IF_SAFER")
            counts = np.zeros(3, dtype=np.int64)
            ring_pixels = 0
            with rasterio.open(label_path, "w", **profile) as dst:
                for _, window in dst.block_windows(1):
                    full_mask = rasterize_window(positives, src, window)
                    core_mask = rasterize_window(cores, src, window)
                    bg_mask = rasterize_window(background, src, window)
                    valid = np.all(src.read_masks(indexes, window=window) > 0, axis=0)
                    labels = np.full(full_mask.shape, UNKNOWN, dtype=np.uint8)
                    labels[bg_mask & ~full_mask & valid] = 0
                    labels[core_mask & ~bg_mask & valid] = 1
                    if use_ring:
                        ring_mask = (rasterize_window(exterior, src, window) &
                                     ~rasterize_window(protected, src, window) &
                                     ~full_mask & ~bg_mask & valid)
                        labels[ring_mask] = 0
                        ring_pixels += int(ring_mask.sum())
                    # Overlaps between contradictory labels remain unknown.
                    dst.write(labels, 1, window=window)
                    counts += [np.count_nonzero(labels == value) for value in (0, 1, UNKNOWN)]
            prepared.append(dict(
                scene_id=spec["scene_id"], site_id=spec["site_id"], split=spec["split"],
                image=str(image), labels=str(label_path), rgb_bands=indexes,
                label_source="reviewed" if spec["reviewed"] else "pseudo",
                background_weight=spec["background_weight"],
                inset_m=contraction, positive_polygons=len(positives), positive_cores=len(cores),
                background_pixels=int(counts[0]), wood_pixels=int(counts[1]),
                unknown_pixels=int(counts[2]),
                boundary_ring_m=boundary_ring_m if use_ring else 0.0,
                boundary_guard_m=boundary_guard_m if use_ring else 0.0,
                automatic_boundary_background_pixels=ring_pixels,
            ))
    result = dict(format_version=1, split_strategy=strategy, split_buffer_m=buffer_m,
                  classes={"background": 0, "wood": 1, "unknown": UNKNOWN},
                  source_manifest=str(manifest_path), scenes=prepared)
    path = output / "dataset.json"
    temporary = output / "dataset.partial.json"
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.replace(path)
    return path


def load_dataset(path):
    path = Path(path).resolve()
    dataset = json.loads(path.read_text(encoding="utf-8-sig"))
    if dataset.get("format_version") != 1 or not dataset.get("scenes"):
        raise ValueError("Unsupported or empty CNN dataset manifest")
    for scene in dataset["scenes"]:
        for key in ("image", "labels"):
            scene[key] = str((path.parent / scene[key]).resolve())
    validate_splits(dataset["scenes"], dataset.get("split_strategy", "site"),
                    float(dataset.get("split_buffer_m", 0)))
    return dataset

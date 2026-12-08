#!/usr/bin/env python
"""Create a compact, reproducible README plate from real study outputs.

Each row is one site and each column is the same processing stage. Within a
row, all four panels show the identical 10 m square map extent. Windows are
selected from the areas with the greatest density of final CNN log polygons;
they are illustrative examples, not independent validation samples.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pyproj import CRS as PyprojCRS
import rasterio
from matplotlib import patheffects
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds
from shapely.geometry import box


SCENES = {
    "5cd": ("5cd", "5cd/5cd_rgb_uint8.tif"),
    "TH_A": ("TH_A", "TH_A/TH_A_rgb_uint8.tif"),
    "6b3": ("6b3", "6b3/6b3_rgb_uint8.tif"),
    "Sycan_Grass": ("Sycan Grass", "Sycan_Grass/Sycan_Grass_rgb_uint8.tif"),
    "Lubrecht_RGB": ("Lubrecht RGB", "Lubrecht/Lubrecht_RGB.tif"),
}
DEFAULT_SCENES = ("5cd", "TH_A", "Lubrecht_RGB")
STAGE_TITLES = (
    "RGB input",
    "SAM-selected polygons",
    "CNN wood probability",
    "GIS-refined polygons + centerlines",
)


def _final_cnn_dir(case_root: Path) -> Path:
    for name in ("junction_v4_resume", "junction_v4"):
        candidate = case_root / "CNN" / name
        if (candidate / "logs_merged_straightened.shp").is_file():
            return candidate
    raise FileNotFoundError(f"No final CNN polygon layer found under {case_root / 'CNN'}")


def _projected_metre_crs(crs) -> bool:
    if crs is None:
        return False
    projected = PyprojCRS.from_wkt(crs.to_wkt())
    if not projected.is_projected:
        return False
    axes = projected.axis_info
    return bool(axes) and all(
        axis.unit_name.lower() in {"metre", "meter"}
        and abs(axis.unit_conversion_factor - 1.0) < 1e-9
        for axis in axes[:2]
    )


def choose_dense_window(
    polygons: gpd.GeoDataFrame,
    bounds: tuple[float, float, float, float],
    size_m: float,
) -> tuple[tuple[float, float, float, float], int]:
    """Return a full, exact-size grid window with the most log representatives."""
    left, bottom, right, top = bounds
    ncols = int(np.floor((right - left) / size_m))
    nrows = int(np.floor((top - bottom) / size_m))
    if ncols < 1 or nrows < 1:
        raise ValueError(f"Image is smaller than the requested {size_m:g} m window")

    valid = polygons.loc[
        polygons.geometry.notna() & ~polygons.geometry.is_empty
    ]
    if valid.empty:
        col, row, count = ncols // 2, nrows // 2, 0
    else:
        points = valid.geometry.representative_point()
        x = points.x.to_numpy()
        y = points.y.to_numpy()
        cols = np.floor((x - left) / size_m).astype(int)
        rows = np.floor((top - y) / size_m).astype(int)
        inside = (cols >= 0) & (cols < ncols) & (rows >= 0) & (rows < nrows)
        counts = np.bincount(rows[inside] * ncols + cols[inside], minlength=nrows * ncols)
        max_count = int(counts.max())
        tied = np.flatnonzero(counts == max_count)
        center_col, center_row = (ncols - 1) / 2, (nrows - 1) / 2
        selected = min(
            tied,
            key=lambda idx: (
                ((idx % ncols) - center_col) ** 2
                + ((idx // ncols) - center_row) ** 2,
                idx,
            ),
        )
        col, row, count = int(selected % ncols), int(selected // ncols), max_count

    xmin = left + col * size_m
    ymax = top - row * size_m
    return (xmin, ymax - size_m, xmin + size_m, ymax), count


def _read_rgb(dataset, bounds, pixels: int) -> np.ndarray:
    window = from_bounds(*bounds, transform=dataset.transform)
    window = window.round_offsets().round_lengths()
    window = window.intersection(Window(0, 0, dataset.width, dataset.height))
    data = dataset.read(
        indexes=(1, 2, 3),
        window=window,
        out_shape=(3, pixels, pixels),
        resampling=Resampling.nearest,
    )
    return np.moveaxis(data, 0, -1)


def _read_probability(dataset, bounds, pixels: int) -> np.ma.MaskedArray:
    window = from_bounds(*bounds, transform=dataset.transform)
    window = window.round_offsets().round_lengths()
    window = window.intersection(Window(0, 0, dataset.width, dataset.height))
    data = dataset.read(
        1,
        window=window,
        out_shape=(pixels, pixels),
        resampling=Resampling.bilinear,
        masked=True,
    )
    return np.ma.masked_invalid(data)


def _read_vectors(path: Path, crs, bounds) -> gpd.GeoDataFrame:
    frame = gpd.read_file(path)
    if frame.crs is None:
        raise ValueError(f"Vector layer has no CRS: {path}")
    if frame.crs != crs:
        frame = frame.to_crs(crs)
    clip = box(bounds[0], bounds[1], bounds[2], bounds[3])
    return frame.loc[frame.geometry.notna() & frame.geometry.intersects(clip)].copy()


def _add_scale_bar(ax, bounds) -> None:
    left, bottom, _, _ = bounds
    x0, x1 = left + 0.45, left + 5.45
    y = bottom + 0.6
    line, = ax.plot([x0, x1], [y, y], color="white", linewidth=3.0, zorder=8)
    line.set_path_effects([patheffects.Stroke(linewidth=5, foreground="#233746"), patheffects.Normal()])
    label = ax.text(
        (x0 + x1) / 2,
        y + 0.18,
        "5 m",
        color="white",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        zorder=9,
    )
    label.set_path_effects([patheffects.Stroke(linewidth=2.6, foreground="#233746"), patheffects.Normal()])


def _draw_image(ax, image, bounds) -> None:
    left, bottom, right, top = bounds
    ax.imshow(image, extent=(left, right, bottom, top), origin="upper", interpolation="nearest")
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_aspect("equal")
    ax.set_axis_off()


def build_figure(data_root: Path, output: Path, scene_names, size_m: float, pixels: int, dpi: int) -> None:
    input_root = data_root / "01_inputs"
    pipeline_root = data_root / "02_pipeline"
    prepared = []

    for scene_name in scene_names:
        label, image_relative = SCENES[scene_name]
        case_root = pipeline_root / scene_name
        image_path = input_root / image_relative
        sam_path = case_root / "SAM" / "deadwood" / "logs_merged.shp"
        prob_path = case_root / "CNN" / "segmentation" / "wood_probability.tif"
        cnn_dir = _final_cnn_dir(case_root)
        cnn_path = cnn_dir / "logs_merged_straightened.shp"
        centerline_path = cnn_dir / "logs_centerlines.shp"
        for path in (image_path, sam_path, prob_path, cnn_path, centerline_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required real-data output is missing: {path}")

        with rasterio.open(image_path) as image, rasterio.open(prob_path) as probability:
            if image.count < 3:
                raise ValueError(f"Expected RGB channels 1–3 in {image_path}")
            if not _projected_metre_crs(image.crs):
                raise ValueError(f"Expected a projected metre CRS in {image_path}")
            if abs(image.transform.b) > 1e-10 or abs(image.transform.d) > 1e-10:
                raise ValueError(f"Rotated source rasters are not supported: {image_path}")
            if (
                probability.crs != image.crs
                or probability.width != image.width
                or probability.height != image.height
                or probability.transform != image.transform
            ):
                raise ValueError(f"CNN probability grid does not match {image_path}")
            all_cnn = gpd.read_file(cnn_path)
            if all_cnn.crs is None:
                raise ValueError(f"Final CNN layer has no CRS: {cnn_path}")
            if all_cnn.crs != image.crs:
                all_cnn = all_cnn.to_crs(image.crs)
            bounds, polygon_count = choose_dense_window(all_cnn, tuple(image.bounds), size_m)
            if (
                bounds[0] < image.bounds.left - 1e-8
                or bounds[1] < image.bounds.bottom - 1e-8
                or bounds[2] > image.bounds.right + 1e-8
                or bounds[3] > image.bounds.top + 1e-8
            ):
                raise ValueError(f"Selected {size_m:g} m window extends beyond {image_path}")
            rgb = _read_rgb(image, bounds, pixels)
            wood_probability = _read_probability(probability, bounds, pixels)
            crs = image.crs

        sam = _read_vectors(sam_path, crs, bounds)
        cnn = _read_vectors(cnn_path, crs, bounds)
        centers = _read_vectors(centerline_path, crs, bounds)
        prepared.append((label, bounds, polygon_count, rgb, wood_probability, sam, cnn, centers))
        print(
            f"{label}: {size_m:g} m × {size_m:g} m window {bounds}; "
            f"{polygon_count} final CNN polygon representatives"
        )

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    rows = len(prepared)
    fig, axes = plt.subplots(rows, 4, figsize=(13.2, 3.35 * rows), squeeze=False)
    fig.subplots_adjust(left=0.018, right=0.995, bottom=0.012, top=0.955, wspace=0.025, hspace=0.075)

    for col, title in enumerate(STAGE_TITLES):
        axes[0, col].set_title(title, loc="left", pad=7)

    for row, (label, bounds, _, rgb, probability, sam, cnn, centers) in enumerate(prepared):
        ax_input, ax_sam, ax_probability, ax_final = axes[row]
        for ax in axes[row]:
            _draw_image(ax, rgb, bounds)

        ax_input.text(
            0.025,
            0.965,
            label,
            transform=ax_input.transAxes,
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
            color="#203746",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.88, "pad": 2.4},
            zorder=10,
        )
        _add_scale_bar(ax_input, bounds)

        if not sam.empty:
            sam.boundary.plot(ax=ax_sam, color="#00E5FF", linewidth=0.75, zorder=4)

        left, bottom, right, top = bounds
        alpha = np.ma.filled(np.clip((probability - 0.08) / 0.82, 0.0, 0.72), 0.0)
        ax_probability.imshow(
            probability,
            extent=(left, right, bottom, top),
            origin="upper",
            interpolation="nearest",
            cmap="magma",
            vmin=0,
            vmax=1,
            alpha=alpha,
            zorder=3,
        )

        if not cnn.empty:
            cnn.plot(ax=ax_final, facecolor="#55D68B", edgecolor="#00A858", linewidth=0.8, alpha=0.48, zorder=3)
        if not centers.empty:
            centers.plot(
                ax=ax_final,
                color="#152B39",
                linewidth=0.85,
                zorder=5,
                path_effects=[patheffects.Stroke(linewidth=2.2, foreground="white"), patheffects.Normal()],
            )

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=dpi, bbox_inches="tight", facecolor="white", metadata={"Software": "DeadwoodAI"})
    plt.close(fig)
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Harmonized_Deadwood_Study directory")
    parser.add_argument("--output", type=Path, required=True, help="Output PNG path")
    parser.add_argument("--scenes", nargs="+", choices=tuple(SCENES), default=DEFAULT_SCENES)
    parser.add_argument("--window-size-m", type=float, default=10.0, help="Square map-window side length in metres")
    parser.add_argument("--pixels", type=int, default=512, help="Display pixels per square panel")
    parser.add_argument("--dpi", type=int, default=220, help="PNG resolution for README display")
    args = parser.parse_args()
    if args.window_size_m <= 0 or args.pixels < 128 or args.dpi < 72:
        parser.error("window-size-m must be positive, pixels at least 128, and dpi at least 72")
    build_figure(args.data_root, args.output, args.scenes, args.window_size_m, args.pixels, args.dpi)


if __name__ == "__main__":
    main()

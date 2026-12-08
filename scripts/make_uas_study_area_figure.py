#!/usr/bin/env python
"""Create a publication plate of UAS orthomosaic extents and 30 m details."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Rectangle
from matplotlib.patheffects import Stroke, Normal
from rasterio.enums import Resampling
from rasterio.windows import Window


SITES = [
    ("TH_A", "TH_A", "TH_A/TH_A_rgb_uint8.tif", None),
    ("Lubrecht", "Lubrecht_RGB", "Lubrecht/Lubrecht_RGB.tif", None),
    ("6b3", "6b3", "6b3/6b3_rgb_uint8.tif", (754771.0, 4314285.0)),
    ("Sycan Grass", "Sycan_Grass", "Sycan_Grass/Sycan_Grass_rgb_uint8.tif", (649769.59, 4746407.04)),
    ("5cd", "5cd", "5cd/5cd_rgb_uint8.tif", None),
]


def _read_overview(dataset: rasterio.io.DatasetReader, max_side: int = 1200) -> np.ndarray:
    """Read a north-up overview in small windows to cap memory use."""
    scale = min(1.0, max_side / max(dataset.width, dataset.height))
    out_w = max(1, round(dataset.width * scale))
    out_h = max(1, round(dataset.height * scale))
    result = np.zeros((out_h, out_w, 3), dtype=np.uint8)
    tile = 128
    sx, sy = dataset.width / out_w, dataset.height / out_h

    for out_row in range(0, out_h, tile):
        rows = min(tile, out_h - out_row)
        row0 = max(0, math.floor(out_row * sy))
        row1 = min(dataset.height, math.ceil((out_row + rows) * sy))
        for out_col in range(0, out_w, tile):
            cols = min(tile, out_w - out_col)
            col0 = max(0, math.floor(out_col * sx))
            col1 = min(dataset.width, math.ceil((out_col + cols) * sx))
            window = Window(col0, row0, col1 - col0, row1 - row0)
            block = dataset.read(
                indexes=(1, 2, 3),
                window=window,
                out_shape=(3, rows, cols),
                resampling=Resampling.average,
            )
            result[out_row : out_row + rows, out_col : out_col + cols] = np.moveaxis(block, 0, -1)
    return result


def _rgb_with_alpha(rgb: np.ndarray) -> np.ndarray:
    rgba = np.empty((*rgb.shape[:2], 4), dtype=np.uint8)
    rgba[:, :, :3] = rgb
    rgba[:, :, 3] = np.where(np.any(rgb != 0, axis=2), 255, 0).astype(np.uint8)
    return rgba


def _select_detail_center(vector_path: Path, bounds, crs) -> tuple[float, float, int]:
    """Choose a 30 m view window containing many final CNN log polygons."""
    logs = gpd.read_file(vector_path)
    if logs.crs is not None and crs is not None and logs.crs != crs:
        logs = logs.to_crs(crs)
    logs = logs.loc[logs.geometry.notna() & ~logs.geometry.is_empty]
    points = logs.geometry.representative_point()
    coords = np.column_stack((points.x.to_numpy(), points.y.to_numpy()))
    left, bottom, right, top = bounds
    x_centers = np.arange(left + 15.0, right - 15.0 + 1e-9, 10.0)
    y_centers = np.arange(bottom + 15.0, top - 15.0 + 1e-9, 10.0)
    if len(coords) == 0 or len(x_centers) == 0 or len(y_centers) == 0:
        return ((left + right) / 2, (bottom + top) / 2, 0)

    best = None
    for cy in y_centers:
        row_x = np.sort(coords[np.abs(coords[:, 1] - cy) <= 15.0, 0])
        if len(row_x) == 0:
            continue
        counts = np.searchsorted(row_x, x_centers + 15.0, side="right") - np.searchsorted(
            row_x, x_centers - 15.0, side="left"
        )
        max_count = int(counts.max())
        for cx in x_centers[counts == max_count]:
            center_dist = (cx - (left + right) / 2) ** 2 + (cy - (bottom + top) / 2) ** 2
            candidate = (max_count, -center_dist, float(cx), float(cy))
            if best is None or candidate > best:
                best = candidate
    if best is None:
        return ((left + right) / 2, (bottom + top) / 2, 0)
    return best[2], best[3], best[0]


def _count_candidates(vector_path: Path, crs, cx: float, cy: float) -> int:
    logs = gpd.read_file(vector_path)
    if logs.crs is not None and crs is not None and logs.crs != crs:
        logs = logs.to_crs(crs)
    points = logs.loc[logs.geometry.notna() & ~logs.geometry.is_empty].geometry.representative_point()
    return int(((points.x - cx).abs() <= 15.0).mul((points.y - cy).abs() <= 15.0).sum())


def _read_detail(dataset: rasterio.io.DatasetReader, cx: float, cy: float) -> np.ndarray:
    """Read an exact 30 m square in native sampling, without loading the full image."""
    left, right = cx - 15.0, cx + 15.0
    bottom, top = cy - 15.0, cy + 15.0
    transform = dataset.transform
    if abs(transform.b) > 1e-8 or abs(transform.d) > 1e-8:
        raise ValueError(f"Rotated raster is not supported by this figure script: {dataset.name}")
    window = Window(
        (left - dataset.bounds.left) / dataset.res[0],
        (dataset.bounds.top - top) / dataset.res[1],
        30.0 / dataset.res[0],
        30.0 / dataset.res[1],
    )
    out_w = max(1, round(30.0 / dataset.res[0]))
    out_h = max(1, round(30.0 / dataset.res[1]))
    bands = dataset.read(
        indexes=(1, 2, 3),
        window=window,
        out_shape=(3, out_h, out_w),
        resampling=Resampling.average,
    )
    return _rgb_with_alpha(np.moveaxis(bands, 0, -1))


def _draw_scale_bar(ax, x0: float, y0: float, length: float, label: str, fontsize: float = 14.0):
    line, = ax.plot([x0, x0 + length], [y0, y0], color="#243746", lw=2.2, solid_capstyle="butt", zorder=8)
    line.set_path_effects([Stroke(linewidth=4.2, foreground="white"), Normal()])
    txt = ax.text(
        x0 + length / 2,
        y0,
        label,
        ha="center",
        va="bottom",
        fontsize=fontsize,
        fontweight="semibold",
        color="#243746",
        zorder=9,
    )
    txt.set_path_effects([Stroke(linewidth=3.5, foreground="white"), Normal()])


def _overview_scale_length(width_m: float) -> float:
    options = (10, 25, 50, 100, 200, 500)
    allowed = [value for value in options if value <= width_m * 0.28]
    return float(allowed[-1] if allowed else max(1, round(width_m / 5)))


def _draw_square_locator(ax, center_x: float, center_y: float, map_extent, size_m: float, fig) -> None:
    """Draw a square screen-space locator centered on the mapped detail."""
    x_min, x_max, y_min, y_max = map_extent
    position = ax.get_position()
    axis_width_in = position.width * fig.get_figwidth()
    axis_height_in = position.height * fig.get_figheight()
    map_width_m = x_max - x_min
    map_height_m = y_max - y_min

    # Use the geometric mean of the stretched x/y scales to retain the locator
    # area while keeping its displayed shape square in the overview frame.
    pixels_per_m_x = axis_width_in / map_width_m
    pixels_per_m_y = axis_height_in / map_height_m
    side_in = size_m * math.sqrt(pixels_per_m_x * pixels_per_m_y)
    width_fraction = side_in / axis_width_in
    height_fraction = side_in / axis_height_in
    center_fraction_x = (center_x - x_min) / map_width_m
    center_fraction_y = (center_y - y_min) / map_height_m

    for linewidth, color in ((2.8, "white"), (1.8, "#d62728")):
        ax.add_patch(
            Rectangle(
                (center_fraction_x - width_fraction / 2, center_fraction_y - height_fraction / 2),
                width_fraction,
                height_fraction,
                transform=ax.transAxes,
                fill=False,
                edgecolor=color,
                linewidth=linewidth,
                zorder=6,
            )
        )


def build_figure(data_root: Path, output_prefix: Path, dpi: int) -> tuple[Path, Path, Path]:
    input_root = data_root / "01_inputs"
    pipeline_root = data_root / "02_pipeline"
    output_prefix.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    # Five rows pair a wide full-site overview with a square detail at the
    # same height, matching the requested study-area plate layout.
    fig = plt.figure(figsize=(10.0, 7.6), facecolor="white")
    outer = fig.add_gridspec(
        5,
        2,
        left=0.035,
        right=0.965,
        bottom=0.025,
        top=0.975,
        # Keep the right detail frame square and the same height as its row;
        # the wider page gives the full-site overview more horizontal room.
        width_ratios=(5.55, 1.0),
        height_ratios=(1, 1, 1, 1, 1),
        wspace=0.025,
        hspace=0.055,
    )

    for index, (site_label, case_name, image_relative, fixed_center) in enumerate(SITES):
        map_ax = fig.add_subplot(outer[index, 0])
        detail_ax = fig.add_subplot(outer[index, 1])
        detail_letter = chr(65 + index)
        image_path = input_root / image_relative
        vector_dirs = [
            pipeline_root / case_name / "CNN" / "junction_v4_resume",
            pipeline_root / case_name / "CNN" / "junction_v4",
        ]
        vector_path = next((folder / "logs_merged_straightened.shp" for folder in vector_dirs if (folder / "logs_merged_straightened.shp").exists()), None)
        if vector_path is None:
            raise FileNotFoundError(f"No final CNN polygon layer found for {site_label} under {pipeline_root / case_name}")
        if not image_path.exists():
            raise FileNotFoundError(image_path)

        with rasterio.open(image_path) as dataset:
            if dataset.count < 3:
                raise ValueError(f"Expected at least three display bands: {image_path}")
            overview = _rgb_with_alpha(_read_overview(dataset))
            if fixed_center is None:
                cx, cy, local_count = _select_detail_center(vector_path, dataset.bounds, dataset.crs)
            else:
                cx, cy = fixed_center
                local_count = _count_candidates(vector_path, dataset.crs, cx, cy)
            detail = _read_detail(dataset, cx, cy)
            left, bottom, right, top = dataset.bounds

            # Rotate any north-south footprint into the landscape overview.
            rotated = (top - bottom) > (right - left)
            if rotated:
                overview = np.rot90(overview, 1)
                detail = np.rot90(detail, 1)
                display_width, display_height = top - bottom, right - left
                map_extent = (0.0, display_width, 0.0, display_height)
                crop_x, crop_y = top - cy, cx - left
            else:
                display_width, display_height = right - left, top - bottom
                map_extent = (left, right, bottom, top)
                crop_x, crop_y = cx, cy

            map_ax.imshow(overview, extent=map_extent, origin="upper", interpolation="antialiased", aspect="auto", zorder=1)
            map_ax.set_xlim(map_extent[0], map_extent[1])
            map_ax.set_ylim(map_extent[2], map_extent[3])
            map_ax.set_aspect("auto")
            map_ax.set_axis_off()
            map_ax.text(
                0.02,
                0.97,
                f"({chr(97 + index)})",
                transform=map_ax.transAxes,
                ha="left",
                va="top",
                fontsize=14,
                fontweight="semibold",
                color="#233a4a",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.5},
                zorder=12,
            )

            _draw_square_locator(map_ax, crop_x + 15.0, crop_y + 15.0, map_extent, 30.0, fig)

            scale_len = _overview_scale_length(display_width)
            scale_x = map_extent[0] + display_width * (0.68 if rotated else 0.04)
            scale_y = map_extent[2] + display_height * 0.06
            _draw_scale_bar(map_ax, scale_x, scale_y, scale_len, f"{int(scale_len)} m")

            detail_ax.imshow(
                detail,
                extent=(cx - 15, cx + 15, cy - 15, cy + 15),
                origin="upper",
                interpolation="antialiased",
                aspect="auto",
            )
            detail_ax.set_xlim(cx - 15, cx + 15)
            detail_ax.set_ylim(cy - 15, cy + 15)
            detail_ax.set_aspect("auto")
            detail_ax.set_axis_off()
            detail_ax.text(
                0.025,
                0.97,
                detail_letter,
                transform=detail_ax.transAxes,
                ha="left",
                va="top",
                fontsize=12,
                fontweight="semibold",
                color="#233a4a",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.86, "pad": 1.5},
                zorder=12,
            )
            detail_ax.add_patch(
                Rectangle(
                    (cx - 15.0, cy - 15.0),
                    30.0,
                    30.0,
                    fill=False,
                    edgecolor="#526b79",
                    linewidth=0.65,
                    zorder=10,
                )
            )
            _draw_scale_bar(detail_ax, cx - 13.0, cy - 12.6, 10.0, "10 m", fontsize=14.0)

            for panel_ax in (map_ax, detail_ax):
                panel_ax.add_patch(
                    Rectangle(
                        (0, 0),
                        1,
                        1,
                        transform=panel_ax.transAxes,
                        fill=False,
                        edgecolor="#243746",
                        linewidth=0.7,
                        zorder=14,
                        clip_on=False,
                    )
                )

            print(f"{site_label}: subset center=({cx:.2f}, {cy:.2f}), CNN polygons in 30 m window={local_count}")

    png_path = output_prefix.with_suffix(".png")
    pdf_path = output_prefix.with_suffix(".pdf")
    svg_path = output_prefix.with_suffix(".svg")
    fig.savefig(png_path, dpi=dpi, facecolor="white", metadata={"Software": "DeadwoodAI study-area figure"})
    fig.savefig(pdf_path, facecolor="white", metadata={"Title": "UAS study sites and 30 m image details"})
    fig.savefig(svg_path, facecolor="white", metadata={"Title": "UAS study sites and 30 m image details"})
    plt.close(fig)
    return png_path, pdf_path, svg_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True, help="Harmonized_Deadwood_Study directory")
    parser.add_argument("--output-prefix", type=Path, required=True, help="Output filename prefix (no extension)")
    parser.add_argument("--dpi", type=int, default=600, help="Raster export resolution (default: 600 dpi)")
    args = parser.parse_args()
    paths = build_figure(args.data_root, args.output_prefix, args.dpi)
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()

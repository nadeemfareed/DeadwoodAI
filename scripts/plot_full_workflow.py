"""Draw the study's SAM-to-output workflow. Requires matplotlib."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.hashsalt"] = "deadwoodai-full-workflow"

    stages = [
        ("RGB orthomosaic", "Georeference · enhance · tile"),
        ("SAM segmentation", "Class-agnostic masks · vectorize"),
        ("GIS candidate selection", "Screen log-shaped polygons"),
        ("Merge and centerlines", "Exact boundaries · unsmoothed lines"),
        ("Initial region growth", "Grow from lines within polygons"),
        ("Section screening", "Area · dimensions · shape · line coverage"),
        ("RGB feature scoring", "RGB · chroma · ExG · VARI · NGBDI · brightness"),
        ("Guided region growth", "Connected pixels within each section"),
        ("Training labels", "Wood · background · ignore · shape option"),
        ("RGB U-Net training", "Image patches + refined labels · 20 epochs"),
        ("Full-image inference", "Overlapping tiles · cosine blending"),
        ("Wood score raster", "Retain complete raw scores · optional classes"),
        ("Raw vectorization", "Threshold scores · preserve pixel edges"),
        ("GIS candidate review", "Optional geometry checks · centerlines"),
        ("Spatial products", "Polygons · centerlines · summaries"),
    ]
    colors = ["#31718c", "#287968", "#ad691d", "#526b93"]
    phases = ["SAM and GIS", "Label refinement", "Training and inference", "GIS products"]
    phase_for = [0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    # Five rows, with alternating direction to keep the arrows short.
    positions = []
    for row in range(5):
        columns = range(3) if row % 2 == 0 else range(2, -1, -1)
        positions.extend((col, row) for col in columns)

    # Use the full canvas so text sizes and spacing stay consistent on export.
    fig = plt.figure(figsize=(16.4, 8.2), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="white")
    ax.set(xlim=(0, 16.4), ylim=(0, 8.2))
    ax.axis("off")

    xs = [1.98, 6.78, 11.58]
    ys = [6.70, 5.06, 3.42, 1.78, .14]
    width, height = 4.48, 1.30
    detail_font = FontProperties(size=12)
    renderer = FigureCanvasAgg(fig).get_renderer()

    def wrap_detail(text: str) -> str:
        # Measure in display pixels to keep captions inside the box at 12 pt.
        max_width = (width - .34) * fig.dpi
        lines = [""]
        for word in text.split():
            candidate = f"{lines[-1]} {word}".strip()
            size, _, _ = renderer.get_text_width_height_descent(candidate, detail_font, False)
            if lines[-1] and size > max_width:
                lines.append(word)
            else:
                lines[-1] = candidate
        return "\n".join(lines)

    for i, ((title, detail), (col, row)) in enumerate(zip(stages, positions)):
        x, y, color = xs[col], ys[row], colors[phase_for[i]]
        box = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.02,rounding_size=0.09",
                             linewidth=1.2, edgecolor="#aabac2", facecolor="white", zorder=2)
        ax.add_patch(box)
        ax.plot([x+.12, x+width-.12], [y+height-.08]*2, color=color, lw=2.7,
                solid_capstyle="round", zorder=3)
        ax.text(x+.17, y+.94, f"{i+1:02d}  {title}", fontsize=15, weight="bold",
                color="#203747", va="center", zorder=4)
        ax.text(x+.17, y+.40, wrap_detail(detail), fontproperties=detail_font, color="black",
                va="center", linespacing=1.08, zorder=4)

    for (col, row), (next_col, next_row) in zip(positions, positions[1:]):
        x, y = xs[col], ys[row]
        nx, ny = xs[next_col], ys[next_row]
        if row == next_row:
            start = (x+width+.025, y+height/2) if next_col > col else (x-.025, y+height/2)
            end = (nx-.025, ny+height/2) if next_col > col else (nx+width+.025, ny+height/2)
        else:
            start, end = (x+width/2, y-.025), (nx+width/2, ny+height+.025)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=10,
                                    linewidth=2, capstyle="round", joinstyle="round",
                                    shrinkA=0, shrinkB=0, color="#536b79", zorder=1))

    # Phase labels sit beside the rows they cover.
    phase_rows = [(0, 0), (1, 2), (3, 3), (4, 4)]
    for name, color, (first, last) in zip(phases, colors, phase_rows):
        top, bottom = ys[first]+height, ys[last]
        ax.plot([.13, .13], [bottom, top], lw=3.2, color=color, solid_capstyle="round")
        words = name.replace(" and ", " and\n").replace("Label refinement", "Label\nrefinement")
        ax.text(.31, (top+bottom)/2, words, fontsize=12, weight="bold", color=color,
                va="center", linespacing=1.05)
    for extension in ("png", "pdf", "svg"):
        path = args.output_dir / f"deadwoodai_full_workflow.{extension}"
        metadata = {"Date": None} if extension == "svg" else (
            {"CreationDate": None, "ModDate": None} if extension == "pdf" else None
        )
        fig.savefig(path, dpi=200, metadata=metadata, facecolor=fig.get_facecolor(),
                    bbox_inches="tight", pad_inches=.15)
        if extension == "svg":
            # Matplotlib writes spaces at the ends of multiline path attributes.
            content = path.read_text(encoding="utf-8")
            path.write_text("\n".join(line.rstrip() for line in content.splitlines()) + "\n",
                            encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Draw the study's SAM-to-output workflow. Requires matplotlib."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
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

    fig, ax = plt.subplots(figsize=(17, 10.8))
    fig.patch.set_facecolor("#f7f9fa")
    ax.set(xlim=(0, 17), ylim=(0, 10.8))
    ax.axis("off")
    ax.text(.5, 10.35, "DeadwoodAI workflow", fontsize=24, weight="bold", color="#203747")
    ax.text(.5, 9.94, "Study workflow from SAM candidates to spatial products", fontsize=12,
            color="#526674")

    xs = [3.05, 7.72, 12.39]
    ys = [8.35, 6.57, 4.79, 3.01, 1.23]
    width, height = 4.12, 1.14
    for i, ((title, detail), (col, row)) in enumerate(zip(stages, positions)):
        x, y, color = xs[col], ys[row], colors[phase_for[i]]
        box = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.035,rounding_size=0.10",
                             linewidth=1.2, edgecolor="#b5c3ca", facecolor="white", zorder=2)
        ax.add_patch(box)
        ax.plot([x+.12, x+width-.12], [y+height-.08]*2, color=color, lw=3,
                solid_capstyle="round", zorder=3)
        ax.text(x+.19, y+.71, f"{i+1:02d}  {title}", fontsize=13.2, weight="bold",
                color="#203747", va="center", zorder=4)
        ax.text(x+.19, y+.30, detail, fontsize=8.9, color="#405665", va="center", zorder=4)

    for (col, row), (next_col, next_row) in zip(positions, positions[1:]):
        x, y = xs[col], ys[row]
        nx, ny = xs[next_col], ys[next_row]
        if row == next_row:
            start = (x+width+.04, y+height/2) if next_col > col else (x-.04, y+height/2)
            end = (nx-.04, ny+height/2) if next_col > col else (nx+width+.04, ny+height/2)
        else:
            start, end = (x+width/2, y-.04), (nx+width/2, ny+height+.04)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=15,
                                    linewidth=1.5, color="#627887", zorder=1))

    # Phase labels sit beside the rows they cover.
    phase_rows = [(0, 0), (1, 2), (3, 3), (4, 4)]
    for name, color, (first, last) in zip(phases, colors, phase_rows):
        top, bottom = ys[first]+height, ys[last]
        ax.plot([.57, .57], [bottom, top], lw=3.5, color=color, solid_capstyle="round")
        words = name.replace(" and ", " and\n").replace("Label refinement", "Label\nrefinement")
        ax.text(.79, (top+bottom)/2, words, fontsize=12, weight="bold", color=color,
                va="center", linespacing=1.2)
    ax.text(.5, .48, "Scores and labels are provisional. GIS filtering is optional; retain raw scores for review.",
            fontsize=10.5, color="#526674")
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

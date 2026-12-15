"""Draw the study's SAM-to-output workflow. Requires matplotlib."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["svg.hashsalt"] = "deadwoodai-full-workflow"

    # One figure covers the study configuration. Details and equations are in the methods.
    stages = [
        ("UAS orthomosaic", "Georeferenced RGB"),
        ("Radiometric enhancement", "Percentile stretch · gamma · CLAHE"),
        ("Overlapping tiles", "Spatial partitioning"),
        ("SAM segmentation", "ViT-H · automatic masks"),
        ("Mask filtering", "Predicted IoU · stability · NMS"),
        ("Polygonization", "Geospatial mask vectors"),
        ("GIS candidate selection", "Area · length · width · elongation · compactness"),
        ("Polygon merging", "Exact polygon union"),
        ("Centerline extraction", "Medial axis"),
        ("Initial region growing", "Seeded growth · robust distance"),
        ("Section screening", "Area · dimensions · shape · coverage"),
        ("RGB feature extraction", "RGB · r,g chromaticity · ExG · VARI · NGBDI · brightness"),
        ("Proxy scoring", "Balanced logistic regression · spatial folds"),
        ("Guided region growing", "Seeded 4-connected growth"),
        ("Pseudo-label encoding", "Wood · background · unknown · optional shape pass"),
        ("U-Net training", "RGB · GCE · AdamW"),
        ("Blended inference", "Tiling · softmax · cosine weights"),
        ("Raw wood scores", "Float32 GeoTIFF · optional classes"),
        ("Raw vectorization", "Thresholding · 8-connectivity"),
        ("GIS refinement", "Junction splitting · shape screening"),
        ("Spatial products", "Polygons · centerlines · metrics"),
    ]
    colors = ["#31718c", "#287968", "#ad691d", "#526b93"]
    phase_for = [0]*6 + [1]*9 + [2]*3 + [3]*3
    positions = [(col, row) for row in range(7)
                 for col in (range(3) if row % 2 == 0 else range(2, -1, -1))]

    # Match the manuscript's approximately 7.2-inch figure width and 11-point type.
    fig = plt.figure(figsize=(7.2, 9.46), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], facecolor="white")
    ax.set(xlim=(0, 7.2), ylim=(0, 9.46))
    ax.axis("off")
    xs = [.08, 2.51, 4.94]
    width, height, row_gap = 2.18, 1.14, .22
    ys = [.08 + (6-row)*(height+row_gap) for row in range(7)]
    available = {font.name for font in fontManager.ttflist}
    family = "Palatino Linotype" if "Palatino Linotype" in available else "DejaVu Serif"
    heading_font = FontProperties(family=family, size=11, weight="bold")
    detail_font = FontProperties(family=family, size=11)
    renderer = FigureCanvasAgg(fig).get_renderer()

    def wrap(text: str, font: FontProperties) -> str:
        max_width = (width - .22) * fig.dpi
        lines = [""]
        for word in text.split():
            candidate = f"{lines[-1]} {word}".strip()
            size, _, _ = renderer.get_text_width_height_descent(candidate, font, False)
            if lines[-1] and size > max_width:
                lines.append(word)
            else:
                lines[-1] = candidate
        return "\n".join(line.strip(" ·") for line in lines)

    def text_height(artist) -> float:
        return artist.get_window_extent(renderer).height / fig.dpi

    for i, ((title, detail), (col, row)) in enumerate(zip(stages, positions)):
        x, y, color = xs[col], ys[row], colors[phase_for[i]]
        box = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.008,rounding_size=0.045",
                             linewidth=0.85, edgecolor="#aabac2", facecolor="white", zorder=2)
        ax.add_patch(box)
        ax.plot([x+.07, x+width-.07], [y+height-.055]*2, color=color, lw=1.8,
                solid_capstyle="round", zorder=3)
        heading = ax.text(x+.11, 0, wrap(f"{i+1:02d}  {title}", heading_font),
                          fontproperties=heading_font, color="#203747", va="top",
                          linespacing=1.03, zorder=4)
        caption = ax.text(x+.11, 0, wrap(detail, detail_font), fontproperties=detail_font,
                          color="black", va="top", linespacing=1.03, zorder=4)
        heading_h, caption_h = text_height(heading), text_height(caption)
        gap = .035
        content_h = heading_h + gap + caption_h
        if content_h > height - .17:
            raise ValueError(f"Text exceeds box {i+1}: {content_h:.2f} inches")
        top = y + height - .13
        heading.set_position((x+.11, top))
        caption.set_position((x+.11, top-heading_h-gap))

    for (col, row), (next_col, next_row) in zip(positions, positions[1:]):
        x, y = xs[col], ys[row]
        nx, ny = xs[next_col], ys[next_row]
        if row == next_row:
            start = (x+width+.012, y+height/2) if next_col > col else (x-.012, y+height/2)
            end = (nx-.012, ny+height/2) if next_col > col else (nx+width+.012, ny+height/2)
        else:
            start, end = (x+width/2, y-.012), (nx+width/2, ny+height+.012)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=7.5,
                                    linewidth=1.25, capstyle="round", joinstyle="round",
                                    shrinkA=0, shrinkB=0, color="#536b79", zorder=1))
    for extension in ("png", "pdf", "svg"):
        path = args.output_dir / f"deadwoodai_full_workflow.{extension}"
        metadata = {"Date": None} if extension == "svg" else (
            {"CreationDate": None, "ModDate": None} if extension == "pdf" else None
        )
        fig.savefig(path, dpi=300, metadata=metadata, facecolor=fig.get_facecolor())
        if extension == "svg":
            # Matplotlib writes spaces at the ends of multiline path attributes.
            content = path.read_text(encoding="utf-8")
            path.write_text("\n".join(line.rstrip() for line in content.splitlines()) + "\n",
                            encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    main()

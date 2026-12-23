"""Render the study's RGB pseudo-label comparison workflow."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def main():
    out = Path(__file__).resolve().parents[1] / "docs/images/rgb_label_refinement_workflow.png"
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.set(xlim=(0, 14), ylim=(0, 7))
    ax.axis("off")

    def box(x, y, w, h, text, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                   facecolor=color, edgecolor="#254458", linewidth=1.2))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=10, color="#183345")

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                     mutation_scale=12, linewidth=1.2, color="#486678"))

    ax.text(.3, 6.65, "Study workflow for comparing U-Net training labels", fontsize=17, weight="bold")
    for x, text in ((.3, "Selected SAM\npolygons"), (3.1, "Exact merge and\ncenterlines"),
                    (5.9, "Constrained growth\nand section screening")):
        box(x, 5.35, 2.4, .85, text, "#dcebf1")
    arrow(2.7, 5.78, 3.1, 5.78)
    arrow(5.5, 5.78, 5.9, 5.78)
    box(9.1, 5.35, 4.3, .85, "Section labels\nInitial training version", "#d4e9d9")
    arrow(8.3, 5.78, 9.1, 5.78)
    box(5.9, 3.95, 2.4, .85, "RGB and index\nscore + growth", "#dcebf1")
    arrow(7.1, 5.35, 7.1, 4.8)
    box(9.1, 3.95, 4.3, .85, "Distribution-refined labels\nSecond training version", "#d4e9d9")
    arrow(8.3, 4.38, 9.1, 4.38)
    box(5.9, 2.55, 2.4, .85, "Additional shape\nscreening", "#dcebf1")
    arrow(7.1, 3.95, 7.1, 3.4)
    box(9.1, 2.55, 4.3, .85, "Strict shape-pass labels\nThird training version", "#d4e9d9")
    arrow(8.3, 2.98, 9.1, 2.98)
    box(.3, 1.1, 4.7, 1.1, "Train one RGB U-Net per version\nPredict overlapping tiles and blend", "#f7e4c3")
    box(5.9, 1.1, 3.0, 1.1, "Three raw wood\nscore rasters", "#f7e4c3")
    box(9.6, 1.1, 3.8, 1.1, "Compare matched windows\nCoverage and local continuity", "#f7e4c3")
    arrow(5, 1.65, 5.9, 1.65)
    arrow(8.9, 1.65, 9.6, 1.65)
    ax.text(.3, .52, "Each label version feeds the training step. Local links are review hypotheses and do not add wood pixels.",
            fontsize=10, color="#486678")
    fig.savefig(out, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

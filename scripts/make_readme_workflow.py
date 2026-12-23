"""Build the static portrait workflow graphic used in the README."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "images"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#20384A"
MUTED = "#536B7B"
EDGE = "#CCD9E2"
BLUE = "#2D82B5"   # SAM
ORANGE = "#D38522" # CNN
GREEN = "#2F8D73"  # GIS
PALE = "#F7FAFC"

fig = plt.figure(figsize=(6.4, 8.2), dpi=250, facecolor="white")
ax = fig.add_axes([0.035, 0.015, 0.93, 0.97])
ax.set_xlim(0, 10)
ax.set_ylim(0, 12)
ax.set_aspect("auto")
ax.axis("off")


def card(cx, cy, w, h, step, title, subtitle, color, title_size=14.5, sub_size=10.2):
    x, y = cx - w / 2, cy - h / 2
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.16",
        facecolor="white", edgecolor=EDGE, linewidth=1.5, zorder=2,
    ))
    ax.plot([x + 0.12, x + w - 0.12], [y + h - 0.025, y + h - 0.025],
            color=color, linewidth=4.0, solid_capstyle="round", zorder=3)
    ax.add_patch(Circle((x + 0.34, cy), 0.19, facecolor=color, edgecolor="none", zorder=4))
    ax.text(x + 0.34, cy - 0.005, str(step), color="white", ha="center", va="center",
            fontsize=10.0, fontweight="bold", zorder=5)
    tx = x + 0.67
    ax.text(tx, cy + 0.13, title, color=INK, ha="left", va="center",
            fontsize=title_size, fontweight="bold", zorder=4)
    ax.text(tx, cy - 0.20, subtitle, color=MUTED, ha="left", va="center",
            fontsize=sub_size, zorder=4)
    return x, y, x + w, y + h


def arrow(start, end, color=MUTED, lw=1.9, mutation=18, z=1):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=mutation,
        linewidth=lw, color=color, shrinkA=0, shrinkB=1.5, zorder=z,
    ))


ax.text(5, 11.79, "DeadwoodAI workflow", ha="center", va="center",
        fontsize=19, fontweight="bold", color=INK)
ax.plot([0.8, 9.2], [11.565, 11.565], color=EDGE, linewidth=1.2)

card(5, 11.085, 5.8, 0.98, "1", "UAS orthomosaic", "Georeferenced image", "#6C8798")
card(5, 9.84, 5.8, 0.98, "2", "SAM segmentation", "Candidate object masks", BLUE)
card(5, 8.595, 5.8, 0.98, "3", "GIS log selection", "Selected polygons become pseudo-labels", GREEN,
     title_size=14.0, sub_size=9.5)

# Two inputs to CNN training: image chips and SAM-derived pixel labels.
card(2.65, 7.035, 3.7, 1.02, "4a", "Image tiles", "From the orthomosaic", ORANGE,
     title_size=12.5, sub_size=9.3)
card(7.35, 7.035, 3.7, 1.02, "4b", "Pixel labels", "From selected SAM polygons", ORANGE,
     title_size=12.5, sub_size=9.3)

card(5, 5.79, 6.6, 0.98, "5", "Training pairs", "Image tiles + sparse pixel labels", ORANGE)
card(5, 4.5375, 5.8, 0.98, "6", "Train U-Net", "Pixel-wise wood segmentation", ORANGE)
card(5, 3.285, 5.8, 0.98, "7", "Full-image inference", "Tiled prediction → wood-probability raster", ORANGE,
     title_size=14.0, sub_size=9.3)
card(5, 2.0325, 5.8, 0.98, "8", "Vectorize and refine", "SAM + CNN candidates → GIS geometry cleanup", GREEN,
     title_size=13.7, sub_size=9.4)
card(5, 0.78, 5.8, 0.98, "9", "Deadwood products", "Polygons · centerlines · CWD summaries", GREEN,
     title_size=14.0, sub_size=9.4)

# Main vertical pipeline.
arrow((5, 10.595), (5, 10.33))
arrow((5, 9.35), (5, 9.085))
arrow((5, 5.30), (5, 5.0275))
arrow((5, 4.0475), (5, 3.775))
arrow((5, 2.795), (5, 2.5225))
arrow((5, 1.5425), (5, 1.27))

# Route the source image around the left side to image-tile creation.
ax.plot([2.1, 0.55, 0.55], [11.085, 11.085, 7.035],
        color=MUTED, linewidth=1.75, solid_capstyle="round", zorder=1)
arrow((0.55, 7.035), (0.80, 7.035), lw=1.75, mutation=17)

# Selected SAM polygons produce labels; both branches form training pairs.
arrow((7.35, 8.105), (7.35, 7.545))
arrow((2.65, 6.525), (3.75, 6.28), lw=1.75, mutation=17)
arrow((7.35, 6.525), (6.25, 6.28), lw=1.75, mutation=17)

ax.text(5, 0.12,
        "SAM-derived labels are pseudo-labels; assess accuracy with independent references.",
        ha="center", va="center", fontsize=8.1, color=MUTED)

fig.savefig(OUT / "deadwoodai_workflow.png", dpi=250, facecolor="white", bbox_inches="tight", pad_inches=0.08)
plt.close(fig)

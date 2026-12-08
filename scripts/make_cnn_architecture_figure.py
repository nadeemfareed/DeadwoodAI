"""Create the manuscript figure for the implemented DeadwoodAI U-Net."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


INK = "#18364B"
SLATE = "#536C7E"
BLUE = "#287EAA"
BLUE_PALE = "#EAF3F8"
TEAL = "#2F8974"
TEAL_PALE = "#EAF4F1"
AMBER = "#C47B20"
AMBER_PALE = "#FBF2E5"
GREY = "#6B7780"
GREY_PALE = "#F1F3F4"
RULE = "#CCD7DE"
WHITE = "#FFFFFF"


def rounded_box(ax, x, y, w, h, *, face=WHITE, edge=RULE, lw=1.0,
                radius=0.12, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.025,rounding_size={radius}",
        facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, start, end, *, color=SLATE, lw=1.4, scale=11,
          style="-|>", zorder=4, connectionstyle="arc3"):
    patch = FancyArrowPatch(
        start, end, arrowstyle=style, mutation_scale=scale,
        linewidth=lw, color=color, shrinkA=0, shrinkB=0,
        connectionstyle=connectionstyle, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def block(ax, x, y, w, h, title, detail, *, color, fill,
          title_size=7.2, detail_size=6.8):
    rounded_box(ax, x, y, w, h, face=fill, edge=color, lw=1.05, radius=0.10)
    ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
            color=INK, fontsize=title_size, fontweight="bold", zorder=5)
    ax.text(x + w / 2, y + h * 0.31, detail, ha="center", va="center",
            color=SLATE, fontsize=detail_size, linespacing=1.08, zorder=5)


def labeled_box(ax, x, y, w, h, title, detail, *, color, fill=WHITE,
                title_size=8.0, detail_size=7.1, align="left"):
    rounded_box(ax, x, y, w, h, face=fill, edge=RULE, lw=0.95, radius=0.10)
    ax.plot([x + 0.04, x + w - 0.04], [y + h - 0.045, y + h - 0.045],
            color=color, lw=2.2, solid_capstyle="round", zorder=3)
    tx = x + 0.14 if align == "left" else x + w / 2
    ha = "left" if align == "left" else "center"
    ax.text(tx, y + h * 0.68, title, ha=ha, va="center", color=INK,
            fontsize=title_size, fontweight="bold", zorder=5)
    ax.text(tx, y + h * 0.30, detail, ha=ha, va="center", color=SLATE,
            fontsize=detail_size, linespacing=1.08, zorder=5)


def feature_map(ax, cx, cy, w, h, *, color, fill, layers=4):
    """Draw a compact stack of feature maps, with the front map in focus."""
    dx, dy = 0.11, 0.075
    for i in range(layers - 1, -1, -1):
        x = cx - w / 2 + i * dx
        y = cy - h / 2 + i * dy
        face = fill if i == 0 else WHITE
        alpha = 1.0 if i == 0 else 0.72
        ax.add_patch(Polygon(
            [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
            closed=True, facecolor=face, edgecolor=color, linewidth=0.85,
            alpha=alpha, zorder=3 + i,
        ))
    # A few fine lines read as feature planes without implying added layers.
    for frac in (0.33, 0.66):
        ax.plot([cx - w / 2 + 0.04, cx + w / 2 - 0.04],
                [cy - h / 2 + h * frac] * 2, color=color,
                lw=0.42, alpha=0.46, zorder=8)


def op_box(ax, cx, cy, w, h, title, detail, *, color, fill):
    x, y = cx - w / 2, cy - h / 2
    rounded_box(ax, x, y, w, h, face=fill, edge=color, lw=1.0,
                radius=0.09, zorder=3)
    ax.text(cx, cy + 0.10, title, ha="center", va="center", color=INK,
            fontsize=6.0, fontweight="bold", zorder=5)
    ax.text(cx, cy - 0.12, detail, ha="center", va="center", color=SLATE,
            fontsize=5.5, linespacing=1.0, zorder=5)


def build_figure():
    # Full-width manuscript figure. U-Net stages use feature-map stacks and
    # skip paths; the label mask connects only to the supervised loss.
    fig = plt.figure(figsize=(7.45, 5.75), facecolor=WHITE)
    ax = fig.add_axes([0.018, 0.025, 0.964, 0.95])
    ax.set_xlim(0, 17.3)
    # Crop unused space below the inference row for a tighter manuscript plate.
    ax.set_ylim(1.0, 13.2)
    ax.set_aspect("auto")
    ax.axis("off")

    ax.text(0.25, 12.80, "(a)  U-Net architecture for pixel-wise wood segmentation",
            color=INK, fontsize=9.2, fontweight="bold", va="center")
    ax.plot([0.25, 17.05], [12.55, 12.55], color=RULE, lw=0.9)

    # U-shaped feature hierarchy. Front-face area decreases with resolution;
    # channel depth increases toward the bottleneck and reverses in the decoder.
    stage_specs = [
        ("E1", "128 × 128", "16 ch", 2.45, 9.85, 1.08, 0.64, BLUE, BLUE_PALE),
        ("E2", "64 × 64", "32 ch", 4.25, 9.00, 0.88, 0.78, BLUE, BLUE_PALE),
        ("E3", "32 × 32", "64 ch", 6.05, 8.15, 0.70, 0.92, BLUE, BLUE_PALE),
        ("Bottleneck", "16 × 16", "128 ch", 7.85, 7.55, 0.55, 1.08, AMBER, AMBER_PALE),
        ("D3", "32 × 32", "64 ch", 9.65, 8.15, 0.70, 0.92, TEAL, TEAL_PALE),
        ("D2", "64 × 64", "32 ch", 11.45, 9.00, 0.88, 0.78, TEAL, TEAL_PALE),
        ("D1", "128 × 128", "16 ch", 13.25, 9.85, 1.08, 0.64, TEAL, TEAL_PALE),
    ]

    # Three horizontal skip routes connect matching encoder/decoder scales.
    for source_i, target_i, route_y in [(0, 6, 11.65), (1, 5, 11.30), (2, 4, 10.95)]:
        src, dst = stage_specs[source_i], stage_specs[target_i]
        sx, sy, sh = src[3], src[4], src[6]
        tx, ty, th = dst[3], dst[4], dst[6]
        src_top = sy + sh / 2 + 0.10
        dst_top = ty + th / 2 + 0.10
        ax.plot([sx, sx, tx, tx], [src_top, route_y, route_y, dst_top + 0.08],
                color=TEAL, lw=0.95, linestyle=(0, (3.0, 2.0)), zorder=1)
        arrow(ax, (tx, dst_top + 0.08), (tx, dst_top - 0.015), color=TEAL,
              lw=0.95, scale=8, zorder=1)
    ax.text(7.85, 11.95, "skip concatenations", ha="center", va="center",
            color=TEAL, fontsize=5.7, fontweight="bold")

    # Three-band tile and network feature maps.
    feature_map(ax, 0.85, 9.85, 1.12, 0.78, color=SLATE,
                fill="#F1F5F6", layers=3)
    ax.text(0.85, 9.22, "Input tile\n3 bands\n128 × 128", ha="center",
            va="top", color=INK, fontsize=6.0, linespacing=1.05)
    for name, resolution, channels, cx, cy, w, h, color, fill in stage_specs:
        feature_map(ax, cx, cy, w, h, color=color, fill=fill)
        ax.text(cx, cy - h / 2 - 0.17, name, ha="center", va="top",
                color=INK, fontsize=6.1, fontweight="bold")
        ax.text(cx, cy - h / 2 - 0.37, f"{resolution} · {channels}",
                ha="center", va="top", color=SLATE, fontsize=5.35)

    # Encoder, bottleneck, decoder feature flow.
    arrow(ax, (1.47, 9.85), (1.87, 9.85), scale=10, lw=1.35)
    for i in range(3):
        a, b = stage_specs[i], stage_specs[i + 1]
        arrow(ax, (a[3] + a[5] / 2 + 0.10, a[4] - 0.10),
              (b[3] - b[5] / 2 - 0.12, b[4] + 0.10), scale=10, lw=1.35)
    for i in range(3, 6):
        a, b = stage_specs[i], stage_specs[i + 1]
        arrow(ax, (a[3] + a[5] / 2 + 0.12, a[4] + 0.10),
              (b[3] - b[5] / 2 - 0.12, b[4] - 0.10), scale=10, lw=1.35)

    # Per-pixel classifier: logits are normalized with softmax, not sigmoid.
    op_box(ax, 14.95, 9.85, 1.25, 0.76, "1 × 1 Conv", "2 logits",
           color=AMBER, fill=AMBER_PALE)
    op_box(ax, 16.45, 9.85, 1.35, 0.76, "Softmax", "class 1 = wood",
           color=AMBER, fill=AMBER_PALE)
    arrow(ax, (14.17, 9.85), (14.31, 9.85), scale=9, lw=1.25)
    arrow(ax, (15.59, 9.85), (15.76, 9.85), scale=9, lw=1.25)

    # Exact implemented operations, summarized below the architecture.
    ax.text(0.45, 6.05,
            "Encoder: 3 × MaxPool (2 × 2)     ·     Decoder: bilinear upsample × 2 + skip concatenation",
            color=SLATE, fontsize=6.25, va="center")
    ax.text(0.45, 5.76,
            "Each feature block: 2 × [3 × 3 convolution → GroupNorm (8) → ReLU]",
            color=SLATE, fontsize=6.25, va="center")

    # Supervision is shown as a separate input to the loss; it has no connection
    # to the feature-extraction layers except through the standard loss update.
    ax.text(0.25, 5.28, "(b)  Pixel labels and supervised training",
            color=INK, fontsize=8.2, fontweight="bold", va="center")
    rounded_box(ax, 0.45, 3.52, 4.10, 1.34, face=WHITE, edge=RULE, lw=0.95)
    ax.plot([0.50, 4.50], [4.815, 4.815], color=BLUE, lw=2.2,
            solid_capstyle="round", zorder=3)
    ax.text(0.66, 4.57, "Pixel-label mask", color=INK, fontsize=7.0,
            fontweight="bold", va="center")
    label_items = [("wood = 1", TEAL), ("background = 0", GREY),
                   ("ignored = 255", "#C2C9CE")]
    for i, (label, color) in enumerate(label_items):
        y = 4.22 - i * 0.25
        rounded_box(ax, 0.72, y - 0.075, 0.15, 0.15, face=color, edge=color,
                    lw=0.5, radius=0.025, zorder=4)
        ax.text(0.96, y, label, va="center", color=SLATE, fontsize=5.9)

    labeled_box(ax, 6.10, 3.52, 4.25, 1.34, "Masked GCE loss",
                "Generalized cross-entropy · q = 0.7\nignore 255 · wood weight = 0.5",
                color=AMBER, fill="#FFFCF7", title_size=7.0, detail_size=5.8,
                align="center")
    labeled_box(ax, 11.65, 3.52, 4.95, 1.34, "AdamW weight update",
                "AdamW · learning rate 10⁻³ · batch size 4\n20 epochs · up to 2,000 tiles per case",
                color=AMBER, fill="#FFFCF7", title_size=7.0, detail_size=6.05,
                align="center")
    arrow(ax, (4.62, 4.19), (6.02, 4.19), scale=11, lw=1.3)
    arrow(ax, (10.42, 4.19), (11.57, 4.19), scale=11, lw=1.3)

    # Class probabilities supervise the loss; the optimizer updates network
    # parameters. These elbow routes stay outside the feature-map symbols.
    ax.plot([16.45, 16.45, 8.225], [9.44, 5.12, 5.12], color=SLATE,
            lw=1.0, zorder=1)
    arrow(ax, (8.225, 5.12), (8.225, 4.88), scale=9, lw=1.0)

    # Compact inference path closes the framework without implying labels are
    # used during prediction.
    ax.text(0.25, 3.10, "(c)  Full-image inference",
            color=INK, fontsize=8.2, fontweight="bold", va="center")
    infer_boxes = [
        (0.45, 1.42, 2.65, "Orthomosaic", "3-band image"),
        (3.40, 1.42, 2.65, "Tiling", "128 px · 16 px halo"),
        (6.35, 1.42, 2.65, "Trained U-Net", "case-matched weights"),
        (9.30, 1.42, 2.65, "Softmax", "wood probability"),
        (12.25, 1.42, 4.35, "Georeferenced probability map", "P(wood) · threshold 0.5"),
    ]
    for x, y, w, title, detail in infer_boxes:
        labeled_box(ax, x, y, w, 0.94, title, detail, color=TEAL,
                    fill="#FBFDFC", title_size=6.75, detail_size=5.8,
                    align="center")
    for i in range(len(infer_boxes) - 1):
        x, y, w, _, _ = infer_boxes[i]
        nx = infer_boxes[i + 1][0]
        arrow(ax, (x + w + 0.07, y + 0.47), (nx - 0.07, y + 0.47),
              scale=10, lw=1.2)

    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).resolve().parents[1] / "docs" / "images",
    )
    parser.add_argument("--publication-dir", type=Path, default=None)
    parser.add_argument("--dpi", type=int, default=600)
    args = parser.parse_args()

    destinations = [args.output_dir.resolve()]
    if args.publication_dir:
        publication = args.publication_dir.resolve()
        if publication not in destinations:
            destinations.append(publication)

    fig = build_figure()
    try:
        for directory in destinations:
            directory.mkdir(parents=True, exist_ok=True)
            stem = "deadwoodai_cnn_architecture"
            fig.savefig(directory / f"{stem}.png", dpi=args.dpi,
                        facecolor=WHITE, bbox_inches="tight", pad_inches=0.025)
            fig.savefig(directory / f"{stem}.pdf", facecolor=WHITE,
                        bbox_inches="tight", pad_inches=0.025)
            fig.savefig(directory / f"{stem}.svg", facecolor=WHITE,
                        bbox_inches="tight", pad_inches=0.025)
    finally:
        plt.close(fig)


if __name__ == "__main__":
    main()

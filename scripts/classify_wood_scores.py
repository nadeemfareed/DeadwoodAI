"""Export provisional wood-score classes from a complete probability raster."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d

from deadwoodai.post.probability_classes import export_classes, score_histogram


def plot_histogram(hist, thresholds, output, title):
    counts = np.asarray(hist["counts"], dtype=float)
    x = (np.arange(len(counts)) + .5) / len(counts)
    smooth = gaussian_filter1d(counts, sigma=len(counts)/128, mode="reflect")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for ax, log in zip(axes, (False, True)):
        ax.axvspan(0, thresholds["lower"], color="#999999", alpha=.16)
        ax.axvspan(thresholds["lower"], thresholds["upper"], color="#e8a628", alpha=.20)
        ax.axvspan(thresholds["upper"], 1, color="#24964b", alpha=.18)
        ax.plot(x, counts/counts.sum(), color="#5984a5", alpha=.65, lw=1, label="Observed")
        ax.plot(x, smooth/counts.sum(), color="#142c42", lw=1.5, label="Smoothed histogram")
        ax.axvline(thresholds["binary"], color="#b33437", ls="--", lw=1.5, label="Binary split")
        ax.set(xlim=(0, 1), xlabel="Wood score", ylabel="Fraction of valid pixels per bin")
        if log:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.set_title("Log scale" if log else "Linear scale")
        ax.legend(fontsize=8)
    fig.suptitle(f"{title} · wood-score distribution\n"
                 f"Grey < {thresholds['lower']:.3f}   ·   "
                 f"Amber < {thresholds['upper']:.3f}   ·   Green ≥ {thresholds['upper']:.3f}   ·   "
                 f"Binary ≥ {thresholds['binary']:.3f}")
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probability", required=True, type=Path)
    parser.add_argument("--histogram", type=Path, help="Existing native-grid histogram JSON")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--name", default="Site")
    args = parser.parse_args()
    hist = (json.loads(args.histogram.read_text(encoding="utf-8"))
            if args.histogram else score_histogram(args.probability))
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("histogram.csv", "score_distribution.png"):
        if (args.output / name).exists():
            raise FileExistsError(args.output / name)
    result = export_classes(args.probability, args.output, hist)
    with (args.output / "histogram.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["lower_score", "upper_score", "pixel_count"])
        n = len(hist["counts"])
        for i, count in enumerate(hist["counts"]):
            writer.writerow([i/n, (i+1)/n, count])
    plot_histogram(hist, result["thresholds"], args.output / "score_distribution.png", args.name)
    print(args.name, result["thresholds"], result["class_counts"], flush=True)


if __name__ == "__main__":
    main()

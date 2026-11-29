"""Plot paired task outcomes and camera-centre errors from a tabletop run."""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .evaluate import CONDITIONS, MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    with (args.directory / "episodes.csv").open(newline="") as file:
        rows = list(csv.DictReader(file))
    labels = ["Nominal", "5° move", "35° move", "Mid-run bump", "Arm blackout"]
    names = ["Fixed", "Position", "Motion", "Combined", "Oracle"]
    colors = ["#555555", "#168475", "#c27b2c", "#3856a6", "#882665"]
    markers = ["o", "^", "v", "s", "D"]
    fig, (success, error) = plt.subplots(2, figsize=(9, 7), sharex=True, layout="constrained")
    for idx, mode in enumerate(MODES):
        for col, condition in enumerate(CONDITIONS):
            group = [r for r in rows if r["mode"] == mode and r["condition"] == condition]
            p = np.mean([int(r["success"]) for r in group])
            n, z = len(group), 1.96
            center = (p + z*z/(2*n)) / (1 + z*z/n)
            radius = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
            x = col + (idx-2)*.12
            style = dict(color=colors[idx], marker=markers[idx], ls="none", capsize=2)
            success.errorbar(x, p*100, yerr=np.maximum(0, [[p-center+radius], [center+radius-p]])*100,
                             label=names[idx] if col == 0 else None, **style)
            q1, med, q3 = np.percentile([float(r["camera_mm"]) for r in group], [25, 50, 75])
            error.errorbar(x, med, yerr=[[med-q1], [q3-med]], **style)
    success.set(ylabel="Task success (%)", ylim=(-4, 104), title="Synthetic instructed tabletop reaching")
    success.legend(ncol=5, loc="lower center", bbox_to_anchor=(.5, 1.09), frameon=False)
    error.set(ylabel="Camera centre error (mm)", yscale="symlog", xticks=range(len(labels)),
              xticklabels=labels, xlabel="Camera condition")
    for ax in (success, error):
        ax.grid(axis="y", alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.text(.5, -.025, "Top: Wilson 95% intervals per method. Bottom: median and interquartile range.",
             ha="center", fontsize=9)
    fig.savefig(args.directory / "comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

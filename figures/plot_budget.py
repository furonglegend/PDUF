"""Draw the cost and win-rate figure of our method.

Run from the package root with:  python figures/plot_budget.py
The script writes ../latex/figures/fig_budget.pdf and reads only the frozen
numbers below, which are copied from experiment_results/canonical_numbers.json
and the per-arm Wilson intervals. Regenerating the numbers themselves requires
the raw judge files and make_canonical.py, not this script.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# (cost in dollars, win rate percent, wilson low, wilson high)
SS = [
    (1000, 84.91, 83.30, 86.40),
    (100, 78.96, 77.14, 80.67),
    (100, 82.03, 80.31, 83.63),
    (100, 80.03, 78.24, 81.70),
]
SS_SUP = [(100, 52.25, 50.08, 54.40)]
HS = [
    (600, 78.91, 77.09, 80.62),
    (850, 81.59, 79.85, 83.21),
    (1000, 86.08, 84.52, 87.52),
    (1000, 88.72, 87.28, 90.02),
    (1000, 85.64, 84.06, 87.10),
    (1100, 86.77, 85.23, 88.17),
    (1100, 84.86, 83.25, 86.35),
    (1100, 84.03, 82.38, 85.56),
    (2100, 84.08, 82.43, 85.60),
    (1000, 79.20, 77.39, 80.90),
    (1500, 88.96, 87.53, 90.25),
    (1100, 85.21, 83.60, 86.68),
]
SH = [
    (1100, 50.54, 48.37, 52.70),
    (1100, 50.54, 48.37, 52.70),
    (1000, 51.76, 49.59, 53.92),
    (1000, 49.66, 47.50, 51.82),
    (2800, 53.17, 51.01, 55.33),
    (5400, 60.79, 58.66, 62.88),
]


def draw(points, marker, color, label):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    los = [p[1] - p[2] for p in points]
    his = [p[3] - p[1] for p in points]
    plt.errorbar(xs, ys, yerr=[los, his], fmt=marker, color=color,
                 ecolor=color, elinewidth=0.8, capsize=2, markersize=4.2,
                 label=label, linestyle="none", alpha=0.9)


def main():
    plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    draw(SS, "o", "#1b7837", "synthetic both stages")
    draw(SS_SUP, "o", "#7fbf7b", "synthetic supervised only")
    draw(HS, "s", "#2166ac", "cross-stage")
    draw(SH, "^", "#b2182b", "human at preference stage")
    ax.axhline(50, color="#666666", linewidth=0.7, linestyle="--")
    ax.text(150, 47.2, "base level", fontsize=7.2, color="#444444", ha="left")
    ax.set_xscale("log")
    ax.set_xlim(80, 6500)
    ax.set_ylim(45, 94.5)
    ax.set_xlabel("annotation budget in dollars")
    ax.set_ylabel("win rate percent")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.set_xticks([100, 300, 1000, 3000, 6000])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
              fontsize=7.2, frameon=False, handletextpad=0.4, columnspacing=1.4)
    box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)
    notes = [("9.8k", 100, 80.3, 110, 87.4, "left"),
             ("640 + 16.5k", 1000, 88.72, 1130, 76.0, "left"),
             ("769 + 49k", 1500, 88.96, 1680, 72.6, "left"),
             ("769 + 9.8k", 1100, 86.77, 1130, 69.6, "left"),
             ("692 + 9.8k", 1000, 86.08, 1130, 63.6, "left"),
             ("576 + 24.6k", 1000, 85.64, 1130, 60.4, "left"),
             ("98k", 1000, 84.91, 1130, 57.2, "left")]
    for note, x, y, tx, ty, ha in notes:
        ax.annotate(note, (x, y), xytext=(tx, ty), fontsize=7.4,
                    color="#333333", ha=ha, va="center", bbox=box,
                    arrowprops=dict(arrowstyle="-", color="#8a8a8a", lw=0.55,
                                    shrinkA=1, shrinkB=2))
    fig.tight_layout(pad=0.3)
    out = os.path.join(os.path.dirname(__file__), "..", "..", "latex", "figures", "fig_budget.pdf")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", os.path.abspath(out))


if __name__ == "__main__":
    main()

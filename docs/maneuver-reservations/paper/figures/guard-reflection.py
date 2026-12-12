"""Matched geometry of a guarded rejoin and a length-preserving reflection."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
TEAL, GOLD, INK = "#007468", "#ab4e23", "#253a47"


def draw(ax, geom):
    returning = geom["patches"]["A2"]
    neighbour = geom["patches"]["C1"]
    stage = np.array(geom["nominal"]["A"][returning["stage"]])
    ax.plot(*stage.T, color=INK, lw=1.4, ls=(0, (4, 2)))
    ax.plot(*stage.T, "|", color=INK, ms=7)
    t = np.linspace(0, 1, 101)[:, None]
    for patch, color in [(returning, TEAL), (neighbour, GOLD)]:
        for a, b, c in np.array(patch["pieces"]):
            line = (1-t)**2*a + 2*t*(1-t)*b + t**2*c
            ax.plot(*line.T, color=color, lw=2)
        ax.plot(*patch["pieces"][0][0], "o", color=color, ms=4)
        ax.plot(*patch["pieces"][-1][-1], "o", mec=color, mfc="white", ms=4)
    if "A6" in neighbour["foreign_guard_stages"]:
        mid = np.array(neighbour["pieces"][2])
        ax.plot(*mid[[0, -1]].T, color=INK, ls=":", lw=1.3, zorder=5)
        ax.annotate("0.65 m shared", mid[1], (.7, -3.48), fontsize=8, color=INK,
                    ha="left", arrowprops=dict(arrowstyle="->", color=INK, lw=.8))
    ax.set(xlim=(-.35, 5.2), ylim=(-4.45, 1.45), aspect="equal",
           xticks=range(6), yticks=[-4,-3,-2,-1,0,1], xlabel="Along aisle (m)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parents[1]/"bypass/guard_requests.json.gz")
    parser.add_argument("--output", type=Path, default=HERE/"guard-reflection.pdf")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        geom = json.load(source)["geometry"]
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8.4, "text.color": INK,
                         "axes.labelcolor": INK, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.75), sharey=True)
    for ax, key, title in zip(axes, ("guarded", "clear"),
                              ("(a)  Rejoin stage occupied", "(b)  Rejoin stage clear")):
        draw(ax, geom[key])
        ax.set_title(title, fontsize=9, loc="left")
    axes[0].set_ylabel("Across aisle (m)")
    handles = [Line2D([], [], color=TEAL, label="A’s proposed bypass"),
               Line2D([], [], color=GOLD, label="C’s admitted bypass"),
               Line2D([], [], color=INK, ls="--", label="A’s nominal rejoin stage")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.07, right=.985, bottom=.25, top=.90, wspace=.2)
    fig.savefig(args.output, metadata={"CreationDate": None, "Title": "The footprint of a detour and its return"})
    plt.close(fig)


if __name__ == "__main__":
    main()

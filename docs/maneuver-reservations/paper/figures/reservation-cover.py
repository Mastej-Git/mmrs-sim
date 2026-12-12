"""The three geometric components of a stopped bypass, in one coordinate frame."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
TEAL, AMBER, BLUE, INK = "#007468", "#a0461e", "#38668b", "#253a47"


def draw(ax, geom, panel):
    a, b = (np.array(geom["nominal"][name]) for name in ("A", "B"))
    for sectors in (a, b):
        for sector in sectors:
            ax.plot(*sector.T, color="#a6b0b4", lw=1.1, zorder=1)
    pitch = geom["grid_pitch_m"]
    if panel == 2:
        for i, j in geom["zone_cells"]:
            ax.add_patch(Rectangle((i * pitch, j * pitch), pitch, pitch,
                                   facecolor="#dceae8", edgecolor="#82a7a0", lw=.65))
    if panel == 0:
        stage = a[geom["reconnect"]]
        ax.plot(*stage.T, color=BLUE, lw=4, solid_capstyle="butt")
        ax.plot(*stage.T, "|", color=BLUE, ms=8)
        ax.annotate("Rejoin", geom["maneuver"][-1][-1], (3.1, -.92), ha="center",
                    arrowprops=dict(arrowstyle="-", lw=.7, color=BLUE), color=BLUE)
    elif panel == 1:
        for j, sector in enumerate(b):
            if f"B{j}" in geom["foreign_guard_stages"]:
                ax.plot(*sector.T, color=AMBER, lw=3, solid_capstyle="butt")
                ax.plot(*sector.T, "_", color=AMBER, ms=7)
    t = np.linspace(0, 1, 101)[:, None]
    for piece in geom["maneuver"]:
        controls = np.asarray(piece)
        if len(controls) == 2:
            xy = controls
        else:
            x, y, z = controls
            xy = (1 - t)**2*x + 2*t*(1 - t)*y + t**2*z
        ax.plot(*xy.T, color=TEAL, lw=1.7)
    start, end = geom["maneuver"][0][0], geom["maneuver"][-1][-1]
    ax.plot(*start, "o", ms=4, color=TEAL)
    ax.plot(*end, "o", ms=4, mec=TEAL, mfc="white")
    ax.set(xlim=(-.6, 4.2), ylim=(-1.8, 1.99), aspect="equal",
           xticks=[0, 1, 2, 3, 4], yticks=[-1, 0, 1], xlabel="Along aisle (m)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parents[1]/"bypass/revised_aisles.json.gz")
    parser.add_argument("--output", type=Path, default=HERE/"reservation-cover.pdf")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        case, = [c for c in json.load(source)["layouts"] if c["name"] == "cross_reference"]
        geom = case["geometry"]
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.labelcolor": INK,
                         "text.color": INK, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(7.1, 2.26), sharey=True)
    titles = ["(a)  The rejoin stage", "(b)  Foreign stage guards", "(c)  Cells along the bypass"]
    for panel, ax in enumerate(axes):
        draw(ax, geom, panel)
        ax.set_title(titles[panel], loc="left", fontsize=8.5, pad=5)
    axes[0].set_ylabel("Across aisle (m)")
    fig.subplots_adjust(left=.06, right=.987, bottom=.22, top=.88, wspace=.16)
    fig.savefig(args.output, metadata={"CreationDate": None, "Title": "What a stopped robot reserves"})
    plt.close(fig)


if __name__ == "__main__":
    main()

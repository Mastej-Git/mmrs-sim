"""Plot measured lock ownership and parked-goal times beside each pair of offered bypasses."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "bypass"
INK, TEAL, BLUE, SHARED = "#243d4b", "#147a68", "#375f94", "#dba963"
COLORS = {"A": TEAL, "B": BLUE}


def floor(ax, geometry):
    patches = geometry["patches"]
    cells = {r: set(map(tuple, c["zone_cells"])) for r, c in geometry["certificates"].items()}
    common = cells["A"] & cells["B"]
    for x, y in (cells["A"] | cells["B"]):
        face = SHARED if (x, y) in common else "#e2efea" if (x, y) in cells["A"] else "#e5ebf5"
        ax.add_patch(Rectangle((x/2, y/2), .5, .5, fc=face, ec="white", lw=.4))
    t = np.linspace(0, 1, 41)[:, None]
    for name in ("A", "B"):
        pieces = np.asarray(patches[name]["pieces"])
        first, end = pieces[0, 0], pieces[-1, -1]
        ax.plot([-.55, 3.9], [first[1], first[1]], "--", color=COLORS[name], alpha=.55, lw=.7)
        for a, b, c in pieces:
            p = (1-t)**2*a + 2*t*(1-t)*b + t**2*c
            ax.plot(*p.T, color=COLORS[name], lw=1.5)
        ax.plot(*first, "o", ms=3, c=COLORS[name])
        ax.plot(*end, "o", ms=3, mec=COLORS[name], mfc="white", mew=.8)
        ax.text(-.18, first[1]+.11, name, color=COLORS[name], fontsize=7, ha="right", weight="bold")
    ax.set(aspect="equal", xlim=(-.55,3.95), ylim=(-.55,3.20), xticks=[0,1,2,3], yticks=[0,1,2,3])
    ax.set_ylabel("Lateral position (m)")


def timeline(ax, rows):
    for center, (policy, label) in zip((1,0), (("local", "Local"), ("global", "Global"))):
        rec = next(r for r in rows if r["policy"] == policy)
        for robot, offset in (("A", .13), ("B", -.13)):
            y = center + offset
            begin, end = rec["grant_s"][robot], rec["release_s"][robot]
            goal = rec["parked_s"][robot]
            ax.plot([end,goal], [y,y], color=COLORS[robot], lw=.9, ls=":")
            ax.barh(y, end-begin, left=begin, color=COLORS[robot], height=.19)
            ax.text((begin+end)/2, y, robot, ha="center", va="center", color="white", fontsize=6.6)
            ax.plot(goal,y,marker="D",ms=3,mfc=COLORS[robot],mec=COLORS[robot])
    ax.set(xlim=(0,60), xticks=[0,10,20,30,40,50,60], yticks=[1,0], yticklabels=["Local", "Global"],
           ylim=(-.44,1.48))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#dce4e5", lw=.5)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA/"local_global.json.gz")
    parser.add_argument("--summary", type=Path, default=DATA/"local_global_verified.json")
    parser.add_argument("--output", type=Path, default=HERE/"local-global.pdf")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        geometry = json.load(source)["settings"]
    records = json.loads(args.summary.read_text())["runs"]
    plt.rcParams.update({"pdf.fonttype":42, "font.size":8, "axes.titlesize":8.6,
                         "axes.titleweight":"bold", "text.color":INK, "axes.labelcolor":INK,
                         "xtick.color":INK, "ytick.color":INK})
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 3.80), gridspec_kw={"height_ratios":[1.25,1]})
    for j, setting in enumerate(("shared","disjoint")):
        ax, bar = axes[:,j]
        floor(ax, geometry[setting])
        timeline(bar, [r for r in records if r["setting"] == setting and r["order"] == "AB"
                       and r["native_dt_s"] == .05])
        ax.set_title(["(a)  Detours share eight cells", "(b)  Reflect B’s detour"][j], loc="left")
        bar.set_title(["(c)  Both rules serialize the detours", "(d)  Local reservations allow overlap"][j], loc="left")
        ax.set_xlabel("Along aisle (m)")
        bar.set_xlabel("Time since fleet start (s)")
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.spines[["left","bottom"]].set_color("#9aa9ad")
        ax.tick_params(width=.65, length=2.5, labelsize=7.1)
    fig.legend(handles=[Patch(fc=SHARED,label="Shared floor cells"),
                        Line2D([],[],lw=4,c=TEAL,label="A holds bypass"),
                        Line2D([],[],lw=4,c=BLUE,label="B holds bypass"),
                        Line2D([],[],marker="D",ls="",c=INK,ms=3,label="Parked at goal")],
               loc="lower center", ncol=4, frameon=False, handlelength=1.4, fontsize=7)
    fig.subplots_adjust(left=.085,right=.98,top=.93,bottom=.18,hspace=.66,wspace=.31)
    fig.savefig(args.output, metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__ == "__main__":
    main()

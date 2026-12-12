"""Draw the measured return paths and their timing relative to the next release."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "bypass" / "recurring_requests.json.gz"
INK, SHORT, LONG = "#263b49", "#167465", "#ad502c"


def sample(piece):
    pts = np.asarray(piece, dtype=float)
    t = np.linspace(0, 1, 60)[:, None]
    if len(pts) == 2:
        return (1-t)*pts[0] + t*pts[1]
    a, b, c = pts
    return (1-t)**2*a + 2*t*(1-t)*b + t**2*c


def return_paths(ax, geometry):
    for setting, color, style in [("long", LONG, "--"), ("short", SHORT, "-")]:
        g = geometry[setting]
        begin = g["patches"]["A1"]["stage"] + 1
        end = g["patches"]["A2"]["stage"]
        pieces = g["nominal"]["A"][begin:end]
        path = np.concatenate([sample(p) for p in pieces])
        ax.plot(*path.T, style, color=color, lw=1.6, label=setting.capitalize())
    out, back = path[0], path[-1]
    for point in (out, back):
        ax.plot(*point, "o", ms=3.5, color=INK)
    ax.annotate("Releases cells", out, (2, 7), textcoords="offset points", color=INK, fontsize=7.1)
    ax.annotate("Requests again", back, (2, -13), textcoords="offset points", color=INK, fontsize=7.1)
    for y, start, finish in [(out[1], 6.35, 7.00), (back[1], 7.00, 6.35)]:
        ax.annotate("", (finish, y), (start, y), arrowprops={"arrowstyle": "->", "lw": 1.1, "color": LONG})
    ax.legend(loc="upper right", ncol=2, fontsize=7, frameon=False, handlelength=1.8,
              columnspacing=.8, bbox_to_anchor=(1,.99), borderpad=0)
    ax.set(xlim=(4.53,8.85), ylim=(-1.43,.93), aspect="equal",
           xlabel="Distance along the aisle (m)", ylabel="Lateral position (m)", yticks=[-1,0])
    ax.set_title("(c)  A returns for its second job", loc="left")


def return_time(ax, runs):
    ax.axvline(0, lw=1.0, ls=":", color=INK)
    ax.text(0.7, 1.48, "C releases", fontsize=7.1, ha="left", va="center")
    cases = {r["setting"]:r for r in runs if r["policy"] == "newest" and
             r["native_dt_s"] == .05 and r["physical_dt_s"] == .01}
    for y, setting, color in [(1,"short",SHORT), (0,"long",LONG)]:
        events = {(e["kind"],e["ticket"]):e["t_s"] for e in cases[setting]["events"]}
        delta = events["offer","A2"] - events["release","C1"]
        ax.plot([0,delta], [y,y], color=color, lw=1.6)
        ax.plot(delta,y,"o",color=color,ms=4.5)
        ax.annotate(f"{abs(delta):.2f} s {'early' if delta < 0 else 'late'}",
                    (delta,y), (0,7), textcoords="offset points",
                    color=color, fontsize=7.8, ha="center")
    ax.set(xlim=(-24,17), ylim=(-.55,1.68), yticks=[1,0], yticklabels=["Short return","Long return"],
           xticks=[-20,-10,0,10], xlabel="A’s next request relative to C’s release (s)")
    ax.tick_params(axis="y", length=0)
    ax.set_title("(d)  Can A take the next turn?", loc="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=HERE / "return-opportunity.pdf")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        report = json.load(source)
    plt.rcParams.update({"pdf.fonttype":42, "font.size":8, "axes.titlesize":8.6,
                         "axes.titleweight":"bold", "text.color":INK, "axes.labelcolor":INK,
                         "xtick.color":INK, "ytick.color":INK})
    fig,(left,right) = plt.subplots(1,2,figsize=(7.1,1.95),gridspec_kw={"width_ratios":[1,1.25]})
    return_paths(left,report["geometry"])
    return_time(right,report["runs"])
    for ax in (left,right):
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(axis="x", length=2, pad=2)
    fig.subplots_adjust(left=.077,right=.985,bottom=.245,top=.84,wspace=.45)
    fig.savefig(args.output, metadata={"CreationDate":None,"Title":"A returning robot and its next service opportunity"})
    plt.close(fig)


if __name__ == "__main__":
    main()

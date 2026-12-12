"""Show the floor covers and measured grant order in the guarded return experiment."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
A, B, C, INK = "#167465", "#315e85", "#ad502c", "#263b49"


def route_panel(ax, geom):
    pitch = geom["grid_pitch_m"]
    for job, edge, fill in [("A2", A, "#e1eeea"), ("C1", C, "#f7e7dc")]:
        p = geom["patches"][job]
        for x, y in p["zone_cells"]:
            ax.add_patch(Rectangle((x*pitch, y*pitch), pitch, pitch, fc=fill, ec="white", lw=.65))
        t = np.linspace(0, 1, 41)[:, None]
        for a, b, c in np.array(p["pieces"]):
            line = (1-t)**2*a + 2*t*(1-t)*b + t**2*c
            ax.plot(*line.T, color=edge, lw=1.7)
    a2 = geom["patches"]["A2"]
    z = geom["nominal"]["A"][a2["stage"]]
    ax.plot(*zip(*z), ls=(0, (3, 2)), color=INK, lw=1, zorder=3)
    ax.legend(handles=[Line2D([], [], color=A, label="A’s bypass"),
                       Line2D([], [], color=C, label="C’s bypass"),
                       Line2D([], [], color=INK, ls="--", label="A’s rejoin stage")],
              loc="upper center", bbox_to_anchor=(.50, 1.08), ncol=3, fontsize=6.5,
              frameon=False, handlelength=1.1, columnspacing=.7)
    ax.set(xlim=(-.5, 5.5), ylim=(-3.0, 2.15), aspect="equal", yticks=[-3, -2, -1, 0, 1],
           xlabel="Distance along aisle (m)", ylabel="Lateral position (m)")
    ax.set_title("(a)  Separate cells, shared stage", loc="left")


def dispatch_panel(ax, runs):
    cases = [("immediate", "receipt", "Immediate"),
             ("release_batch", "receipt", "At release,\noldest receipt"),
             ("release_batch", "first_eligible", "At release,\nfirst eligible")]
    for y, (dispatch, policy, _) in zip([2, 1, 0], cases):
        run, = [r for r in runs if r["setting"] == "guarded" and r["native_dt_s"] == .05
                and r["dispatch"] == dispatch and r["policy"] == policy]
        events = {(e["kind"], e["ticket"]): e["t_s"] for e in run["events"]}
        for job, color in [("A2", A), ("B1", B)]:
            start, end = events["grant", job], events["release", job]
            ax.barh(y, end-start, left=start, height=.28, color=color)
            ax.text((start+end)/2, y, job[0], va="center", ha="center",
                    fontsize=7, weight="bold", color="white")
    release = events["release", "C1"]
    ax.axvline(release, color=C, ls=":", lw=1.25)
    ax.text(release+1.3, 2.43, "C releases the guard", color=C, fontsize=7, va="center")
    ax.set(xlim=(36, 114), ylim=(-.45, 2.66), yticks=[2, 1, 0],
           yticklabels=[s for _, _, s in cases], xlabel="Time since fleet start (s)")
    ax.set_title("(b)  Who can cross next?", loc="left")
    ax.tick_params(axis="y", length=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parents[1]/"bypass/guard_requests.json.gz")
    parser.add_argument("--output", type=Path, default=HERE/"reconnect-guard.pdf")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        report = json.load(source)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8.7,
                         "axes.titleweight": "bold", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.3))
    route_panel(left, report["geometry"]["guarded"])
    dispatch_panel(right, report["runs"])
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=.065, right=.985, bottom=.22, top=.84, wspace=.45)
    fig.savefig(args.output, metadata={"CreationDate": None, "Title": "A guard at reconnection"})
    plt.close(fig)


if __name__ == "__main__":
    main()

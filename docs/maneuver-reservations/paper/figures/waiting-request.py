"""Plot three native bypasses and the service of B's persistent request."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "bypass" / "late_requests.json.gz"
COLORS = {"A": "#167465", "B": "#315e85", "C": "#ad502c"}
INK = "#263b49"


def aisle_view(ax, geometry):
    certificates = geometry["certificates"]
    cell_sets = [{tuple(cell) for cell in cert["zone_cells"]} for cert in certificates.values()]
    pitch = certificates["A"]["grid_pitch_m"]
    for i, j in set.intersection(*cell_sets):
        ax.add_patch(Rectangle((pitch*i, pitch*j), pitch, pitch, fc="#dfebe9", ec="#9cbab4", lw=.65))
    t = np.linspace(0, 1, 81)[:, None]
    for robot, color in COLORS.items():
        pieces = np.asarray(geometry["patches"][robot]["pieces"])
        first, last = pieces[0, 0], pieces[-1, -1]
        ax.plot([-.12, last[0]+.28], [first[1], last[1]], color=color, lw=.9, ls=":")
        for a, b, c in pieces:
            pts = (1-t)**2*a + 2*t*(1-t)*b + t**2*c
            ax.plot(*pts.T, color=color, lw=1.6)
        ax.plot(*first, "o", color=color, ms=3)
        ax.annotate(robot, first, (-5, 0), textcoords="offset points", va="center",
                    ha="right", color=color, weight="bold")
    ax.set(xlim=(-.48, 4.65), ylim=(-.40, 2.85), yticks=[0, 1, 2],
           xlabel="Distance along the aisles (m)", ylabel="Lateral position (m)", aspect="equal")
    ax.set_title("(a)  Three routes to the same floor", loc="left")


def queue_view(ax, runs):
    rows = {(r["arrival"], r["policy"]): r for r in runs
            if r["native_dt_s"] == .05 and r["physical_dt_s"] == .01}
    if rows["after", "fifo"]["physical_trace"] != rows["after", "newest"]["physical_trace"]:
        raise ValueError("The delayed arrival requires two separate rows")
    cases = [(2, "during", "fifo"), (1, "during", "newest"), (0, "after", "fifo")]
    for y, arrival, policy in cases:
        run = rows[arrival, policy]
        for name, color in COLORS.items():
            events = {e["kind"]: e["t_s"] for e in run["events"] if e["robot"] == name}
            start, end = events["start_maneuver"], events["finish_maneuver"]
            ax.barh(y, end-start, left=start, height=.28, color=color)
            ax.text((start+end)/2, y, name, color="white", ha="center", va="center", weight="bold")
        ax.plot(run["offer_s"]["C"], y+.25, marker="v", color=COLORS["C"], ms=4)
        goal = run["physical_goal_s"]["B"]
        ax.plot(goal, y-.26, marker="D", color=COLORS["B"], ms=3.6)
        ax.annotate(f"{goal:.2f}", (goal, y-.26), (3, -1), textcoords="offset points",
                    va="center", color=COLORS["B"], fontsize=7)
    ax.set(yticks=[2, 1, 0], yticklabels=["Oldest first", "Newest first", "C after B's grant\n(either rule)"],
           xticks=[0, 20, 40, 60, 80], xlim=(0, 96), ylim=(-.52, 2.58), xlabel="Time since fleet start (s)")
    ax.tick_params(axis="y", length=0)
    ax.set_title("(b)  When does the waiting robot finish?", loc="left")
    handles = [Line2D([], [], lw=0, marker=marker, color=color, markersize=4, label=label)
               for marker, color, label in [("v", COLORS["C"], "C requests"), ("D", COLORS["B"], "B parks")]]
    ax.legend(handles=handles, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.01),
              frameon=False, handletextpad=.1, columnspacing=.7, borderpad=0, fontsize=7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=HERE / "waiting-request.pdf")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        report = json.load(source)
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8.6,
                         "axes.titleweight": "bold", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, (aisle, schedule) = plt.subplots(1, 2, figsize=(7.1, 2.1),
                                          gridspec_kw={"width_ratios": [1, 1.25]})
    aisle_view(aisle, report["geometry"])
    queue_view(schedule, report["runs"])
    for ax in (aisle, schedule):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="x", length=2, pad=2)
    fig.subplots_adjust(left=.077, right=.985, bottom=.22, top=.86, wspace=.45)
    fig.savefig(args.output, metadata={"CreationDate": None, "Title": "A later request for the same cells"})
    plt.close(fig)


if __name__ == "__main__":
    main()

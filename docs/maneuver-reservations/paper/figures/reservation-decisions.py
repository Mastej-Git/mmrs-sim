"""Draw the reservation decisions using the reported geometry and measured motion."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "bypass"
INK = "#263b49"
BLUE = "#38658a"
TEAL = "#007468"
RUST = "#a14723"
FAINT = "#9caaaf"
GRID = "#dce9e7"


def read_gzip(path):
    with gzip.open(path, "rt") as source:
        return json.load(source)


def sample_quadratics(pieces):
    t = np.linspace(0, 1, 81)[:, None]
    return np.concatenate([(1-t)**2*np.asarray(a) + 2*t*(1-t)*np.asarray(b) + t**2*np.asarray(c)
                           for a, b, c in pieces])


def stage_partition(ax, layouts):
    reference, shifted = (layouts[key] for key in ("cross_reference", "cross_partition"))
    crossing_x = reference["settings"]["neighbour_fixed_coordinate_m"]
    path = sample_quadratics(reference["geometry"]["maneuver"])
    ax.axhline(0, color=FAINT, ls=":", lw=1.1)
    ax.axvline(crossing_x, color=BLUE, lw=1.4)
    ax.text(crossing_x-.1, 1.48, "Crossing", ha="right", color=BLUE)
    ax.plot(*path.T, color=TEAL, lw=1.9)
    ax.plot(*path[-1], "o", ms=3, color=TEAL)
    ax.annotate("Rejoin", path[-1], xytext=(3.02, .87), color=TEAL,
                arrowprops={"arrowstyle": "-", "color": TEAL, "lw": .7})
    for case, y, label in [(reference, -.56, "Original stage"), (shifted, -1.11, "Shifted stage")]:
        g = case["geometry"]
        start, end = g["nominal"]["A"][g["reconnect"]]
        ax.plot([start[0], end[0]], [y, y], "|-", color=INK, ms=5, lw=1)
        ax.text(start[0]-.12, y, label, ha="right", va="center", fontsize=7.4)
    ax.set(xlim=(-.28, 4.1), ylim=(-1.5, 1.86), yticks=[-1, 0, 1],
           xlabel="Distance along the aisle (m)", ylabel="Lateral position (m)", aspect="equal")
    ax.set_title("(c)  Which stage keeps the crossing?", loc="left")


def braking(ax, records, maneuver):
    flat = next(piece for piece in maneuver if piece[0][1] == piece[1][1] == piece[2][1])
    ymin, ymax = 29, 57
    ax.axhspan(50, ymax, color="#f4e3db")
    ax.axhline(50, color=RUST, lw=.9, ls=":")
    for predictive, color, label in [(False, RUST, "Alarm"), (True, TEAL, "Preview")]:
        run, = [r for r in records if r["policy"] == "fixed" and r["native_dt_s"] == .05
                and r["initial_A_lateral_offset_m"] == .025 and r["yaw_limit_rad_s"] == .30
                and r["predictive"] == predictive]
        stop, = [e for e in run["measured_events"] if e["kind"] == "protective_brake"]
        tail = [a[0][:2] for t, _, a in run["trace"] if stop["t_s"] <= t <= run["braked_to_rest_s"]]
        x, y = np.asarray(tail).T
        if not (flat[0][0] <= min(x) <= max(x) <= flat[-1][0]):
            raise ValueError("Braking path is outside the illustrated straight section of the bypass")
        error = 1000*(y-flat[0][1])
        ax.plot(x, error, color=color, lw=2)
        ax.plot(x[0], error[0], "o", mfc="white", mec=color, ms=4)
        ax.plot(x[-1], error[-1], "o", color=color, ms=4)
        ax.annotate(f"{label}  {error[-1]:.2f} mm", (x[-1], error[-1]), xytext=(-1, 6),
                    textcoords="offset points", color=color, ha="center", fontsize=7.4)
    ax.text(1.295, 50.8, "50 mm limit", color=RUST, fontsize=7)
    ax.set(xlim=(1.288, 1.469), ylim=(ymin, ymax), xlabel="Position along the aisle (m)",
           ylabel="Offset from path (mm)", yticks=[30, 40, 50], xticks=[1.30, 1.35, 1.40, 1.45])
    ax.set_title("(d)  Where does braking end?", loc="left")


def competing_paths(ax, setting):
    zones = [{tuple(cell) for cell in setting["certificates"][robot]["zone_cells"]}
             for robot in ("A", "B")]
    pitch = setting["certificates"]["A"]["grid_pitch_m"]
    for i, j in zones[0] & zones[1]:
        ax.add_patch(Rectangle((i*pitch, j*pitch), pitch, pitch, fc=GRID,
                               ec="#99b7b2", lw=.65, zorder=0))
    for robot, color in (("A", TEAL), ("B", BLUE)):
        points = sample_quadratics(setting["patches"][robot]["pieces"])
        y = points[0, 1]
        ax.axhline(y, color=color, ls=":", lw=1.1)
        ax.plot(*points.T, color=color, lw=1.9)
        ax.plot(*points[[0,-1]].T, "o", ms=3, color=color)
        ax.text(-.16, y, robot, ha="right", va="center", color=color, weight="bold")
    ax.annotate("Shared path", (1.51,.9), (2.12,1.98),
                arrowprops={"arrowstyle":"-", "color":INK, "lw":.7}, fontsize=7.6)
    ax.set(xlim=(-.48,3.8), ylim=(-.45,2.4), xlabel="Distance along the aisles (m)",
           ylabel="Lateral position (m)", aspect="equal")
    ax.set_title("(a)  Which floor do both bypasses need?", loc="left")


def grant_timeline(ax, runs):
    selected = [r for r in runs if r["setting"] == "shared"
                and r["native_dt_s"] == .05 and r["physical_dt_s"] == .01]
    for r in selected:
        y = int(r["order"][0] == "A")
        end = max(r["physical_goal_s"].values())
        ax.hlines(y, r["offer_s"], end, color=FAINT, lw=1)
        for robot, color in (("A", TEAL), ("B", BLUE)):
            times = {e["kind"]: e["t_s"] for e in r["events"] if e["robot"] == robot}
            start, finish = times["start_maneuver"], times["finish_maneuver"]
            ax.barh(y, finish-start, left=start, height=.28, color=color)
            ax.text((start+finish)/2, y, robot, color="white", ha="center", va="center", weight="bold")
        ax.plot(end,y,"o",color=INK,ms=4)
        ax.annotate(f"{end:.2f} s", (end,y), (0,7), textcoords="offset points", ha="center")
    ax.set(xlim=(0,64),ylim=(-.69,1.66),yticks=[0,1],yticklabels=["B first","A first"],
           xticks=[0,15,30,45,60], xlabel="Time since fleet start (s)")
    ax.set_title("(b)  Who holds the shared cells?", loc="left")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=HERE / "reservation-decisions.pdf")
    args = parser.parse_args()
    dual = read_gzip(args.data / "dual_bypass.json.gz")
    layouts = {case["name"]: case for case in read_gzip(args.data / "layouts.json.gz")["layouts"]}
    records = read_gzip(args.data / "live.json.gz")["runs"]
    plt.rcParams.update({"pdf.fonttype":42, "font.size":8, "axes.titlesize":8.8,
                         "axes.titleweight":"bold", "text.color":INK, "axes.labelcolor":INK,
                         "xtick.color":INK, "ytick.color":INK})
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 4.65))
    competing_paths(axes[0,0], dual["settings"]["shared"])
    grant_timeline(axes[0,1], dual["runs"])
    stage_partition(axes[1,0], layouts)
    braking(axes[1,1], records, layouts["cross_reference"]["geometry"]["maneuver"])
    for ax in axes.flat:
        ax.spines[["top","right"]].set_visible(False)
        ax.tick_params(pad=2, length=2)
    fig.subplots_adjust(left=.085, bottom=.105, right=.985, top=.93, wspace=.37, hspace=.65)
    fig.savefig(args.output, metadata={"CreationDate":None,"Title":"Decisions at the bypass and rejoin"})
    plt.close(fig)


if __name__ == "__main__":
    main()

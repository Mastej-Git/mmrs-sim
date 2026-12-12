"""Draw representative aisle geometries and tabulate the complete paired layout study."""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


FIGURES = Path(__file__).resolve().parent
DATA = FIGURES.parents[1] / "bypass"
TEAL, BLUE, RUST, INK = "#007468", "#476b91", "#a14723", "#263b49"


def curve_points(pieces):
    t = np.linspace(0, 1, 81)[:, None]
    return np.concatenate([(1-t)**2 * np.array(a) + 2*t*(1-t)*np.array(b) + t**2*np.array(c)
                           for a, b, c in pieces])


def draw(layouts, output):
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, (cross, parallel) = plt.subplots(1, 2, figsize=(6.55, 2.45), sharey=True)
    for ax in (cross, parallel):
        ax.axhline(0, color=INK, ls=":", lw=1.1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set(xlim=(-.48, 4.12), ylim=(-1.5, 1.85), xticks=[0, 1, 2, 3, 4],
               yticks=[-1, 0, 1], xlabel="Along the workstation route (m)", aspect="equal")
        ax.tick_params(pad=2, length=2)
    cross.set_ylabel("Lateral position (m)")
    cross.set_title("(a)  Same crossing, different stages", loc="left", fontsize=8.5, weight="bold")
    parallel.set_title("(b)  A bypass beside another aisle", loc="left", fontsize=8.5, weight="bold")

    baseline = layouts["cross_reference"]
    x_cross = baseline["settings"]["neighbour_fixed_coordinate_m"]
    cross.axvline(x_cross, color=BLUE, lw=1.6)
    cross.text(x_cross-.11, 1.51, "Crossing", ha="right", color=BLUE)
    pts = curve_points(baseline["geometry"]["maneuver"])
    cross.plot(*pts.T, color=TEAL, lw=2)
    cross.plot(*pts[-1], "o", ms=3, color=TEAL)
    cross.annotate("Rejoin", pts[-1], xytext=(3.17, .85), color=TEAL,
                   arrowprops={"arrowstyle": "-", "color": TEAL, "lw": .7})
    for key, y, label in [("cross_reference", -.55, "Original"), ("cross_partition", -1.12, "Moved")]:
        case = layouts[key]
        i = case["geometry"]["reconnect"]
        a, b = case["geometry"]["nominal"]["A"][i]
        cross.plot([a[0], b[0]], [y, y], "|-", color=INK, markersize=5, lw=1)
        cross.text(a[0]-.12, y, label, ha="right", va="center", fontsize=7.6)

    near = layouts["parallel_toward"]["settings"]["neighbour_fixed_coordinate_m"]
    parallel.axhline(near, color=BLUE, lw=1.6)
    parallel.text(.05, near+.15, "Neighbour's route", color=BLUE, va="bottom")
    for key, title, dy, color in [("parallel_toward", "Toward", -.26, TEAL),
                                   ("parallel_away", "Away", -.29, RUST)]:
        pts = curve_points(layouts[key]["geometry"]["maneuver"])
        parallel.plot(*pts.T, color=color, lw=1.8)
        x, y = pts[len(pts)//2]
        parallel.text(x, y+dy, title, ha="center", va="center", color=color, fontsize=7.7)
    fig.subplots_adjust(left=.086, right=.985, bottom=.22, top=.86, wspace=.23)
    fig.savefig(output, metadata={"CreationDate": None, "Title": "Stage partition and bypass orientation"})
    plt.close(fig)


def write_table(layouts, audits, output):
    rows = []
    for label, item in layouts.items():
        settings = item["settings"]
        audit = audits[label]
        crossing = settings["neighbour_route"] == "crossing"
        axis = "Crossing" if crossing else "Parallel"
        location = settings["neighbour_fixed_coordinate_m"]
        partition = settings["interior_partition_x_m"]
        boundary = "---" if partition is None else f"{partition:.2f}"
        side = "N" if settings["bypass_side"] > 0 else "S"
        primary = [r for r in audit["native"] if r["dt_s"] == .05]
        times = {r["policy"]: r["last_arrival_s"] for r in primary}
        offered = next(r for r in primary if r["policy"] == "native_matched_stops")
        verdict = {"accepted": "Yes", "rejected_blocked": "No"}[offered["native_verdict"]]
        guards = len(audit["geometry"]["foreign_guards"])
        rows.append(f"{axis} & {location:.2f} & {side} & {boundary} & {guards} & {verdict} & "
                    f"{times['native_matched_stops']:.2f} & {times['fixed']:.2f}" + r" \\")
    output.write_text(r"\newcommand{\AisleRows}{%" + "\n" + "\n".join(rows) + "%\n}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA/"layouts.json.gz")
    parser.add_argument("--audit", type=Path, default=DATA/"verified-layouts.json")
    parser.add_argument("--figure", type=Path, default=FIGURES/"layout-comparison.pdf")
    parser.add_argument("--table", type=Path, default=FIGURES/"layout-rows.tex")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        layouts = {case["name"]: case for case in json.load(source)["layouts"]}
    audits = {case["name"]: case for case in json.loads(args.audit.read_text())["layouts"]}
    if list(layouts) != list(audits):
        raise ValueError("Layout identities or order differ between trials and verified results")
    draw(layouts, args.figure)
    write_table(layouts, audits, args.table)


if __name__ == "__main__":
    main()

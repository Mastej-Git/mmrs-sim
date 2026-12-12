"""Plot the three return routes and the observed grants at the release boundary."""

import argparse
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
TRACES = HERE.parents[1] / "bypass"
INK = "#263b49"
ROBOT_COLORS = {"A2": "#167465", "B1": "#315e85"}


def sample(piece):
    pts = np.asarray(piece, dtype=float)
    t = np.linspace(0, 1, 60)[:, None]
    if len(pts) == 2:
        return (1-t)*pts[0] + t*pts[1]
    a, b, c = pts
    return (1-t)**2*a + 2*t*(1-t)*b + t**2*c


def return_paths(ax, geometry):
    styles = [
        ("long", "#ad502c", "--", "Long"),
        ("boundary", "#315e85", "-", "At cutoff"),
        ("short", "#167465", ":", "Short"),
    ]
    for setting, color, style, label in styles:
        g = geometry[setting]
        begin = g["patches"]["A1"]["stage"] + 1
        end = g["patches"]["A2"]["stage"]
        path = np.concatenate([sample(p) for p in g["nominal"]["A"][begin:end]])
        ax.plot(*path.T, style, color=color, lw=1.6, label=label)

    out, back = path[0], path[-1]
    ax.plot(*zip(out, back), "o", ms=3.5, color=INK)
    for text, point, dy in [("Releases cells", out, 6), ("Requests again", back, -12)]:
        ax.annotate(text, point, (0, dy), textcoords="offset points", color=INK, fontsize=7.1)
    for y, start, finish in [(out[1], 6.35, 6.94), (back[1], 6.94, 6.35)]:
        ax.annotate("", (finish, y), (start, y),
                    arrowprops={"arrowstyle": "->", "lw": 1.1, "color": INK})
    ax.legend(loc="upper center", ncol=3, fontsize=6.9, frameon=False, handlelength=1.5,
              columnspacing=.7, borderpad=0, bbox_to_anchor=(.50, 1.08))
    ax.set(xlim=(4.53, 8.85), ylim=(-1.44, .99), aspect="equal",
           xlabel="Distance along the aisle (m)", ylabel="Lateral position (m)", yticks=[-1, 0])
    ax.set_title("(c)  A returns for its second job", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=2, pad=2)


def grant_at_release(run):
    release = next(e for e in run["events"] if e["kind"] == "release" and e["ticket"] == "C1")
    grants = [e["ticket"] for e in run["events"] if e["kind"] == "grant" and e["t_s"] == release["t_s"]]
    if len(grants) != 1:
        raise ValueError("Expected one grant at C's release")
    return grants[0]


def focal_grants(ax, runs):
    rows = [
        ("Newest, read first", "newest", {"before_choice"}),
        ("Newest, grant first", "newest", {"after_choice"}),
        ("Oldest, either order", "fifo", {"before_choice", "after_choice"}),
    ]
    ax.axvspan(-.42, .42, color="#eaf0f3", lw=0, zorder=0)
    for i, (_, policy, phases) in enumerate(rows):
        for offset in (-1, 0, 1):
            trials = [r for r in runs if r["focal_policy"] == policy and
                      r["offset_ticks"] == offset and r["receipt_order"] in phases]
            grants = {grant_at_release(r) for r in trials}
            if len(trials) != len(phases) * 2 or len(grants) != 1:
                raise ValueError("Display requires agreement across the specified clocks and phases")
            ticket = grants.pop()
            y = 2 - i
            ax.scatter(offset, y, s=145, color=ROBOT_COLORS[ticket], zorder=2)
            ax.text(offset, y, ticket[0], color="white", fontsize=8, weight="bold",
                    ha="center", va="center", zorder=3)
    ax.set(yticks=[2, 1, 0], yticklabels=[r[0] for r in rows], ylim=(-.47, 2.48),
           xticks=[-1, 0, 1], xticklabels=["One tick early", "Same tick", "One tick late"],
           xlim=(-1.52, 1.52), xlabel="Receipt of A’s request relative to release")
    ax.set_title("(d)  Who gets C’s cells on release?", loc="left")
    ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
    ax.tick_params(length=0, labelsize=7.1, pad=2)


def read(path):
    with gzip.open(path, "rt") as source:
        return json.load(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=TRACES / "recurring_requests.json.gz")
    parser.add_argument("--cutoff", type=Path, default=TRACES / "cutoff_requests.json.gz")
    parser.add_argument("--output", type=Path, default=HERE / "return-opportunity.pdf")
    args = parser.parse_args()
    geometry = read(args.data)["geometry"]
    cutoff = read(args.cutoff)
    geometry.update(cutoff["geometry"])
    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.titlesize": 8.6,
                         "axes.titleweight": "bold", "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 1.95), gridspec_kw={"width_ratios": [1.1, 1]})
    return_paths(left, geometry)
    focal_grants(right, cutoff["runs"])
    fig.subplots_adjust(left=.077, right=.985, bottom=.26, top=.84, wspace=.66)
    fig.savefig(args.output, metadata={"CreationDate": None, "Title": "A returning shuttle at the release cutoff"})
    plt.close(fig)


if __name__ == "__main__":
    main()

"""Draw the stopping geometry and the first two linked arcs of the recorded crossing bypass."""
import gzip
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull


HERE = Path(__file__).resolve().parent
TRIAL = HERE.parents[1] / "bypass" / "revised_aisles.json.gz"
INK, TEAL, ORANGE = "#203643", "#00766d", "#9d4929"


def quadratic(controls, t):
    a, b, c = controls
    t = np.asarray(t)[..., None]
    return (1 - t)**2 * a + 2 * t * (1 - t) * b + t**2 * c


def sector_panel(ax):
    # Schematic in arc-length coordinates. h is the hold limit on the approach.
    ap, cp, h, crossing = 0.18, 1.08, 2.02, 2.67
    ax.plot([0, 3.60], [0, 0], color=INK, lw=1.1)
    ax.plot([crossing, crossing], [-0.71, 0.98], ":", color=INK, lw=1.1)
    ax.plot([crossing, crossing], [-0.54, 0.54], color=ORANGE, lw=5.0,
            alpha=.73, solid_capstyle="butt")
    ax.plot([h, 3.31], [0, 0], color=TEAL, lw=5.0,
            alpha=.73, solid_capstyle="butt")
    ax.annotate("", (3.68, 0), (3.43, 0), arrowprops={"arrowstyle": "->", "color": INK})
    ax.scatter([ap, cp], [0, 0], s=18, edgecolors=INK, facecolors="white", zorder=4)
    ax.plot([h, h], [-.10, .10], color=INK, lw=1.3, zorder=5)
    ax.text(ap, .17, "Request", ha="left")
    ax.text(cp, -.18, "Critical\npoint", ha="center", va="top")
    ax.text(h-.03, .17, "Stop limit", ha="right")
    ax.text(crossing+.10, .71, "Crossing\nsectors", ha="left", va="center")
    ax.annotate("", (cp, -.65), (h, -.65),
                arrowprops={"arrowstyle": "<->", "color": INK, "shrinkA": 0, "shrinkB": 0})
    ax.text((h + cp)/2, -.79, r"$\bar v^2/(2b)$", ha="center", va="top")
    ax.set(xlim=(-.05, 3.82), ylim=(-1.12, 1.20), aspect="equal")
    ax.axis("off")


def add_enclosure(ax, controls, radius):
    # A circumscribed regular polygon contains the closed radius-r disc. The
    # convex hull of all vertex sums encloses the inflated Bézier control hull.
    n = 64
    angles = 2*np.pi*np.arange(n)/n
    disc_cover = radius/np.cos(np.pi/n)*np.column_stack((np.cos(angles), np.sin(angles)))
    sums = (controls[:, None] + disc_cover).reshape(-1, 2)
    boundary = sums[ConvexHull(sums).vertices]
    ax.add_patch(Polygon(boundary, fc="#dcf0eb", ec="#8dbcb2", lw=.65))


def curve_panel(ax, pieces, radius):
    first, second = pieces
    assert np.allclose(first[-1], second[0])
    assert np.allclose(first[-1] - first[1], second[1] - second[0])
    t = np.linspace(0, 1, 129)
    for controls in pieces:
        left, right = (controls[:-1] + controls[1:])/2
        mid = (left + right)/2
        halves = [np.array([controls[0], left, mid]), np.array([mid, right, controls[-1]])]
        for j, half in enumerate(halves):
            assert np.allclose(quadratic(half, t), quadratic(controls, (t+j)/2))
            add_enclosure(ax, half, radius)
    for controls in pieces:
        ax.plot(*controls.T, "--", color="#64767c", lw=1.0, dashes=(3, 2))
        ax.scatter(*controls[1], marker="s", s=15, color=ORANGE, zorder=4)
        ax.plot(*quadratic(controls, t).T, color=TEAL, lw=2.2)
    joint = first[-1]
    ax.plot(*joint, "o", ms=4.2, mfc="white", mec=INK, zorder=5)
    ax.annotate("Join", xy=joint, xytext=(1.03,.25), color=INK,
                arrowprops={"arrowstyle": "-", "color": INK, "lw": .7})
    ax.annotate("Control", xy=first[1], xytext=(.92,-.15), color=ORANGE,
                arrowprops={"arrowstyle": "-", "color": ORANGE, "lw": .7})
    ax.text(.16, .90, "Inflated\nhulls", ha="left", va="center")
    ax.annotate("", xy=(.67,.54), xytext=(.25,.78),
                arrowprops={"arrowstyle": "-", "color": INK, "lw": .7})
    ax.set(xlim=(.05, 1.57), ylim=(-.28, 1.18), aspect="equal")
    ax.axis("off")


def main():
    with gzip.open(TRIAL, "rt") as source:
        case, = [c for c in json.load(source)["layouts"] if c["name"] == "cross_reference"]
    geometry = case["geometry"]
    approach, first, second = geometry["maneuver"][:3]
    assert len(approach) == 2 and approach[-1] == first[0]
    pieces = np.asarray([first, second])
    radius = geometry["body_radius_m"] + geometry["tracking_allowance_m"]
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.4,
                         "text.color":INK, "pdf.fonttype":42})
    fig, axes = plt.subplots(1, 2, figsize=(6.55, 2.05), gridspec_kw={"width_ratios":[1.45, 1.]})
    for ax, title in zip(axes, ["(a)  Approaching a blocked crossing", "(b)  A linked Bézier bypass"]):
        ax.set_title(title, fontsize=9.0, loc="left", weight="bold", color=INK, pad=2)
    sector_panel(axes[0])
    curve_panel(axes[1], pieces, radius)
    fig.subplots_adjust(left=.013, right=.996, top=.86, bottom=.015, wspace=.06)
    fig.savefig(HERE/"sector-and-bypass.pdf", metadata={"CreationDate":None,
                "Title":"Braking on approach and the geometry of a linked Bézier bypass"})
    plt.close(fig)


if __name__ == "__main__":
    main()

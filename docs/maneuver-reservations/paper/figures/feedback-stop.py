"""Draw A's measured brake and the bound that selected it at the workstation."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

HERE = Path(__file__).resolve().parent
BYPASS = HERE.parents[1] / "bypass"
sys.path.insert(0, str(BYPASS))
from revised_aisles_verify import wheel_step

INK, GREEN, BLUE, RUST = "#253e4a", "#22715e", "#3d648a", "#9d4623"


def replay(run):
    pose = run["initial"][0]
    centres = [pose[:2]]
    for row in run["trace"]:
        pose, _ = wheel_step(pose, row["wheels"][0], run["h_s"])
        centres.append(pose[:2])
    return np.asarray(centres)


def draw(data, output):
    selected = [r for r in data["runs"] if (r["dt_s"], r["h_s"], r["yaw_rad_s"], r["offset_m"])
                == (0.05, 0.01, 0.30, 0.01)]
    pair = {r["law"]: r for r in selected}
    if len(selected) != 2 or set(pair) != {"kanayama", "samson"}:
        raise ValueError("expected one run of each feedback law with the selected settings")
    geometry = data["geometry"]
    run = pair["kanayama"]
    step = run["alarm"]["step"]
    centres = replay(run)
    partner = replay(pair["samson"])
    if (pair["samson"]["alarm"]["step"] != step or centres.shape != partner.shape
            or 1e6 * np.linalg.norm(centres - partner, axis=1).max() >= 1):
        raise ValueError("the single displayed centre trace no longer represents both within 1 µm")
    sample = run["trace"][step-1]["ref"][0]
    piece, u = sample[:2]
    p0, p1, p2 = np.array(geometry["revised_path_A"][piece])

    def guide(t):
        return (1-t)**2*p0 + 2*(1-t)*t*p1 + t**2*p2

    origin = guide(u)
    ground = (centres - origin) * 1000
    ref = (np.array(sample[3:5]) - origin) * 1000
    budget = geometry["tracking_allowance_m"] * 1000
    track_budget = geometry["controller_allowance_m"] * 1000
    current = run["alarm"]["current_bounds_m"][0] * 1000
    next_step = run["alarm"]["candidate_bounds_m"][0] * 1000
    for key in ("current_bounds_m", "candidate_bounds_m"):
        if abs(pair["samson"]["alarm"][key][0] - run["alarm"][key][0]) >= 1e-6:
            raise ValueError("the paired bound differs by at least 1 µm")

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})
    fig, (floor, check) = plt.subplots(1, 2, figsize=(7.1, 2.67),
                                      gridspec_kw={"width_ratios": [1.05, 1]})
    floor.set_title("(a)  The measured stop", loc="left", fontsize=9, weight="bold")
    check.set_title("(b)  The decision before braking", loc="left", fontsize=9, weight="bold")

    floor.add_patch(Circle((0, 0), budget, facecolor="#e8f2ed", edgecolor=GREEN, lw=1.1))
    floor.add_patch(Circle(ref, track_budget, facecolor="#e2ecf6", edgecolor=BLUE,
                           lw=1.1, ls=(0, (3, 2))))
    curve = (guide(np.linspace(0, 1, 201)[:, None]) - origin) * 1000
    curve = curve[np.linalg.norm(curve, axis=1) < budget]
    floor.plot(*curve.T, lw=.9, c="#657473", ls=":", zorder=2)
    floor.plot(0, 0, "x", color=GREEN, ms=4, mew=1)
    floor.plot(*ref, "+", color=BLUE, ms=4, mew=1)
    approach = ground[:step+1]
    approach = approach[np.linalg.norm(approach-ground[step], axis=1) <= 35]
    floor.plot(*approach.T, c=INK, lw=1.3, solid_capstyle="round")
    floor.plot(*ground[step:].T, c=RUST, lw=2.3, solid_capstyle="round")
    floor.plot(*ground[step], "o", ms=4.2, mfc="white", mec=RUST, mew=1.1)
    floor.plot(*ground[-1], "s", ms=4.2, mfc=RUST, mec=RUST)
    leader = dict(arrowstyle="-", lw=.65, shrinkA=1.5, shrinkB=3)
    floor.annotate("Brake", xy=ground[step], xytext=(3,-54), color=RUST,
                   arrowprops=dict(**leader, color=RUST), ha="center", va="top")
    floor.annotate("Rest", xy=ground[-1], xytext=(53,-25), color=RUST,
                   arrowprops=dict(**leader, color=RUST), ha="left")
    floor.annotate("50 mm from\nguide point", xy=(-30,40), xytext=(-70,48),
                   ha="left", color=GREEN, arrowprops=dict(**leader, color=GREEN))
    floor.annotate("20 mm from\nreference point", xy=ref+[16,12], xytext=(38,38),
                   ha="left", color=BLUE, arrowprops=dict(**leader, color=BLUE))
    floor.plot([-66,-46], [-53,-53], lw=1.2, color=INK)
    floor.text(-56,-57,"20 mm", ha="center", va="top", fontsize=7.2)
    floor.set(aspect="equal", xlim=(-76,87), ylim=(-65,61))
    floor.axis("off")

    check.axvspan(48.9, budget, color="#e8f2ed", zorder=0)
    check.axvline(budget, c=GREEN, lw=1)
    check.text(budget+.025, 1.21, "50 mm allowance", color=GREEN, va="center", fontsize=7.4)
    for y, value, label, c, marker in ((.75, current, "Brake now", GREEN, "o"),
                                       (0, next_step, "One more step, then brake", RUST, "D")):
        check.text(48.98, y+.21, label, weight="bold", fontsize=8,
                   bbox=dict(facecolor="white", edgecolor="none", alpha=.85, pad=1.1))
        check.plot(value, y, marker=marker, ms=5, mfc=c, mec=c)
        check.text(value-.025 if c==GREEN else value, y-.13, f"{value:.2f} mm", c=c,
                   ha="right" if c==GREEN else "center", va="top", fontsize=7.6)
    check.set(xlim=(48.9,51.25), ylim=(-.40,1.35), yticks=[], xticks=[49,49.5,50,50.5,51],
              xlabel="Upper bound on distance to nominal guide (mm)")
    check.spines[["top","right","left"]].set_visible(False)
    check.spines["bottom"].set_color("#a1afb1")
    check.tick_params(axis="x", length=3, width=.6, labelsize=7.3)
    check.xaxis.label.set_size(7.7)
    fig.subplots_adjust(left=.027, right=.985, bottom=.185, top=.88, wspace=.16)
    fig.savefig(output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BYPASS/"feedback_braking.json.gz")
    parser.add_argument("--output", type=Path, default=HERE/"feedback-stop.pdf")
    args = parser.parse_args()
    with gzip.open(args.data, "rt") as source:
        draw(json.load(source), args.output)

"""Plot two controlled interventions on the original workstation crossing."""
from pathlib import Path
import gzip
import json

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "bypass"
DARK = "#203744"
TEAL = "#006c68"
RUST = "#a54421"


def plot():
    with gzip.open(DATA / "trials.json.gz", "rt") as source:
        ideal = json.load(source)["runs"]
    with (DATA / "verified-live.json").open() as source:
        live = json.load(source)["runs"]
    fleet = {r["policy"]: max(r["completion_s"].values()) for r in ideal if r["dt_s"] == 0.05}
    delta = [fleet[proposed] - fleet[original] for proposed, original in
             [("native_offered", "native_stock"), ("fixed", "fixed_nominal")]]

    mpl.rcParams.update({"pdf.fonttype": 42, "text.color": DARK, "axes.labelcolor": DARK,
                         "ytick.color": DARK, "xtick.color": DARK, "font.size": 8})
    fig = plt.figure(figsize=(7.1, 2.67))
    left = fig.add_axes((0.125, 0.25, 0.281, 0.54))
    right = fig.add_axes((0.613, 0.25, 0.349, 0.54))
    fig.text(0.01, 0.95, "(a)  Does a bypass save time?", weight="bold", fontsize=9)
    fig.text(0.493, 0.95, "(b)  Where does braking end?", weight="bold", fontsize=9)

    left.axvline(0, color="#a8b3b8", lw=1, zorder=0)
    left.set(yticks=[1, 0], yticklabels=["Incremental", "Fixed plant"], xlim=(-1.6, 3.65),
             ylim=(-0.6, 1.7), xticks=[-1, 0, 1, 2, 3], xlabel="Change in last arrival (s)")
    for y, value in zip([1, 0], delta):
        left.hlines(y, 0, value, color=DARK, linewidth=1.6)
        left.plot(value, y, "o", ms=5.8, color=DARK)
        left.annotate(f"{value:+.2f}", (value, y), (0, 7), textcoords="offset points",
                      ha="center", color=DARK, fontsize=8)
    left.yaxis.set_ticks_position("none")
    right.set(yticks=[2, 1, 0], yticklabels=["Reactive\n0.20 rad/s", "Reactive\n0.30 rad/s",
                                               "Preview\n0.30 rad/s"],
              xlim=(36, 59), ylim=(-0.55, 2.6), xticks=[40, 45, 50, 55],
              xlabel="Distance to the bypass (mm)")
    right.axvspan(50, 59, color="#f4e3db", zorder=0)
    right.axvline(50, color=RUST, lw=0.9, zorder=0)
    right.text(50.4, 2.54, "50 mm limit", fontsize=7.1, va="top", color=RUST)
    stops = [r for r in live if r["native_dt_s"] == 0.05 and
             "physical_distance_to_bypass_at_rest_um" in r]
    for y, (cap, preview) in zip([2, 1, 0], [(0.20, False), (0.30, False), (0.30, True)]):
        r, = [r for r in stops if r["yaw_cap_rad_s"] == cap and r["predictive"] == preview]
        x = [sum(r[f"physical_distance_to_bypass_at_{phase}_um"]) / 2000
             for phase in ("alarm", "rest")]
        color = TEAL if preview else RUST
        right.plot(x, [y, y], "-", lw=1.8, color=color)
        right.plot(x[0], y, "o", color=color, mfc="white", ms=5.1)
        right.plot(x[1], y, "o", color=color, ms=5.1)
    right.yaxis.set_ticks_position("none")
    right.legend(handles=[Line2D([], [], color=DARK, marker="o", mfc=fill, lw=0, ms=4.8, label=label)
                          for fill, label in [("white", "Brake command"), (DARK, "At rest")]],
                 loc="upper left", bbox_to_anchor=(-0.14, 1.29), ncol=2, handletextpad=0.1,
                 borderaxespad=0, columnspacing=0.8, frameon=False, fontsize=7.4)
    for axis in (left, right):
        axis.spines[["top", "left", "right"]].set_visible(False)
        axis.spines["bottom"].set_color("#89989d")
        axis.tick_params(axis="x", length=3)
    fig.savefig(HERE / "reservation-comparison.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    plot()

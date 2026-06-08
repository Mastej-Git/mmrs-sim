import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from PyQt5.QtWidgets import QWidget, QVBoxLayout
import matplotlib as mpl
mpl.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure
from matplotlib.patches import Circle


_BG       = "#FFFFFF"
_PANEL_BG = "#FFFFFF"
_GREEN    = "#2E9E5B"
_PINK     = "#D95050"
_GREEN_EC = "#1B6B3A"
_PINK_EC  = "#A03030"
_ARROW    = "#444444"
_DOTTED   = "#CCCCCC"
_TEXT     = "#222222"
_GRID     = "#EEEEEE"

_ROBOT_R = 0.55
_GR      = 0.45   # sector-graph node radius


# ── spec dataclasses ───────────────────────────────────────────────────────────

@dataclass
class TrajectorySpec:
    """Quadratic Bezier path with direction arrows at given fractions (0-1)."""

    p0: Sequence[float]
    ctrl: Sequence[float]
    p2: Sequence[float]
    arrow_fracs: List[float] = field(default_factory=lambda: [0.5])
    color: str = _ARROW
    lw: float = 1.8


@dataclass
class RobotSpec:
    """A robot rendered as a filled disk."""

    pos: Sequence[float]  # (x, y)
    color: str = _GREEN
    edge_color: str = _GREEN_EC
    alpha: float = 1.0
    zorder: int = 3


@dataclass
class DeadlockArrowSpec:
    """Arrow pointing from robots[from_idx] toward robots[to_idx]."""

    from_idx: int
    to_idx: int


# ── helpers ────────────────────────────────────────────────────────────────────

def trajectory_point(spec: TrajectorySpec, t: float) -> tuple:
    """Return (x, y) on the bezier trajectory at parameter t ∈ [0, 1]."""
    p0  = np.asarray(spec.p0,   dtype=float)
    p1  = np.asarray(spec.ctrl, dtype=float)
    p2  = np.asarray(spec.p2,   dtype=float)
    pt  = (1 - t)**2 * p0 + 2*(1-t)*t * p1 + t**2 * p2
    return (float(pt[0]), float(pt[1]))


# ── default scenes ─────────────────────────────────────────────────────────────

_DEFAULT_COLLISION_TRAJECTORIES: List[TrajectorySpec] = [
    TrajectorySpec(
        p0=(-3.2, -2.8), ctrl=(0.5, -0.3), p2=(2.0, 3.0),
        arrow_fracs=[0.2, 0.72],
    ),
    TrajectorySpec(
        p0=(-3.0, 0.2), ctrl=(-0.5, 1.0), p2=(3.2, 2.2),
        arrow_fracs=[0.18, 0.75],
    ),
]

# Robots placed at t=0.55 on traj-1 and t=0.5 on traj-2 → overlap (collision)
_DEFAULT_COLLISION_ROBOTS: List[RobotSpec] = [
    RobotSpec(
        pos=trajectory_point(_DEFAULT_COLLISION_TRAJECTORIES[0], 0.55),
        color=_GREEN, edge_color=_GREEN_EC, zorder=3,
    ),
    RobotSpec(
        pos=trajectory_point(_DEFAULT_COLLISION_TRAJECTORIES[1], 0.50),
        color=_PINK, edge_color=_PINK_EC, zorder=4,
    ),
]

_DEFAULT_DEADLOCK_ROBOTS: List[RobotSpec] = [
    RobotSpec(pos=( 1.79,  2.0)),  # Traj0 ∩ Traj1
    RobotSpec(pos=(-1.79,  2.0)),  # Traj0 ∩ Traj2
    RobotSpec(pos=( 0.0,  -0.9)),  # Traj1 ∩ Traj2
]

# Each robot's trajectory: comes from its road, curves toward the next robot
_DEFAULT_DEADLOCK_TRAJECTORIES: List[TrajectorySpec] = [
    TrajectorySpec(
        p0=(-4.0, 2.0), ctrl=(0.0, 2.0), p2=(4.0, 2.0),
        arrow_fracs=[0.15, 0.5, 0.9],
    ),
    TrajectorySpec(
        p0=(3.0, 4.0), ctrl=(0.0, -1.0), p2=(-2.0, -4.0),
        arrow_fracs=[0.1, 0.45, 0.9],
    ),
    TrajectorySpec(
        p0=(2.0, -4.0), ctrl=(0.0, -1.0), p2=(-3.0, 4.0),
        arrow_fracs=[0.2, 0.6, 0.9],
    ),
]

_DEFAULT_DEADLOCK_ARROWS: List[DeadlockArrowSpec] = [
    DeadlockArrowSpec(0, 2),
    DeadlockArrowSpec(1, 0),
    DeadlockArrowSpec(2, 1),
]


# ── drawing helpers ────────────────────────────────────────────────────────────

def _bezier(p0, p1, p2, n=120):
    t = np.linspace(0, 1, n)
    x = (1 - t)**2 * p0[0] + 2*(1-t)*t * p1[0] + t**2 * p2[0]
    y = (1 - t)**2 * p0[1] + 2*(1-t)*t * p1[1] + t**2 * p2[1]
    return x, y


def _draw_trajectory(ax, xs, ys, color, fracs, lw):
    ax.plot(xs, ys, color=color, lw=lw, zorder=2)
    for frac in fracs:
        idx = int(len(xs) * frac)
        dx = xs[idx + 1] - xs[idx - 1]
        dy = ys[idx + 1] - ys[idx - 1]
        ax.annotate(
            "",
            xy=(xs[idx] + dx * 0.001, ys[idx] + dy * 0.001),
            xytext=(xs[idx] - dx * 0.5, ys[idx] - dy * 0.5),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=12),
            zorder=5,
        )


def _style_ax(ax, xlim, ylim):
    ax.set_facecolor(_PANEL_BG)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)
    ax.set_axisbelow(True)
    ax.grid(True, color=_GRID, linewidth=1)
    for spine in ax.spines.values():
        spine.set_edgecolor("#CCCCCC")
        spine.set_linewidth(0.8)


# ── panel drawing ──────────────────────────────────────────────────────────────

def _draw_collision(ax, trajectories: List[TrajectorySpec], robots: List[RobotSpec]):
    _style_ax(ax, (-3.5, 3.5), (-3.5, 3.5))

    for traj in trajectories:
        xs, ys = _bezier(traj.p0, traj.ctrl, traj.p2)
        _draw_trajectory(ax, xs, ys, traj.color, traj.arrow_fracs, traj.lw)

    for robot in robots:
        ax.add_patch(
            Circle(
                robot.pos, _ROBOT_R,
                color=robot.color, ec=robot.edge_color,
                lw=1.5, alpha=robot.alpha, zorder=robot.zorder,
            )
        )

    ax.set_title("Collision", color=_TEXT, fontsize=11, pad=6)


def _draw_deadlock(
    ax,
    robots: List[RobotSpec],
    arrows: Optional[List[DeadlockArrowSpec]] = None,
    trajectories: Optional[List[TrajectorySpec]] = None,
):
    _style_ax(ax, (-4, 4), (-4, 4))

    # dash = dict(color=_DOTTED, lw=1.0, ls="--", zorder=1)
    # ax.plot([-4, 4], [0, 0], **dash)
    # ax.plot([0, 0], [-4, 4], **dash)
    # ax.plot([0, 4], [0, 4], **dash)

    if trajectories:
        for traj in trajectories:
            xs, ys = _bezier(traj.p0, traj.ctrl, traj.p2)
            _draw_trajectory(ax, xs, ys, traj.color, traj.arrow_fracs, traj.lw)

    positions = [np.asarray(r.pos, dtype=float) for r in robots]

    for robot in robots:
        ax.add_patch(
            Circle(
                robot.pos, _ROBOT_R,
                color=robot.color, ec=robot.edge_color,
                lw=1.5, alpha=robot.alpha, zorder=robot.zorder,
            )
        )

    if arrows is None:
        arrows = [DeadlockArrowSpec(i, (i + 1) % len(robots)) for i in range(len(robots))]

    for arrow in arrows:
        src = positions[arrow.from_idx]
        dst = positions[arrow.to_idx]
        direction = dst - src
        direction = direction / np.linalg.norm(direction)
        ax.annotate(
            "",
            xy=src + direction * (_ROBOT_R * 0.7),
            xytext=src - direction * (_ROBOT_R * 0.7),
            arrowprops=dict(arrowstyle="-|>", color=_ARROW, lw=1.8, mutation_scale=12),
            zorder=6,
        )

    ax.set_title("Deadlock", color=_TEXT, fontsize=11, pad=6)


# ── sector-graph helpers ───────────────────────────────────────────────────────

def _draw_node(ax, x: float, y: float, num, zorder: int = 3) -> None:
    ax.add_patch(Circle((x, y), _GR, color="white", ec=_TEXT, lw=1.5, zorder=zorder))
    ax.text(x, y, str(num), ha="center", va="center",
            fontsize=11, color=_TEXT, zorder=zorder + 1)


def _gar(ax, x0, y0, x1, y1, color, r0=0.0, r1=0.0, lw=1.5) -> None:
    """Arrow from (x0,y0) to (x1,y1) with endpoint shrink r0/r1."""
    dx, dy = x1 - x0, y1 - y0
    d = np.hypot(dx, dy)
    if d < 1e-9:
        return
    ux, uy = dx / d, dy / d
    ax.annotate(
        "",
        xy=(x1 - ux * r1, y1 - uy * r1),
        xytext=(x0 + ux * r0, y0 + uy * r0),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, mutation_scale=11),
        zorder=2,
    )


def _lbl(ax, x, y, text, color, size=9) -> None:
    ax.text(x, y, text, color=color, fontsize=size,
            ha="center", va="center", zorder=5)


# ── sector-graph panels ────────────────────────────────────────────────────────

def _draw_three_sector_graph(ax) -> None:
    """3-sector example: three robots, each crossing two sectors."""
    _style_ax(ax, (-4, 4), (-4, 4))

    n1, n2, n3 = (-1.5, 0.5), (1.5, 0.5), (0.0, -1.5)
    _draw_node(ax, *n1, "1")
    _draw_node(ax, *n2, "2")
    _draw_node(ax, *n3, "3")

    RED, GRN, BLU = "#CC3333", "#2E9E5B", "#3366CC"
    R = _GR

    # r1 → [1]  (red)
    _gar(ax, -3.5, 0.5, *n1, RED, r1=R)
    _lbl(ax, -1.5, 1.15, r"$r_1$", RED)

    # [1] → [2]  (red); s1 near [1], s2 near [2]
    _gar(ax, *n1, *n2, RED, r0=R, r1=R)
    # _lbl(ax, n1[0] + 0.62, n1[1] - 0.28, r"$s_1$", RED)
    # _lbl(ax, n2[0] - 0.62, n2[1] - 0.28, r"$s_2$", GRN)

    # [2] → r2  (green)
    _gar(ax, 3.0, 2.5, 1.76, 0.86, GRN, r0=R)
    _lbl(ax, 2.10, 0.5, r"$r_2$", GRN)

    # [3] → [1]  (blue)
    _gar(ax, *n3, *n1, BLU, r0=R, r1=R)
    # _lbl(ax, n3[0] - 0.35, n3[1] + 0.58, r"$s_3$", BLU)

    # [3] → [2]  (green)
    _gar(ax, *n2, *n3, GRN, r0=R, r1=R)

    # r3: exit [3]  (blue)
    # _gar(ax, *n3, 1.4, -3.2, BLU, r0=R)
    _gar(ax, 1.4, -3.2, 0.28, -1.83, BLU, r0=R)
    _lbl(ax, -0.65, -1.5, r"$r_3$", BLU)

    ax.set_title("Direct deadlock", color=_TEXT, fontsize=11, pad=6)


def _draw_five_sector_graph(ax) -> None:

    _style_ax(ax, (-6, 6), (-6, 6))

    n1 = (-4.5, 0.0)
    n2 = (-3.0, 1.5)
    n3 = (-1.5, 0.0)
    n4 = (0.0, -1.5)
    n5 = (1.5, 0.0)
    n6 = (3.0, 1.5)
    n7 = (4.5, 0.0)

    for pos, lbl in [(n1, "1"), (n2, "2"), (n3, ""), (n4, "3"), (n5, ""), (n6, "4"), (n7, "5")]:
        _draw_node(ax, *pos, lbl)

    RED  = "#CC3333"
    ORG  = "#E07820"
    PUR  = "#9933CC"
    TEAL = "#15BEBE"
    GRN = "#25A130"
    R = _GR

    # ── main red path ──────────────────────────────────────────────
    _gar(ax, -5.8, 0.0, *n1, RED, r1=R)
    _gar(ax, *n1, *n3, RED, r0=R, r1=R)
    _gar(ax, *n3, *n5, RED, r0=R, r1=R)
    _gar(ax, *n5, *n7, RED, r0=R, r1=R)
    _gar(ax, *n7, 5.8, 0.0, RED, r0=R)
    _lbl(ax, -5.05, 0.32, r"$r_1$", RED)
    # _lbl(ax, n1[0] + 0.65, n1[1] - 0.30, r"$s_1$", RED)

    _gar(ax, *n2, *n1, ORG, r0=R, r1=R)
    _gar(ax, -1.6, 3.0, *n2, ORG, r0=R, r1=R)
    _lbl(ax, -2.9, 2.15, r"$r_2$", ORG)
    # _lbl(ax, 0.0, -0.30, r"$s_2$", RED)
    # _lbl(ax, n2[0] - 0.65, n2[1] - 0.30, r"$s_3$", RED)

    # _lbl(ax, 5.1, -0.85, r"$r_2$", RED)
    # _lbl(ax, n2[0] + 0.68, n2[1] - 0.32, r"$s_4$", RED)

    _gar(ax, *n3, *n2, PUR, r0=R, r1=R)
    _gar(ax, *n4, *n3, PUR, r0=R, r1=R)
    _gar(ax, 1.6, -3.0, *n4, PUR, r0=R, r1=R)
    _lbl(ax, 0.0, -2.1, r"$r_3$", PUR)
    # mx, my = (n5[0] + n1[0]) / 2, (n5[1] + n1[1]) / 2
    # _lbl(ax, mx - 0.55, my + 0.32, r"$s_7$", PUR)

    # _gar(ax, 0.0, 0.0, *n4, PUR, r0=0.05, r1=R)
    # _lbl(ax, n4[0] - 0.55, n4[1] + 0.42, r"$s_6$", PUR)

    # _gar(ax, *n4, n4[0] + 0.4, n4[1] - 1.8, PUR, r0=R)

    _gar(ax, *n5, *n4, TEAL, r0=R, r1=R)
    _gar(ax, *n6, *n5, TEAL, r0=R, r1=R)
    _gar(ax, 4.1, 2.7, *n6, TEAL, r1=R)
    _lbl(ax, 3.0, 2.15, r"$r_4$", TEAL)

    _gar(ax, *n7, *n6, GRN, r0=R, r1=R)
    _gar(ax, 5.65, -1.15, *n7, GRN, r1=R)
    _lbl(ax, 4.5, -0.6, r"$r_5$", GRN)

    dx = n2[0] - n3[0]; dy = n2[1] - n3[1]
    d = np.hypot(dx, dy); ux = dx / d; uy = dy / d
    px, py = -uy * 0.14, ux * 0.14
    # _gar(ax, n3[0] + px, n3[1] + py, n2[0] + px, n2[1] + py, TEAL, r0=R, r1=R)
    # _gar(ax, n2[0] - px, n2[1] - py, n3[0] - px, n3[1] - py, TEAL, r0=R, r1=R)
    # _lbl(ax, n3[0] - 0.6, n3[1] - 0.30, r"$s_5$", TEAL)

    ax.set_title("Indirect deadlock", color=_TEXT, fontsize=11, pad=6)


# ── widget ─────────────────────────────────────────────────────────────────────


class IllustrationTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self._fig = Figure(figsize=(9, 4.5), facecolor=_BG)
        self._fig.subplots_adjust(left=0.04, right=0.96, wspace=0.12)
        axes = self._fig.subplots(1, 2)
        # self._ax_col  = axes[0, 0]
        # self._ax_dead = axes[0, 1]
        self._ax_sg3  = axes[0]
        self._ax_sg5  = axes[1]

        self._canvas = FigureCanvas(self._fig)
        self._canvas.setStyleSheet("background: #FFFFFF;")
        self._toolbar = NavigationToolbar(self._canvas, self)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._toolbar)
        layout.addWidget(self._canvas)

        # self.draw_collision(_DEFAULT_COLLISION_TRAJECTORIES, _DEFAULT_COLLISION_ROBOTS)
        # self.draw_deadlock(
        #     _DEFAULT_DEADLOCK_ROBOTS,
        #     _DEFAULT_DEADLOCK_ARROWS,
        #     _DEFAULT_DEADLOCK_TRAJECTORIES,
        # )
        self.draw_sector_graphs()

    # def draw_collision(
    #     self, trajectories: List[TrajectorySpec], robots: List[RobotSpec]
    # ) -> None:
    #     self._ax_col.clear()
    #     _draw_collision(self._ax_col, trajectories, robots)
    #     self._canvas.draw()

    # def draw_deadlock(
    #     self,
    #     robots: List[RobotSpec],
    #     arrows: Optional[List[DeadlockArrowSpec]] = None,
    #     trajectories: Optional[List[TrajectorySpec]] = None,
    # ) -> None:
    #     self._ax_dead.clear()
    #     _draw_deadlock(self._ax_dead, robots, arrows, trajectories)
    #     self._canvas.draw()

    def draw_sector_graphs(self) -> None:
        """Redraw the two sector-graph illustration panels."""
        self._ax_sg3.clear()
        self._ax_sg5.clear()
        _draw_three_sector_graph(self._ax_sg3)
        _draw_five_sector_graph(self._ax_sg5)
        self._canvas.draw()

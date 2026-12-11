import math
from dataclasses import dataclass
from enum import Enum

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QFrame,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from control.RouteBypass import ACCEPTED
from control.StageTransitionControl import ControlMethod, StageTransitionControl
from utils.StyleSheetLight import StyleSheetLight


@dataclass
class _Entry:
    box: QGroupBox
    color: str | None  # None: neutral colour of the theme
    keys: list[QLabel]
    values: dict[str, QLabel]


def _resources(ids) -> str:
    return ", ".join(sorted(ids)) if ids else "∅"


def _metres(s: float) -> str:
    return "∞" if math.isinf(s) else f"{s:.2f} m"


class DebugPanel(QFrame):
    """Live view of the net supervisor: the net marking and the state of every robot."""

    _NET_ROWS = (
        ("verdict", "verdict"),
        ("size", "net"),
        ("free", "free res."),
        ("queue", "requests"),
        ("denials", "denials"),
        ("bypasses", "bypasses"),
        ("invariants", "invariants"),
    )

    _AGV_ROWS = (
        ("status", "status"),
        ("speed", "speed"),
        ("target_v", "target v"),
        ("curve", "curve"),
        ("t", "t"),
        ("s", "s"),
        ("stage", "stage"),
        ("held", "held"),
        ("request", "request"),
        ("horizon", "horizon"),
    )

    def __init__(self, supervisor: StageTransitionControl) -> None:
        super().__init__()
        self._supervisor = supervisor
        self._theme = StyleSheetLight
        self._entries: dict[int, _Entry] = {}

        self.setFixedWidth(230)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(4)

        self._title = QLabel("Supervisor Debug")
        self._title.setAlignment(Qt.AlignCenter)
        outer.addWidget(self._title)

        self._net_entry = self._make_entry("Petri net", None, self._NET_ROWS)
        outer.addWidget(self._net_entry.box)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; } QScrollBar:vertical { width: 6px; }")

        content = QWidget()
        content.setStyleSheet("background: transparent;")
        self._entries_layout = QVBoxLayout(content)
        self._entries_layout.setSpacing(8)
        self._entries_layout.setContentsMargins(0, 0, 0, 0)
        self._entries_layout.addStretch(1)

        scroll.setWidget(content)
        outer.addWidget(scroll)

        self._btn_print_info = QPushButton("Print All Info")
        self._btn_print_info.setFixedHeight(28)
        self._btn_print_info.clicked.connect(self.print_all_info)
        outer.addWidget(self._btn_print_info)

        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self.refresh)

        self.apply_theme(StyleSheetLight)

    def apply_theme(self, theme: type[Enum]) -> None:
        self._theme = theme
        self.setStyleSheet(theme.DebugPanel.value)
        self._title.setStyleSheet(theme.DebugTitle.value)
        self._btn_print_info.setStyleSheet(theme.QPushButton.value)
        self._style_entries()
        self.refresh()

    @staticmethod
    def _make_entry(title: str, color: str | None, rows) -> _Entry:
        box = QGroupBox(title)
        grid = QGridLayout(box)
        grid.setSpacing(2)
        grid.setContentsMargins(6, 14, 6, 6)
        grid.setColumnStretch(1, 1)

        keys = []
        values = {}
        for row, (name, key_text) in enumerate(rows):
            key = QLabel(key_text)
            value = QLabel("—")
            value.setWordWrap(True)
            grid.addWidget(key, row, 0, Qt.AlignTop)
            grid.addWidget(value, row, 1)
            keys.append(key)
            values[name] = value
        return _Entry(box, color, keys, values)

    def init_robot_entries(self) -> None:
        while self._entries_layout.count() > 1:
            item = self._entries_layout.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()
        self._entries = {}

        for agv in self._supervisor.agvs:
            entry = self._make_entry(f"AGV {agv.id}", agv.path_color, self._AGV_ROWS)
            self._entries_layout.insertWidget(self._entries_layout.count() - 1, entry.box)
            self._entries[agv.id] = entry

        self._style_entries()
        self.refresh()
        self._timer.start()

    def refresh(self) -> None:
        self._refresh_net()
        net_sup = self._supervisor.net_supervisor
        status_colors = self._theme.DebugStatusColors.value
        for agv in self._supervisor.agvs:
            entry = self._entries.get(agv.id)
            if entry is None:
                continue
            values = entry.values
            status = agv.state.status
            color = status_colors.get(status, status_colors["other"])
            values["status"].setText(status)
            values["status"].setStyleSheet(f"color: {color}; font-size: 10px; background: transparent;")
            values["speed"].setText(f"{agv.motion_controller.current_velocity:.3f} / {agv.state.max_v:.3f} m/s")
            values["target_v"].setText(f"{agv.stage_pass.target_v:.3f} m/s")
            values["curve"].setText(f"{agv.state.current_curve_idx} / {max(0, len(agv.path)-1)}")
            values["t"].setText(f"{agv.state.current_t:.3f}")
            values["s"].setText(f"{agv.get_s():.2f} / {agv.coord.total:.2f} m")
            stage = net_sup.stages.get(agv.id) if net_sup is not None else None
            values["stage"].setText(stage.place if stage is not None else "—")
            values["held"].setText(_resources(agv.state.PH))
            values["request"].setText(_resources(agv.state.R - agv.state.PH))
            values["horizon"].setText(_metres(agv.horizon_s))

    def _refresh_net(self) -> None:
        sup = self._supervisor
        values = self._net_entry.values
        mmrs = sup.mmrs_net
        if mmrs is None:
            for value in values.values():
                value.setText("—")
                value.setToolTip("")
            values["verdict"].setText("no net")
            return

        net = mmrs.net
        net_sup = sup.net_supervisor
        values["verdict"].setText(sup.feasibility.verdict if sup.feasibility is not None else "—")
        values["verdict"].setToolTip(sup.feasibility.reason if sup.feasibility is not None else "")
        values["size"].setText(f"{len(net.places)} places, {len(net.transitions)} transitions")
        resources = mmrs.resources
        values["free"].setText(f"{sum(net.marking[r] for r in resources)} / {len(resources)}")
        if net_sup is None:
            values["queue"].setText("—")
            values["denials"].setText("—")
        else:
            values["queue"].setText(" → ".join(f"AGV {i}" for i in net_sup.requests) or "∅")
            values["denials"].setText(str(net_sup.safety_denials))
        if sup.control_method == ControlMethod.DYNAMIC:
            stats = sup.bypass.stats
            values["bypasses"].setText(f"{stats[ACCEPTED]} accepted / {stats['attempts']} tried")
        else:
            values["bypasses"].setText("—")
        violations = mmrs.invariant_violations()
        values["invariants"].setText("ok" if not violations else f"{len(violations)} violated")
        values["invariants"].setToolTip("\n".join(violations))

    def print_all_info(self) -> None:
        sup = self._supervisor
        mmrs = sup.mmrs_net
        net_sup = sup.net_supervisor
        sep = "=" * 60
        print(sep)
        print("SIMULATION STATE SNAPSHOT")
        print(sep)

        print(f"\n--- Petri net (control method {sup.control_method.name}) ---")
        if mmrs is None:
            print("  no net")
        else:
            net = mmrs.net
            if sup.feasibility is not None:
                reason = f" ({sup.feasibility.reason})" if sup.feasibility.reason else ""
                print(f"  verdict      : {sup.feasibility.verdict}{reason}")
            print(f"  size         : {len(net.places)} places, {len(net.transitions)} transitions")
            print(f"  marking      : {sorted(p for p in net.marking if net.marking[p])}")
            free = [r for r in mmrs.resources if net.marking[r]]
            print(f"  free         : {len(free)} / {len(mmrs.resources)}")
            if net_sup is not None:
                print("  requests     :")
                for robot_id in net_sup.requests:
                    name = net_sup.stages[robot_id].acquire
                    print(f"    AGV {robot_id}: {name} {_resources(net.transitions[name].data['resources'])}")
                print(f"  denials      : {net_sup.safety_denials}")
            violations = mmrs.invariant_violations()
            print(f"  invariants   : {'ok' if not violations else violations}")
            if sup.control_method == ControlMethod.DYNAMIC:
                print(f"  bypasses     : {dict(sup.bypass.stats)}")

        for agv in sup.agvs:
            print(f"\n--- AGV {agv.id} ---")
            print(f"  status       : {agv.state.status}")
            print(f"  position     : curve {agv.state.current_curve_idx}/{max(0, len(agv.path)-1)}, "
                  f"t={agv.state.current_t:.4f}, s={agv.get_s():.4f} / {agv.coord.total:.4f}")
            print(f"  speed        : {agv.motion_controller.current_velocity:.4f} / {agv.state.max_v:.4f} m/s")
            print(f"  target_v     : {agv.stage_pass.target_v:.4f} m/s")
            print(f"  horizon      : {_metres(agv.horizon_s)}")
            print(f"  held         : {_resources(agv.state.PH)}")
            print(f"  requested    : {_resources(agv.state.R - agv.state.PH)}")
            print(f"  path curves  : {len(agv.path)}")
            print(f"  path_lengths : {[f'{length:.3f}' for length in agv.coord.lengths]}")
            if mmrs is not None and agv.id in mmrs.routes:
                route = mmrs.routes[agv.id]
                if net_sup is not None:
                    print(f"  stage        : {net_sup.stages[agv.id].place}")
                print("  acquisitions :")
                for event in route.acquisitions:
                    print(f"    s={event.s:.3f}, entry={event.ref_s:.3f}: {_resources(event.resources)}")
                print("  releases     :")
                for event in route.releases:
                    print(f"    s={event.s:.3f}: {_resources(event.resources)}")
            print("  path_sectors :")
            for ci in sorted(agv.path_sectors):
                for s in agv.path_sectors[ci]:
                    print(f"    curve {ci}: [{s.t_l[0]:.4f}, {s.t_u[0]:.4f}] res={s.resource_ids}")

        print(sep)

    def _style_entries(self) -> None:
        neutral = self._theme.DebugStatusColors.value["other"]
        for entry in (self._net_entry, *self._entries.values()):
            entry.box.setStyleSheet(self._theme.DebugGroupBox(entry.color or neutral))
            for key in entry.keys:
                key.setStyleSheet(self._theme.DebugKeyLabel.value)
            for name, value in entry.values.items():
                if name != "status":
                    value.setStyleSheet(self._theme.DebugValueLabel.value)

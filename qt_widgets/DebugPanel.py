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

from control.StageTransitionControl import StageTransitionControl
from utils.StyleSheetLight import StyleSheetLight


@dataclass
class _AgvEntry:
    box: QGroupBox
    color: str
    keys: list[QLabel]
    values: dict[str, QLabel]


class DebugPanel(QFrame):

    _ROWS = (
        ("status", "status"),
        ("speed", "speed"),
        ("target_v", "target v"),
        ("curve", "curve"),
        ("t", "t"),
        ("ph", "PH"),
        ("r", "R"),
    )

    def __init__(self, supervisor: StageTransitionControl) -> None:
        super().__init__()
        self._supervisor = supervisor
        self._theme = StyleSheetLight
        self._entries: dict[int, _AgvEntry] = {}

        self.setFixedWidth(230)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(4)

        self._title = QLabel("AGV Debug")
        self._title.setAlignment(Qt.AlignCenter)
        outer.addWidget(self._title)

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

    def init_robot_entries(self) -> None:
        while self._entries_layout.count() > 1:
            item = self._entries_layout.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()
        self._entries = {}

        for agv in self._supervisor.agvs:
            box = QGroupBox(f"AGV {agv.id}")
            grid = QGridLayout(box)
            grid.setSpacing(2)
            grid.setContentsMargins(6, 14, 6, 6)
            grid.setColumnStretch(1, 1)

            keys = []
            values = {}
            for row, (name, key_text) in enumerate(self._ROWS):
                key = QLabel(key_text)
                value = QLabel("—")
                value.setWordWrap(True)
                grid.addWidget(key, row, 0, Qt.AlignTop)
                grid.addWidget(value, row, 1)
                keys.append(key)
                values[name] = value

            values["status"].setStyleSheet(self._theme.DebugValueLabel.value)

            self._entries_layout.insertWidget(self._entries_layout.count() - 1, box)
            self._entries[agv.id] = _AgvEntry(box, agv.path_color, keys, values)

        self._style_entries()
        self._timer.start()

    def refresh(self) -> None:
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
            values["speed"].setText(f"{agv.motion_controller.current_velocity:.3f} / {agv.state.max_v} m/s")
            values["target_v"].setText(f"{agv.stage_pass.target_v:.3f} m/s")
            values["curve"].setText(f"{agv.state.current_curve_idx} / {max(0, len(agv.path)-1)}")
            values["t"].setText(f"{agv.state.current_t:.3f}")
            values["ph"].setText(str(sorted(agv.state.PH)) if agv.state.PH else "∅")
            values["r"].setText(str(sorted(agv.state.R)) if agv.state.R else "∅")

    def print_all_info(self) -> None:
        sup = self._supervisor
        sep = "=" * 60
        print(sep)
        print("SIMULATION STATE SNAPSHOT")
        print(sep)

        for agv in sup.agvs:
            print(f"\n--- AGV {agv.id} ---")
            print(f"  status       : {agv.state.status}")
            print(f"  position     : curve {agv.state.current_curve_idx}/{max(0, len(agv.path)-1)}, t={agv.state.current_t:.4f}")
            print(f"  speed        : {agv.motion_controller.current_velocity:.4f} / {agv.state.max_v} m/s")
            print(f"  target_v     : {agv.stage_pass.target_v:.4f} m/s")
            print(f"  PH (owned)   : {sorted(agv.state.PH) if agv.state.PH else '∅'}")
            print(f"  R  (requested): {sorted(agv.state.R) if agv.state.R else '∅'}")
            print(f"  path curves  : {len(agv.path)}")
            print(f"  path_lengths : {[f'{l:.3f}' for l in agv.path_lengths]}")
            print(f"  path_sectors :")
            for ci in sorted(agv.path_sectors):
                for s in agv.path_sectors[ci]:
                    kind = "private" if s.is_private else "collision"
                    tc = f", t_critical={s.t_critical:.4f}" if s.t_critical is not None else ""
                    tq = f", t_query={s.t_query:.4f}" if s.t_query is not None else ""
                    print(f"    curve {ci}: [{s.t_l[0]:.4f}, {s.t_u[0]:.4f}] {kind} res={s.resource_ids}{tq}{tc}")

        print(f"\n--- Resources ({len(sup.ram.global_resources)}) ---")
        for res_id, res in sup.ram.global_resources.items():
            print(f"  {res_id}")
            print(f"    priority_list: {res.priority_list}")

        print(f"\n--- Private sectors per AGV ---")
        for agv_id, curves in sup.ram.private_resources.items():
            print(f"  AGV {agv_id}:")
            for ci, sectors in curves.items():
                for s in sectors:
                    print(f"    curve {ci}: [{s.t_l[0]:.4f}, {s.t_u[0]:.4f}]")

        print(sep)

    def _style_entries(self) -> None:
        for entry in self._entries.values():
            entry.box.setStyleSheet(self._theme.DebugGroupBox(entry.color))
            for key in entry.keys:
                key.setStyleSheet(self._theme.DebugKeyLabel.value)
            for name, value in entry.values.items():
                if name != "status":
                    value.setStyleSheet(self._theme.DebugValueLabel.value)

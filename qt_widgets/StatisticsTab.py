from enum import Enum

from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (
    QGridLayout,
    QGroupBox,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from control.StageTransitionControl import StageTransitionControl
from utils.StyleSheetLight import StyleSheetLight


class StatisticsTab(QWidget):

    all_finished = pyqtSignal()

    def __init__(self, supervisor: StageTransitionControl) -> None:
        super().__init__()
        self._supervisor = supervisor
        self._theme = StyleSheetLight

        self._is_simulation_running = False
        self._agv_time_labels = {}

        self._display_timer = QTimer(self)
        self._display_timer.setInterval(100)
        self._display_timer.timeout.connect(self._update_time_display)

        self._create_layout()
        self.apply_theme(StyleSheetLight)

    def _create_layout(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(15)

        # === SYSTEM TIME SECTION ===
        self._system_group = QGroupBox("System Time")
        system_layout = QVBoxLayout(self._system_group)

        self._system_time_label = QLabel("Total time: 0.00 s")
        self._system_time_label.setAlignment(Qt.AlignCenter)
        system_layout.addWidget(self._system_time_label)

        self._system_status_label = QLabel("Status: Not started")
        self._system_status_label.setAlignment(Qt.AlignCenter)
        system_layout.addWidget(self._system_status_label)

        layout.addWidget(self._system_group)

        # === ROBOT TIMES SECTION ===
        self._robots_group = QGroupBox("Robot Times")

        # The main layout for the GroupBox
        group_main_layout = QVBoxLayout(self._robots_group)
        group_main_layout.setContentsMargins(15, 15, 15, 15)
        group_main_layout.setSpacing(5)

        # 1. Static Headers Grid (Stays fixed at the top of the group box)
        headers_layout = QGridLayout()
        headers_layout.setSpacing(10)
        headers_layout.setContentsMargins(0, 0, 8, 0)  # right margin matches scrollbar width
        self._header_labels = []
        for col, header in enumerate(["Robot", "Status", "Time"]):
            label = QLabel(header)
            label.setAlignment(Qt.AlignCenter)
            self._header_labels.append(label)
            headers_layout.addWidget(label, 0, col)
            headers_layout.setColumnStretch(col, 1)
        group_main_layout.addLayout(headers_layout)

        # 2. Scroll Area (Only the rows list will scroll)
        robots_scroll = QScrollArea()
        robots_scroll.setWidgetResizable(True)
        robots_scroll.setStyleSheet(
            "QScrollArea { border: none; background: transparent; } "
            "QScrollBar:vertical { width: 8px; }"
        )

        # 3. Container Widget inside the Scroll Area
        scroll_container = QWidget()
        scroll_container.setStyleSheet("background: transparent;")

        # This layout holds your dynamic robot rows tightly packed
        self._robots_list_layout = QVBoxLayout(scroll_container)
        self._robots_list_layout.setContentsMargins(0, 5, 0, 0)
        self._robots_list_layout.setSpacing(8) # Controls the small gap between entries

        self._add_no_robots_label()

        robots_scroll.setWidget(scroll_container)
        group_main_layout.addWidget(robots_scroll)

        # Add the entire Group Box to the main tab layout
        # Giving it a stretch factor of 1 allows the GroupBox itself to fill the rest of the screen
        layout.addWidget(self._robots_group, 1)

    def _add_no_robots_label(self) -> None:
        # Default placeholder item
        no_robots_label = QLabel("No robots loaded")
        no_robots_label.setStyleSheet("color: #888888; font-style: italic;")
        no_robots_label.setAlignment(Qt.AlignCenter)
        self._robots_list_layout.addWidget(no_robots_label)

        # CRITICAL: This spacer pushes all active items to the absolute top of the scroll container
        self._robots_list_layout.addStretch(1)

    def apply_theme(self, theme: type[Enum]) -> None:
        self._theme = theme
        self._system_group.setStyleSheet(theme.QGroupBoxStatistics.value)
        self._robots_group.setStyleSheet(theme.QGroupBoxStatistics.value)
        for label in self._header_labels:
            label.setStyleSheet(theme.StatsHeaderLabel.value)
        self._system_time_label.setStyleSheet(theme.TimeLabel(large=True))
        self._style_system_status()
        for labels in self._agv_time_labels.values():
            self._style_status(labels["status"])
            labels["time"].setStyleSheet(self._time_style())

    def init_robot_rows(self) -> None:
        # Clear all existing items (robot rows, the placeholder, and the trailing stretch)
        while self._robots_list_layout.count() > 0:
            item = self._robots_list_layout.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()

        self._agv_time_labels = {}

        agvs = self._supervisor.agvs
        if not agvs:
            self._add_no_robots_label()
            return

        for agv in agvs:
            row_widget = QWidget()
            row_widget.setStyleSheet("background: transparent;")
            row_layout = QGridLayout(row_widget)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(10)
            for c in range(3):
                row_layout.setColumnStretch(c, 1)

            name_label = QLabel(f"AGV {agv.id}")
            name_label.setStyleSheet(f"color: {agv.path_color}; font-weight: bold; font-size: 14px;")
            name_label.setAlignment(Qt.AlignCenter)
            row_layout.addWidget(name_label, 0, 0)

            status_label = QLabel()
            self._set_status(status_label, "Waiting", "StatsNotStartedColor")
            status_label.setAlignment(Qt.AlignCenter)
            row_layout.addWidget(status_label, 0, 1)

            time_label = QLabel("0.00 s")
            time_label.setStyleSheet(self._time_style())
            time_label.setAlignment(Qt.AlignCenter)
            row_layout.addWidget(time_label, 0, 2)

            self._robots_list_layout.addWidget(row_widget)

            self._agv_time_labels[agv.id] = {
                "name": name_label,
                "status": status_label,
                "time": time_label,
            }

        # Push all rows to the top of the scroll container
        self._robots_list_layout.addStretch(1)

    def start_timing(self) -> None:
        self._is_simulation_running = True
        self._display_timer.start()

    def stop_timing(self) -> None:
        if not self._is_simulation_running:
            return

        self._is_simulation_running = False
        self._display_timer.stop()
        self._show_times()

        self._set_system_status("Status: Paused", "StatsWaitingColor")

    def reset_timing(self) -> None:
        self._is_simulation_running = False
        self._display_timer.stop()

        self._system_time_label.setText("Total time: 0.00 s")
        self._set_system_status("Status: Not started", None)

        for labels in self._agv_time_labels.values():
            self._set_status(labels["status"], "Waiting", "StatsNotStartedColor")
            labels["time"].setText("0.00 s")

    def _show_times(self) -> None:
        """Simulated times: the clock of the run and the time each robot reached its goal."""
        sup = self._supervisor
        self._system_time_label.setText(f"Total time: {sup.sim_time:.2f} s")

        for agv in sup.agvs:
            labels = self._agv_time_labels.get(agv.id)
            if not labels:
                continue

            finish = sup.finish_times.get(agv.id)
            labels["time"].setText(f"{sup.sim_time if finish is None else finish:.2f} s")
            if finish is not None:
                self._set_status(labels["status"], "Finished", "StatsTimeColor")
            elif agv.state.status == "running":
                self._set_status(labels["status"], "Running", "StatsRunningColor")
            elif agv.state.status == "iddling":
                self._set_status(labels["status"], "Waiting", "StatsWaitingColor")

    def _update_time_display(self) -> None:
        if not self._is_simulation_running:
            return

        self._show_times()

        sup = self._supervisor
        if sup.agvs and all(agv.id in sup.finish_times for agv in sup.agvs):
            self.stop_timing()
            self._set_system_status("Status: All robots finished", "StatsTimeColor")
            self.all_finished.emit()
        else:
            self._set_system_status("Status: Running", "StatsRunningColor")

    def _time_style(self) -> str:
        return f"color: {self._theme.StatsTimeColor.value}; font-size: 14px; font-weight: bold;"

    def _set_status(self, label: QLabel, text: str, color_key: str) -> None:
        label.setText(text)
        label.setProperty("color_key", color_key)
        self._style_status(label)

    def _style_status(self, label: QLabel) -> None:
        color = self._theme[label.property("color_key")].value
        label.setStyleSheet(f"color: {color}; font-size: 14px;")

    def _set_system_status(self, text: str, color_key: str | None) -> None:
        self._system_status_label.setText(text)
        self._system_status_label.setProperty("color_key", color_key)
        self._style_system_status()

    def _style_system_status(self) -> None:
        if self._system_status_label.property("color_key") is None:
            self._system_status_label.setStyleSheet(self._theme.StatusLabel.value)
        else:
            self._style_status(self._system_status_label)

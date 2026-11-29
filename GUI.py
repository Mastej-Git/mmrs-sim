from PyQt5.QtWidgets import (
    QApplication,
    QMainWindow,
    QTabWidget,
    QWidget,
    QVBoxLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QGridLayout,
    QGroupBox,
    QScrollArea,
    QPushButton,
)
from PyQt5.QtCore import QTimer, Qt
from utils.StyleSheetDark import StyleSheetDark
from utils.StyleSheetLight import StyleSheetLight

from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
from qt_widgets.BezierTab import BezierTab
from qt_widgets.SectorBoundaryTab import SectorBoundaryTab
from qt_widgets.PathStepsTab import PathStepsTab
from qt_widgets.IllustrationTab import IllustrationTab
from qt_widgets.DeCasteljauTab import DeCasteljauTab
from qt_widgets.ControlPanel import ControlPanel
from qt_widgets.Visualizer import Visualizer
from control.StageTransitionControl import ControlMethod
from utils.YamlAGVLoader import YamlAGVLoader
from utils.FileDialog import FileDialog
from utils.MapLoader import MapLoader
import time


class GUI(QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("MMRS Simulator")
        # self.setGeometry(100, 100, 1200, 800)
        self.showMaximized()

        self.theme = StyleSheetLight

        self.simulation_start_time = None
        self.simulation_elapsed_time = 0.0
        self.is_simulation_running = False
        
        self.agv_times = {}
        self.numb_of_sect = 0

        self._update_timer = QTimer(self)
        self._update_timer.setInterval(40)
        self._update_timer.timeout.connect(self._on_update_tick)

        self._time_display_timer = QTimer(self)
        self._time_display_timer.setInterval(100)
        self._time_display_timer.timeout.connect(self._update_time_display)

        self._debug_timer = QTimer(self)
        self._debug_timer.setInterval(100)
        self._debug_timer.timeout.connect(self._update_debug_panel)

        self.agv_debug_labels = {}
        self._debug_entries = []

        self.central_widget = QFrame()

        layout = QHBoxLayout(self.central_widget)

        self.debug_panel = self._create_debug_panel()
        layout.addWidget(self.debug_panel)

        self.tabs = QTabWidget()
        self.tabs.tabBar().setExpanding(True)

        self.tab1 = QWidget()
        self.tab2 = QWidget()
        self.tab3 = QWidget()
        self.tab4 = QWidget()
        self.tab5 = QWidget()
        self.tab6 = QWidget()
        self.tabs.addTab(self.tab1, "Simulation")
        self.tabs.addTab(self.tab2, "Statistics")
        # self.tabs.addTab(self.tab3, "Bezier Editor")
        # self.tabs.addTab(self.tab4, "Sector Boundary")
        # self.tabs.addTab(self.tab5, "Path Steps")
        # self.tabs.addTab(self.tab6, "Illustrations")

        self.visualizer = Visualizer(self, width=5, height=4, dpi=100)
        self.yaml_agv_loader = YamlAGVLoader()
        self.file_dialog = FileDialog()
        self.map_loader = MapLoader()

        self.agv_time_labels = {}
        self.system_time_label = None

        self._create_tabs_content()

        layout.addWidget(self.tabs, 1)
        self.control_panel = ControlPanel()
        self.control_panel.assign_btn_connect_fns([
            self._on_run_clicked,
            self._on_pause_clicked,
            self._on_reset_clicked,
            self._on_show_paths_clicked,
            self._on_show_mpoints_clicked,
            self._on_show_lines_clicked,
            self._on_show_coll_sect_clicked,
            self._on_show_one_coll_sect_clicked,
            self._on_show_all_clicked,
            self._on_load_pure_agvs_clicked,
            self._on_load_agv_with_map_clicked
        ])
        self.control_panel.assign_control_method_connect_fn(self._on_control_method_changed)
        self.control_panel.assign_theme_toggle_connect_fn(self._on_theme_toggle_clicked)
        self._on_control_method_changed(self.control_panel.selected_control_method())
        layout.addWidget(self.control_panel.upper_panel)
        self.setCentralWidget(self.central_widget)

        self._apply_theme()

    def _on_theme_toggle_clicked(self) -> None:
        self.theme = StyleSheetDark if self.theme is StyleSheetLight else StyleSheetLight
        self._apply_theme()

    def _apply_theme(self) -> None:
        theme = self.theme

        QApplication.instance().setStyleSheet(theme.App.value)
        self.central_widget.setStyleSheet(theme.CentralWidget.value)
        self.tabs.setStyleSheet(theme.Tab.value)
        self.control_panel.apply_theme(theme)

        # Debug panel
        self.debug_panel.setStyleSheet(theme.DebugPanel.value)
        self._debug_title.setStyleSheet(theme.DebugTitle.value)
        self._btn_print_info.setStyleSheet(theme.QPushButton.value)
        self._style_debug_entries()
        self._update_debug_panel()  # recolour the status labels right away

        # Simulation tab
        self.sim_toolbar.setStyleSheet(theme.Toolbar.value)
        self._refresh_toolbar_icons()

        # Statistics tab
        self.system_group.setStyleSheet(theme.QGroupBoxStatistics.value)
        self.robots_group.setStyleSheet(theme.QGroupBoxStatistics.value)
        for label in self._stats_header_labels:
            label.setStyleSheet(theme.StatsHeaderLabel.value)
        self.system_time_label.setStyleSheet(theme.TimeLabel(large=True))
        self._style_system_status()
        for labels in self.agv_time_labels.values():
            self._style_stats_status(labels["status"])
            labels["time"].setStyleSheet(self._stats_time_style())

    def _stats_time_style(self) -> str:
        return f"color: {self.theme.StatsTimeColor.value}; font-size: 14px; font-weight: bold;"

    def _set_stats_status(self, label: QLabel, text: str, color_key: str) -> None:
        # color_key names a StyleSheet member (e.g. "StatsWaitingColor"). It is
        # stored on the label so the colour can be refreshed on theme change.
        label.setText(text)
        label.setProperty("color_key", color_key)
        self._style_stats_status(label)

    def _style_stats_status(self, label: QLabel) -> None:
        color = self.theme[label.property("color_key")].value
        label.setStyleSheet(f"color: {color}; font-size: 14px;")

    def _set_system_status(self, text: str, color_key: str | None) -> None:
        # color_key None means "Not started", which uses the StatusLabel style.
        self.system_status_label.setText(text)
        self.system_status_label.setProperty("color_key", color_key)
        self._style_system_status()

    def _style_system_status(self) -> None:
        if self.system_status_label.property("color_key") is None:
            self.system_status_label.setStyleSheet(self.theme.StatusLabel.value)
        else:
            self._style_stats_status(self.system_status_label)

    def _style_debug_entries(self) -> None:
        for entry in self._debug_entries:
            entry["box"].setStyleSheet(self.theme.DebugGroupBox(entry["color"]))
            for key_lbl in entry["keys"]:
                key_lbl.setStyleSheet(self.theme.DebugKeyLabel.value)
            for val_lbl in entry["values"]:
                val_lbl.setStyleSheet(self.theme.DebugValueLabel.value)

    def _refresh_toolbar_icons(self) -> None:
        tb = self.sim_toolbar
        tb.ensurePolished()
        images = {text: image for text, _, image, _ in tb.toolitems if text is not None}
        for action in tb.actions():
            image = images.get(action.text())
            if image is not None:
                action.setIcon(tb._icon(image + ".png"))

    def _create_debug_panel(self) -> QFrame:
        panel = QFrame()
        panel.setFixedWidth(230)

        outer = QVBoxLayout(panel)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(4)

        self._debug_title = QLabel("AGV Debug")
        self._debug_title.setAlignment(Qt.AlignCenter)
        outer.addWidget(self._debug_title)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; } QScrollBar:vertical { width: 6px; }")

        self._debug_content = QWidget()
        self._debug_content.setStyleSheet("background: transparent;")
        self._debug_entries_layout = QVBoxLayout(self._debug_content)
        self._debug_entries_layout.setSpacing(8)
        self._debug_entries_layout.setContentsMargins(0, 0, 0, 0)
        self._debug_entries_layout.addStretch(1)

        scroll.setWidget(self._debug_content)
        outer.addWidget(scroll)

        self._btn_print_info = QPushButton("Print All Info")
        self._btn_print_info.setFixedHeight(28)
        self._btn_print_info.clicked.connect(self._on_print_all_info)
        outer.addWidget(self._btn_print_info)

        return panel

    def _init_debug_labels(self) -> None:
        while self._debug_entries_layout.count() > 1:
            item = self._debug_entries_layout.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()
        self.agv_debug_labels = {}
        self._debug_entries = []

        for agv in self.visualizer.supervisor.agvs:
            box = QGroupBox(f"AGV {agv.id}")
            bl = QGridLayout(box)
            bl.setSpacing(2)
            bl.setContentsMargins(6, 14, 6, 6)
            bl.setColumnStretch(1, 1)

            key_labels = []

            def row(key_text, grid, r):
                key = QLabel(key_text)
                val = QLabel("—")
                val.setWordWrap(True)
                grid.addWidget(key, r, 0, Qt.AlignTop)
                grid.addWidget(val, r, 1)
                key_labels.append(key)
                return val

            status_lbl  = row("status",   bl, 0)
            speed_lbl   = row("speed",    bl, 1)
            target_lbl  = row("target v", bl, 2)
            curve_lbl   = row("curve",    bl, 3)
            t_lbl       = row("t",        bl, 4)
            ph_lbl      = row("PH",       bl, 5)
            r_lbl       = row("R",        bl, 6)

            status_lbl.setStyleSheet(self.theme.DebugValueLabel.value)

            self._debug_entries_layout.insertWidget(
                self._debug_entries_layout.count() - 1, box
            )
            self.agv_debug_labels[agv.id] = {
                "status": status_lbl, "speed": speed_lbl, "target_v": target_lbl,
                "curve": curve_lbl, "t": t_lbl, "ph": ph_lbl, "r": r_lbl,
            }
            self._debug_entries.append({
                "box": box,
                "color": agv.path_color,
                "keys": key_labels,
                "values": [speed_lbl, target_lbl, curve_lbl, t_lbl, ph_lbl, r_lbl],
            })

        self._style_debug_entries()
        self._debug_timer.start()

    def _update_debug_panel(self) -> None:
        if not hasattr(self, 'visualizer') or not self.visualizer.supervisor:
            return
        status_colors = self.theme.DebugStatusColors.value
        for agv in self.visualizer.supervisor.agvs:
            lbls = self.agv_debug_labels.get(agv.id)
            if not lbls:
                continue
            st = agv.state.status
            color = status_colors.get(st, status_colors["other"])
            lbls["status"].setText(st)
            lbls["status"].setStyleSheet(f"color: {color}; font-size: 10px; background: transparent;")
            lbls["speed"].setText(f"{agv.motion_controller.current_velocity:.3f} / {agv.state.max_v} m/s")
            lbls["target_v"].setText(f"{agv.stage_pass.target_v:.3f} m/s")
            lbls["curve"].setText(f"{agv.state.current_curve_idx} / {max(0, len(agv.path)-1)}")
            lbls["t"].setText(f"{agv.state.current_t:.3f}")
            lbls["ph"].setText(str(sorted(agv.state.PH)) if agv.state.PH else "∅")
            lbls["r"].setText(str(sorted(agv.state.R)) if agv.state.R else "∅")

    def _on_print_all_info(self) -> None:
        sup = self.visualizer.supervisor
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

    def _create_tabs_content(self) -> None:
        self._create_simulation_tab()
        self._create_time_stats_tab()
        self._create_bezier_tab()
        self._create_sector_boundary_tab()
        self._create_path_steps_tab()
        self._create_illustration_tab()

    def _create_simulation_tab(self) -> None:
        layout1 = QVBoxLayout()
        self.sim_toolbar = NavigationToolbar2QT(self.visualizer, self.tab1)
        layout1.addWidget(self.sim_toolbar)
        layout1.addWidget(self.visualizer)
        self.tab1.setLayout(layout1)

    def _create_time_stats_tab(self) -> None:
        layout2 = QVBoxLayout()
        layout2.setContentsMargins(20, 20, 20, 20)
        layout2.setSpacing(15)

        # === SYSTEM TIME SECTION ===
        self.system_group = QGroupBox("System Time")
        system_layout = QVBoxLayout(self.system_group)

        self.system_time_label = QLabel("Total time: 0.00 s")
        self.system_time_label.setAlignment(Qt.AlignCenter)
        system_layout.addWidget(self.system_time_label)

        self.system_status_label = QLabel("Status: Not started")
        self.system_status_label.setAlignment(Qt.AlignCenter)
        system_layout.addWidget(self.system_status_label)

        layout2.addWidget(self.system_group)

        # === ROBOT TIMES SECTION ===
        self.robots_group = QGroupBox("Robot Times")

        # The main layout for the GroupBox
        group_main_layout = QVBoxLayout(self.robots_group)
        group_main_layout.setContentsMargins(15, 15, 15, 15)
        group_main_layout.setSpacing(5)

        # 1. Static Headers Grid (Stays fixed at the top of the group box)
        headers_layout = QGridLayout()
        headers_layout.setSpacing(10)
        headers_layout.setContentsMargins(0, 0, 8, 0)  # right margin matches scrollbar width
        headers = ["Robot", "Status", "Time"]
        self._stats_header_labels = []
        for col, header in enumerate(headers):
            label = QLabel(header)
            label.setAlignment(Qt.AlignCenter)
            self._stats_header_labels.append(label)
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
        self.robots_list_layout = QVBoxLayout(scroll_container)
        self.robots_list_layout.setContentsMargins(0, 5, 0, 0)
        self.robots_list_layout.setSpacing(8) # Controls the small gap between entries

        # Default placeholder item
        self.no_robots_label = QLabel("No robots loaded")
        self.no_robots_label.setStyleSheet("color: #888888; font-style: italic;")
        self.no_robots_label.setAlignment(Qt.AlignCenter)
        self.robots_list_layout.addWidget(self.no_robots_label)

        # CRITICAL: This spacer pushes all active items to the absolute top of the scroll container
        self.robots_list_layout.addStretch(1)

        robots_scroll.setWidget(scroll_container)
        group_main_layout.addWidget(robots_scroll)

        # Add the entire Group Box to the main tab layout
        # Giving it a stretch factor of 1 allows the GroupBox itself to fill the rest of the screen
        layout2.addWidget(self.robots_group, 1)

        self.tab2.setLayout(layout2)

    def _init_robot_time_labels(self) -> None:
        # Clear all existing items (robot rows, the placeholder, and the trailing stretch)
        while self.robots_list_layout.count() > 0:
            item = self.robots_list_layout.takeAt(0)
            if item and item.widget():
                item.widget().deleteLater()

        self.agv_time_labels = {}
        self.agv_times = {}

        agvs = self.visualizer.supervisor.agvs

        if not agvs:
            self.no_robots_label = QLabel("No robots loaded")
            self.no_robots_label.setStyleSheet("color: #888888; font-style: italic;")
            self.no_robots_label.setAlignment(Qt.AlignCenter)
            self.robots_list_layout.addWidget(self.no_robots_label)
            self.robots_list_layout.addStretch(1)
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
            self._set_stats_status(status_label, "Waiting", "StatsNotStartedColor")
            status_label.setAlignment(Qt.AlignCenter)
            row_layout.addWidget(status_label, 0, 1)

            time_label = QLabel("0.00 s")
            time_label.setStyleSheet(self._stats_time_style())
            time_label.setAlignment(Qt.AlignCenter)
            row_layout.addWidget(time_label, 0, 2)

            self.robots_list_layout.addWidget(row_widget)

            self.agv_time_labels[agv.id] = {
                "name": name_label,
                "status": status_label,
                "time": time_label
            }

            self.agv_times[agv.id] = {
                "start": None,
                "end": None,
                "elapsed": 0.0,
                "finished": False
            }

        # Push all rows to the top of the scroll container
        self.robots_list_layout.addStretch(1)

    def _update_time_display(self) -> None:
        if not self.is_simulation_running:
            return

        current_time = time.time()
        
        elapsed = self.simulation_elapsed_time + (current_time - self.simulation_start_time)
        self.system_time_label.setText(f"Total time: {elapsed:.2f} s")

        for agv in self.visualizer.supervisor.agvs:
            agv_id = agv.id
            if agv_id not in self.agv_times:
                continue

            agv_data = self.agv_times[agv_id]
            labels = self.agv_time_labels.get(agv_id)
            
            if not labels:
                continue

            if agv.state.status == "finished" and not agv_data["finished"]:
                agv_data["finished"] = True
                agv_data["end"] = current_time
                agv_data["elapsed"] = agv_data["elapsed"] + (current_time - agv_data["start"]) if agv_data["start"] else 0.0
                self._set_stats_status(labels["status"], "Finished", "StatsTimeColor")
                labels["time"].setText(f"{agv_data['elapsed']:.2f} s")
                
            elif not agv_data["finished"]:
                if agv_data["start"]:
                    current_elapsed = agv_data["elapsed"] + (current_time - agv_data["start"])
                    labels["time"].setText(f"{current_elapsed:.2f} s")
                
                if agv.state.status == "running":
                    self._set_stats_status(labels["status"], "Running", "StatsRunningColor")
                elif agv.state.status == "iddling":
                    self._set_stats_status(labels["status"], "Waiting", "StatsWaitingColor")

        all_finished = all(
            self.agv_times[agv.id]["finished"] 
            for agv in self.visualizer.supervisor.agvs 
            if agv.id in self.agv_times
        )
        
        if all_finished and self.visualizer.supervisor.agvs:
            self._stop_timing()
            self._set_system_status("Status: All robots finished", "StatsTimeColor")
            self._on_pause_clicked()
            self.control_panel.btn_run.setEnabled(False)

        else:
            self._set_system_status("Status: Running", "StatsRunningColor")

    def _start_timing(self) -> None:
        current_time = time.time()
        self.simulation_start_time = current_time
        self.is_simulation_running = True
        
        for agv in self.visualizer.supervisor.agvs:
            if agv.id in self.agv_times and not self.agv_times[agv.id]["finished"]:
                if self.agv_times[agv.id]["start"] is None:
                    self.agv_times[agv.id]["start"] = current_time
                else:
                    self.agv_times[agv.id]["start"] = current_time

        self._time_display_timer.start()

    def _stop_timing(self) -> None:
        if not self.is_simulation_running:
            return

        current_time = time.time()
        
        self.simulation_elapsed_time += (current_time - self.simulation_start_time)
        
        for agv in self.visualizer.supervisor.agvs:
            if agv.id in self.agv_times and not self.agv_times[agv.id]["finished"]:
                if self.agv_times[agv.id]["start"]:
                    self.agv_times[agv.id]["elapsed"] += (current_time - self.agv_times[agv.id]["start"])
                    self.agv_times[agv.id]["start"] = None

        self.is_simulation_running = False
        self._time_display_timer.stop()
        
        self._set_system_status("Status: Paused", "StatsWaitingColor")

    def _reset_timing(self) -> None:
        self.simulation_start_time = None
        self.simulation_elapsed_time = 0.0
        self.is_simulation_running = False
        self._time_display_timer.stop()
        self._debug_timer.start()

        self.system_time_label.setText("Total time: 0.00 s")
        self._set_system_status("Status: Not started", None)

        for agv_id, data in self.agv_times.items():
            data["start"] = None
            data["end"] = None
            data["elapsed"] = 0.0
            data["finished"] = False
            
            if agv_id in self.agv_time_labels:
                labels = self.agv_time_labels[agv_id]
                self._set_stats_status(labels["status"], "Waiting", "StatsNotStartedColor")
                labels["time"].setText("0.00 s")

    def _on_control_method_changed(self, method_id: int) -> None:
        self.visualizer.supervisor.set_control_method(ControlMethod(method_id))

    def _on_run_clicked(self) -> None:
        self.control_panel.btn_run.setEnabled(False)
        self.control_panel.btn_pause.setEnabled(True)

        self.visualizer.timer.start(50)
        self.visualizer.simulation_f = True
        
        self._start_timing()

    def _on_pause_clicked(self) -> None:
        self.control_panel.btn_run.setEnabled(True)
        self.control_panel.btn_pause.setEnabled(False)

        self.visualizer.timer.stop()
        self.visualizer.simulation_f = False
        
        self._stop_timing()

    def _on_reset_clicked(self) -> None:
        self.control_panel.btn_run.setEnabled(True)
        self.control_panel.btn_pause.setEnabled(False)
        self.visualizer.reset_simulation()
        
        self._reset_timing()

    def _on_show_paths_clicked(self) -> None:
        if self.control_panel.btn_show_paths.isChecked():
            self.control_panel.btn_show_paths.setText("Hide Paths")
            for i in range(self.visualizer.supervisor.get_agvs_number()):
                self.visualizer.draw_curve(i)
        else:
            self.control_panel.btn_show_paths.setText("Show Paths")
            self.visualizer.remove_curves()
        self.visualizer.draw()

    def _on_show_mpoints_clicked(self) -> None:
        if self.control_panel.btn_show_points.isChecked():
            self.control_panel.btn_show_points.setText("Hide Points")
            for i in range(self.visualizer.supervisor.get_agvs_number()):
                self.visualizer.draw_middle_points(i)
        else:
            self.control_panel.btn_show_points.setText("Show Points")
            self.visualizer.remove_middle_points()
        self.visualizer.draw()

    def _on_show_lines_clicked(self) -> None:
        if self.control_panel.btn_show_lines.isChecked():
            self.control_panel.btn_show_lines.setText("Hide Lines")
            for i in range(self.visualizer.supervisor.get_agvs_number()):
                self.visualizer.draw_add_lines(i)
        else:
            self.control_panel.btn_show_lines.setText("Show Lines")
            self.visualizer.remove_lines()
        self.visualizer.draw()

    def _on_show_coll_sect_clicked(self) -> None:
        if self.control_panel.btn_det_col_sec.isChecked():
            self.control_panel.btn_det_col_sec.setText("Hide Coll Sectors")
            self.visualizer.draw_coll_sectors()
        else:
            self.control_panel.btn_det_col_sec.setText("Show Coll Sectors")
            self.visualizer.remove_coll_sectors()
            self.numb_of_sect = 0
        self.visualizer.draw()

    def _on_show_one_coll_sect_clicked(self) -> None:
        self.numb_of_sect += 1
        self.visualizer.draw_next_coll_sector(self.numb_of_sect)
        self.visualizer.draw()

    def _on_show_all_clicked(self) -> None:
        if self.control_panel.btn_show_all.isChecked():
            self.control_panel.btn_show_paths.setCheckable(False)
            self.control_panel.btn_show_points.setCheckable(False)
            self.control_panel.btn_show_lines.setCheckable(False)
            self.control_panel.btn_det_col_sec.setCheckable(False)
            self.control_panel.btn_show_paths.setText("Hide Paths")
            self.control_panel.btn_show_points.setText("Hide Points")
            self.control_panel.btn_show_lines.setText("Hide Lines")
            self.control_panel.btn_det_col_sec.setText("Hide Coll Sectors")
            self.control_panel.btn_show_all.setText("Hide All")
            for i in range(self.visualizer.supervisor.get_agvs_number()):
                self.visualizer.draw_curve(i)
                self.visualizer.draw_middle_points(i)
                self.visualizer.draw_add_lines(i)
                self.visualizer.draw_coll_sectors()
        else:
            self.control_panel.btn_show_paths.setCheckable(True)
            self.control_panel.btn_show_points.setCheckable(True)
            self.control_panel.btn_show_lines.setCheckable(True)
            self.control_panel.btn_det_col_sec.setCheckable(True)
            self.control_panel.btn_show_paths.setText("Show Paths")
            self.control_panel.btn_show_points.setText("Show Points")
            self.control_panel.btn_show_lines.setText("Show Lines")
            self.control_panel.btn_det_col_sec.setText("Show Coll Sectors")
            self.control_panel.btn_show_all.setText("Show All")
            self.visualizer.remove_curves()
            self.visualizer.remove_middle_points()
            self.visualizer.remove_lines()
            self.visualizer.remove_coll_sectors()
            self.numb_of_sect = 0
        self.visualizer.draw()

    def _on_load_agvs_and_map(self, with_map: bool) -> None:

        self.visualizer.reset_visualizer()
        self.visualizer.supervisor.reset_supervisor()

        file_agv = self.file_dialog.get_file("/agvs_desc")
        if file_agv == "": return
        agvs = self.yaml_agv_loader.load_agvs_yaml(file_agv)

        if with_map:
            file_map = self.file_dialog.get_file("/maps")
            if file_map == "": return
            map_data = self.map_loader.load_map(file_map)
            self.visualizer.set_map(map_data)
            self.visualizer.draw_map()

            voronoi_data, distance_field = self.visualizer.generate_voronoi()
            self.visualizer.draw_voronoi()
            self.visualizer.draw_distance_field()

            new_paths = self.visualizer.supervisor.ran_marked_states_gen.generate_multiple_paths(
                num_paths=len(agvs.keys()),
                voronoi_skeleton=voronoi_data,
                distance_field=distance_field
            )

            for i in range(len(agvs.keys())):
                agvs[f"agv{i}"].marked_states = new_paths[i]

        self.visualizer.supervisor.load_agvs(agvs)
        self.visualizer.load_agvs_t()

        self.visualizer.supervisor.trigger_path_creation()
        
        self.visualizer.supervisor.prepare_simulation()

        self.visualizer.draw_marked_states()
        for i in range(self.visualizer.supervisor.get_agvs_number()):
            self.visualizer.draw_agents(i, False)
        self.visualizer.draw()

        self._init_robot_time_labels()
        self._init_debug_labels()
        self._reset_timing()

    def _create_bezier_tab(self) -> None:
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.bezier_editor = BezierTab(self.tab3)
        layout.addWidget(self.bezier_editor)
        self.tab3.setLayout(layout)

    def _create_sector_boundary_tab(self) -> None:
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.sector_boundary_tab = SectorBoundaryTab(self.tab4)
        layout.addWidget(self.sector_boundary_tab)
        self.tab4.setLayout(layout)

    def _create_path_steps_tab(self) -> None:
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.path_steps_tab = PathStepsTab(self.tab5)
        layout.addWidget(self.path_steps_tab)
        self.tab5.setLayout(layout)

    def _create_illustration_tab(self) -> None:
        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        self.illustration_tab = IllustrationTab(self.tab6)
        layout.addWidget(self.illustration_tab)
        # self.de_casteljau_tab = DeCasteljauTab(self.tab6)
        # layout.addWidget(self.de_casteljau_tab)
        self.tab6.setLayout(layout)

    def _on_load_pure_agvs_clicked(self) -> None:
        self._on_load_agvs_and_map(False)

    def _on_load_agv_with_map_clicked(self) -> None:
        self._on_load_agvs_and_map(True)

    def _on_update_tick(self):
        pass


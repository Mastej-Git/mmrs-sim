from PyQt5.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from control.StageTransitionControl import ControlMethod
from qt_widgets.BezierTab import BezierTab
from qt_widgets.ControlPanel import ControlPanel
from qt_widgets.DeCasteljauTab import DeCasteljauTab
from qt_widgets.DebugPanel import DebugPanel
from qt_widgets.IllustrationTab import IllustrationTab
from qt_widgets.PathStepsTab import PathStepsTab
from qt_widgets.ScenarioLoader import ScenarioLoader
from qt_widgets.ShowElementsController import ShowElementsController
from qt_widgets.SimulationTab import SimulationTab
from qt_widgets.StatisticsTab import StatisticsTab
from qt_widgets.Visualizer import Visualizer
from utils.StyleSheetDark import StyleSheetDark
from utils.StyleSheetLight import StyleSheetLight


class GUI(QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("MMRS Simulator")
        # self.setGeometry(100, 100, 1200, 800)
        self.showMaximized()

        self.theme = StyleSheetLight

        self.visualizer = Visualizer(self, width=5, height=4, dpi=100)
        self.supervisor = self.visualizer.supervisor
        self.scenario_loader = ScenarioLoader(self.visualizer)

        self.debug_panel = DebugPanel(self.supervisor)
        self.simulation_tab = SimulationTab(self.visualizer)
        self.statistics_tab = StatisticsTab(self.supervisor)
        self.statistics_tab.all_finished.connect(self._on_all_robots_finished)

        self.control_panel = ControlPanel()
        self.show_elements = ShowElementsController(self.control_panel, self.visualizer)
        self._connect_control_panel()

        self._create_tabs()
        self._create_central_widget()
        self._apply_theme()

    def _create_tabs(self) -> None:
        self.tabs = QTabWidget()
        self.tabs.tabBar().setExpanding(True)
        self.tabs.addTab(self.simulation_tab, "Simulation")
        self.tabs.addTab(self.statistics_tab, "Statistics")

        self.tab3, self.bezier_editor = self._wrap_in_tab(BezierTab)
        self.tab5, self.path_steps_tab = self._wrap_in_tab(PathStepsTab)
        self.tab6, self.illustration_tab = self._wrap_in_tab(IllustrationTab)
        # self.tab6, self.de_casteljau_tab = self._wrap_in_tab(DeCasteljauTab)

        # self.tabs.addTab(self.tab3, "Bezier Editor")
        # self.tabs.addTab(self.tab5, "Path Steps")
        # self.tabs.addTab(self.tab6, "Illustrations")

    @staticmethod
    def _wrap_in_tab(widget_cls: type[QWidget]) -> tuple[QWidget, QWidget]:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 0, 0, 0)
        widget = widget_cls(tab)
        layout.addWidget(widget)
        return tab, widget

    def _create_central_widget(self) -> None:
        self.central_widget = QFrame()
        layout = QHBoxLayout(self.central_widget)
        layout.addWidget(self.debug_panel)
        layout.addWidget(self.tabs, 1)
        layout.addWidget(self.control_panel.upper_panel)
        self.setCentralWidget(self.central_widget)

    def _connect_control_panel(self) -> None:
        self.control_panel.assign_btn_connect_fns([
            self._on_run_clicked,
            self._on_pause_clicked,
            self._on_reset_clicked,
            self.show_elements.toggle_paths,
            self.show_elements.toggle_mid_points,
            self.show_elements.toggle_lines,
            self.show_elements.toggle_coll_sectors,
            self.show_elements.show_next_coll_sector,
            self.show_elements.toggle_all,
            self._on_load_pure_agvs_clicked,
            self._on_load_agv_with_map_clicked
        ])
        self.control_panel.assign_control_method_connect_fn(self._on_control_method_changed)
        self.control_panel.assign_playback_speed_connect_fn(self._on_playback_speed_changed)
        self.control_panel.assign_theme_toggle_connect_fn(self._on_theme_toggle_clicked)
        self._on_control_method_changed(self.control_panel.selected_control_method())

    def _on_theme_toggle_clicked(self) -> None:
        self.theme = StyleSheetDark if self.theme is StyleSheetLight else StyleSheetLight
        self._apply_theme()

    def _apply_theme(self) -> None:
        QApplication.instance().setStyleSheet(self.theme.App.value)
        self.central_widget.setStyleSheet(self.theme.CentralWidget.value)
        self.tabs.setStyleSheet(self.theme.Tab.value)
        for component in (self.control_panel, self.debug_panel, self.simulation_tab, self.statistics_tab):
            component.apply_theme(self.theme)

    def _on_control_method_changed(self, method_id: int) -> None:
        self.supervisor.set_control_method(ControlMethod(method_id))

    def _on_playback_speed_changed(self, speed: int) -> None:
        self.visualizer.steps_per_frame = speed

    def _on_run_clicked(self) -> None:
        self.control_panel.btn_run.setEnabled(False)
        self.control_panel.btn_pause.setEnabled(True)

        self.visualizer.timer.start(50)
        self.visualizer.simulation_f = True

        self.statistics_tab.start_timing()

    def _on_pause_clicked(self) -> None:
        self.control_panel.btn_run.setEnabled(True)
        self.control_panel.btn_pause.setEnabled(False)

        self.visualizer.timer.stop()
        self.visualizer.simulation_f = False

        self.statistics_tab.stop_timing()

    def _on_reset_clicked(self) -> None:
        self.control_panel.btn_run.setEnabled(True)
        self.control_panel.btn_pause.setEnabled(False)
        self.visualizer.reset_simulation()

        self.statistics_tab.reset_timing()

    def _on_all_robots_finished(self) -> None:
        self._on_pause_clicked()
        self.control_panel.btn_run.setEnabled(False)

    def _on_load_pure_agvs_clicked(self) -> None:
        self._load_scenario(False)

    def _on_load_agv_with_map_clicked(self) -> None:
        self._load_scenario(True)

    def _load_scenario(self, with_map: bool) -> None:
        if not self.scenario_loader.load(with_map):
            return
        self.statistics_tab.init_robot_rows()
        self.debug_panel.init_robot_entries()
        self.statistics_tab.reset_timing()

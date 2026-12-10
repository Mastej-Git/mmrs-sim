from PyQt5.QtWidgets import (
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QFrame,
    QSizePolicy,
    QLabel,
    QPushButton,
    QRadioButton,
    QButtonGroup,
)
from enum import Enum
from typing import Callable
from utils.StyleSheetDark import StyleSheetDark
from utils.StyleSheetLight import StyleSheetLight

from qt_widgets.AnimatedButton import AnimatedButton


class ControlPanel():

    PLAYBACK_SPEEDS = (1, 2, 5, 10)

    def __init__(self):
        self._titles: list[QLabel] = []

        self._create_upper_panel()
        self._create_middle_panel()
        self._create_control_method_panel()
        self._create_playback_panel()
        self.vbox.addStretch(1)
        self._create_lower_panel()

        self.apply_theme(StyleSheetLight)

    def _create_upper_panel(self) -> QFrame:
        self.upper_panel = QFrame()
        self.upper_panel.setObjectName("controlPanel")
        self.upper_panel.setFixedWidth(250)

        self.vbox = QVBoxLayout(self.upper_panel)
        self.vbox.setContentsMargins(10, 10, 10, 10)
        self.vbox.setSpacing(8)

        title = QLabel("Controls")
        self._titles.append(title)

        self.btn_theme = QPushButton()
        self.btn_theme.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Ignored)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(6)
        header.addWidget(title, 1)
        header.addWidget(self.btn_theme)

        self.vbox.addLayout(header)

        self._create_upper_panel_buttons()

    def _create_middle_panel(self) -> QFrame:
        show_title = QLabel("Show elements")
        self._titles.append(show_title)

        self.show_frame = QFrame()
        self.show_layout = QVBoxLayout(self.show_frame)
        self.show_layout.setContentsMargins(0, 0, 0, 0)
        self.show_layout.setSpacing(6)

        self.vbox.addWidget(show_title)
        self.vbox.addWidget(self.show_frame)

        self._create_middle_panel_buttons()

    def _create_lower_panel(self) -> QFrame:
        load_title = QLabel("Load Configuration")
        self._titles.append(load_title)
        self.bottom_frame = QFrame()
        self.bottom_layout = QVBoxLayout(self.bottom_frame)
        self.bottom_layout.setContentsMargins(0, 0, 0, 0)
        self.bottom_layout.setSpacing(6)

        self.vbox.addWidget(load_title)
        self.vbox.addWidget(self.bottom_frame)

        self._create_load_configuration_buttons()

    def _create_upper_panel_buttons(self) -> None:
        self.btn_run = AnimatedButton("Run")
        self.btn_pause = AnimatedButton("Pause")
        self.btn_reset = AnimatedButton("Reset")

        for b in (self.btn_run, self.btn_pause, self.btn_reset):
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.vbox.addWidget(b)

        self.btn_pause.setEnabled(False)
        
    def _create_middle_panel_buttons(self) -> None:
        self.btn_show_paths = AnimatedButton("Show Paths")
        self.btn_show_points = AnimatedButton("Show Mid Points")
        self.btn_show_lines = AnimatedButton("Show Lines")
        self.btn_det_col_sec = AnimatedButton("Show Coll Sectors")
        self.btn_det_one_col_sec = AnimatedButton("Show One Coll Sector")
        self.btn_show_all = AnimatedButton("Show All")

        for b in (
            self.btn_show_paths,
            self.btn_show_points,
            self.btn_show_lines,
            self.btn_det_col_sec,
            self.btn_det_one_col_sec,
            self.btn_show_all):

            b.setCheckable(True)
            b.setChecked(False)
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.show_layout.addWidget(b)

    def _create_control_method_panel(self) -> None:
        method_title = QLabel("Control Method")
        self._titles.append(method_title)

        self.method_frame = QFrame()
        self.method_layout = QVBoxLayout(self.method_frame)
        self.method_layout.setContentsMargins(0, 0, 0, 0)
        self.method_layout.setSpacing(6)

        method_labels = ["Default", "Dynamic", "No Collision"]

        self.method_group = QButtonGroup()
        self.method_group.setExclusive(True)
        for idx, label in enumerate(method_labels):
            radio = QRadioButton(label)
            radio.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.method_group.addButton(radio, idx)
            self.method_layout.addWidget(radio)

        self.method_group.button(0).setChecked(True)

        self.vbox.addWidget(method_title)
        self.vbox.addWidget(self.method_frame)

    def _create_playback_panel(self) -> None:
        playback_title = QLabel("Playback Speed")
        self._titles.append(playback_title)

        playback_grid = QGridLayout()
        playback_grid.setContentsMargins(0, 0, 0, 0)
        playback_grid.setSpacing(6)

        self.playback_group = QButtonGroup()
        self.playback_group.setExclusive(True)
        for idx, speed in enumerate(self.PLAYBACK_SPEEDS):
            radio = QRadioButton(f"×{speed}")
            radio.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            self.playback_group.addButton(radio, speed)
            playback_grid.addWidget(radio, idx // 2, idx % 2)

        self.playback_group.button(1).setChecked(True)

        self.vbox.addWidget(playback_title)
        self.vbox.addLayout(playback_grid)

    def apply_theme(self, theme: type[Enum]) -> None:
        self.upper_panel.setStyleSheet(theme.CentralWidget.value)

        for title in self._titles:
            title.setStyleSheet(theme.InfoLabel.value)

        for btn in (
            self.btn_run,
            self.btn_pause,
            self.btn_reset,
            self.btn_show_paths,
            self.btn_show_points,
            self.btn_show_lines,
            self.btn_det_col_sec,
            self.btn_det_one_col_sec,
            self.btn_show_all,
            self.btn_load_agv):
            btn.setStyleSheet(theme.QPushButton.value)

        for radio in (*self.method_group.buttons(), *self.playback_group.buttons()):
            radio.setStyleSheet(theme.ControlMethodRadio.value)

        self.btn_theme.setStyleSheet(theme.ThemeButton.value)
        if theme is StyleSheetDark:
            self.btn_theme.setText("☀ Light")
            self.btn_theme.setToolTip("Switch to light theme")
        else:
            self.btn_theme.setText("☾ Dark")
            self.btn_theme.setToolTip("Switch to dark theme")

    def assign_theme_toggle_connect_fn(self, fnc: Callable[[], None]) -> None:
        self.btn_theme.clicked.connect(fnc)

    def selected_control_method(self) -> int:
        return self.method_group.checkedId()

    def assign_control_method_connect_fn(self, fnc: Callable[[int], None]) -> None:
        self.method_group.idClicked.connect(fnc)

    def assign_playback_speed_connect_fn(self, fnc: Callable[[int], None]) -> None:
        self.playback_group.idClicked.connect(fnc)

    def _create_load_configuration_buttons(self) -> None:
        self.btn_load_agv = AnimatedButton("Load default AGVs")
        # self.btn_load_map = AnimatedButton("Load AGVs with Map")
        self.btn_load_agv.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.bottom_layout.addWidget(self.btn_load_agv)

        # for b in (self.btn_load_agv, self.btn_load_map):
        #     b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        #     self.bottom_layout.addWidget(b)

    def assign_btn_connect_fns(self, fnc_list: list[Callable[..., None]]) -> None:
        self._assign_upper_panel_btn_connect_fnc(fnc_list[0:3])
        self._assign_middle_panel_btn_connect_fnc(fnc_list[3:9])
        self._assign_lower_panel_btn_connect_fnc(fnc_list[9:])

    def _assign_upper_panel_btn_connect_fnc(self, fnc_list: list[Callable[..., None]]) -> None:
        self.btn_run.clicked.connect(fnc_list[0])
        self.btn_pause.clicked.connect(fnc_list[1])
        self.btn_reset.clicked.connect(fnc_list[2])

    def _assign_middle_panel_btn_connect_fnc(self, fnc_list: list[Callable[..., None]]) -> None:
        self.btn_show_paths.clicked.connect(fnc_list[0])
        self.btn_show_points.clicked.connect(fnc_list[1])
        self.btn_show_lines.clicked.connect(fnc_list[2])
        self.btn_det_col_sec.clicked.connect(fnc_list[3])
        self.btn_det_one_col_sec.clicked.connect(fnc_list[4])
        self.btn_show_all.clicked.connect(fnc_list[5])

    def _assign_lower_panel_btn_connect_fnc(self, fnc_list: list[Callable[..., None]]) -> None:
        self.btn_load_agv.clicked.connect(fnc_list[0])
        # self.btn_load_map.clicked.connect(fnc_list[1])

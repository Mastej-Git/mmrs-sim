from typing import Callable

from qt_widgets.AnimatedButton import AnimatedButton
from qt_widgets.ControlPanel import ControlPanel
from qt_widgets.Visualizer import Visualizer


class ShowElementsController:

    def __init__(self, control_panel: ControlPanel, visualizer: Visualizer) -> None:
        self._panel = control_panel
        self._visualizer = visualizer
        self._numb_of_sect = 0

    def toggle_paths(self) -> None:
        self._toggle_per_agv(self._panel.btn_show_paths, "Paths",
                             self._visualizer.draw_curve, self._visualizer.remove_curves)

    def toggle_mid_points(self) -> None:
        self._toggle_per_agv(self._panel.btn_show_points, "Mid Points",
                             self._visualizer.draw_middle_points, self._visualizer.remove_middle_points)

    def toggle_lines(self) -> None:
        self._toggle_per_agv(self._panel.btn_show_lines, "Lines",
                             self._visualizer.draw_add_lines, self._visualizer.remove_lines)

    def toggle_coll_sectors(self) -> None:
        btn = self._panel.btn_det_col_sec
        if btn.isChecked():
            btn.setText("Hide Coll Sectors")
            self._visualizer.draw_coll_sectors()
        else:
            btn.setText("Show Coll Sectors")
            self._visualizer.remove_coll_sectors()
            self._numb_of_sect = 0
        self._visualizer.draw()

    def show_next_coll_sector(self) -> None:
        self._numb_of_sect += 1
        self._visualizer.draw_next_coll_sector(self._numb_of_sect)
        self._visualizer.draw()

    def toggle_all(self) -> None:
        panel = self._panel
        vis = self._visualizer
        show = panel.btn_show_all.isChecked()
        prefix = "Hide" if show else "Show"

        for btn, name in (
            (panel.btn_show_paths, "Paths"),
            (panel.btn_show_points, "Mid Points"),
            (panel.btn_show_lines, "Lines"),
            (panel.btn_det_col_sec, "Coll Sectors"),
        ):
            btn.setCheckable(not show)
            btn.setText(f"{prefix} {name}")
        panel.btn_show_all.setText(f"{prefix} All")

        vis.remove_curves()
        vis.remove_middle_points()
        vis.remove_lines()
        if show:
            for i in self._agv_indices():
                vis.draw_curve(i)
                vis.draw_middle_points(i)
                vis.draw_add_lines(i)
            vis.draw_coll_sectors()
        else:
            vis.remove_coll_sectors()
            self._numb_of_sect = 0
        vis.draw()

    def _toggle_per_agv(self, btn: AnimatedButton, name: str,
                        draw: Callable[[int], None], remove: Callable[[], None]) -> None:
        if btn.isChecked():
            btn.setText(f"Hide {name}")
            for i in self._agv_indices():
                draw(i)
        else:
            btn.setText(f"Show {name}")
            remove()
        self._visualizer.draw()

    def _agv_indices(self) -> range:
        return range(self._visualizer.supervisor.get_agvs_number())

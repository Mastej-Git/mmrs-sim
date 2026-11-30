from enum import Enum

from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT
from PyQt5.QtWidgets import QVBoxLayout, QWidget

from qt_widgets.Visualizer import Visualizer
from utils.StyleSheetLight import StyleSheetLight


class SimulationTab(QWidget):

    def __init__(self, visualizer: Visualizer) -> None:
        super().__init__()
        self.visualizer = visualizer
        self.toolbar = NavigationToolbar2QT(visualizer, self)

        layout = QVBoxLayout(self)
        layout.addWidget(self.toolbar)
        layout.addWidget(visualizer)

        self.apply_theme(StyleSheetLight)

    def apply_theme(self, theme: type[Enum]) -> None:
        self.toolbar.setStyleSheet(theme.Toolbar.value)
        self._refresh_toolbar_icons()

    def _refresh_toolbar_icons(self) -> None:
        tb = self.toolbar
        tb.ensurePolished()
        images = {text: image for text, _, image, _ in tb.toolitems if text is not None}
        for action in tb.actions():
            image = images.get(action.text())
            if image is not None:
                action.setIcon(tb._icon(image + ".png"))

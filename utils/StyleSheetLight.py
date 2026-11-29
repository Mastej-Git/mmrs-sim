from enum import Enum

class StyleSheetLight(Enum):

    QPushButton = """
        QPushButton {
            background-color: #e0e0e0;
            color: #00cccc;
            border: 1px solid #e0e0e0;
            height: 50px;
        }

        QPushButton:hover {
            background-color: #f5f5f5;
            border: 1px solid #00cccc;
        }
    """

    QRadioButton = """
        QRadioButton {
            color: #00cccc;
            padding: 5px;
            background-color: #ebebeb;
        }

        QRadioButton::indicator:checked {
            background-color: #00cccc;
            border: 2px solid #00cccc;
        }

        QRadioButton:hover {
            background-color: #f5f5f5;
            border: 1px solid #00cccc;
        }

        QRadioButton::indicator:hover {
            border: 2px solid #00cccc;
        }
    """

    ControlMethodRadio = """
        QRadioButton {
            background-color: #e0e0e0;
            color: #00cccc;
            border: 1px solid #e0e0e0;
            height: 50px;
            padding-left: 8px;
            spacing: 8px;
        }

        QRadioButton:hover {
            background-color: #f5f5f5;
            border: 1px solid #00cccc;
        }

        QRadioButton::indicator {
            width: 14px;
            height: 14px;
            border-radius: 9px;
            border: 2px solid #00cccc;
        }

        QRadioButton::indicator:checked {
            background-color: #00cccc;
        }

        QRadioButton::indicator:unchecked {
            background-color: #e0e0e0;
        }
    """

    QComboBox = """
        QComboBox {
            background-color: #e0e0e0;
            color: #00cccc;
            height: 40px;
            border: 1px solid #e0e0e0;
            padding: 5px;
            border-radius: 3px;
            combobox-popup: 0;
        }

        QComboBox:hover {
            background-color: #f5f5f5;
            border: 1px solid #00cccc;
        }

        QComboBox::drop-down {
            subcontrol-origin: padding;
            subcontrol-position: top right;
            width: 15px;
            border-left-width: 1px;
            border-left-color: #00cccc;
            border-left-style: solid;
            border-top-right-radius: 3px;
            border-bottom-right-radius: 3px;
            background-color: #e0e0e0;
        }

        QComboBox::down-arrow {
            image: url(down-arrow.png);
            width: 10px;
            height: 10px;
        }

        QComboBox QAbstractItemView {
            background-color: #e0e0e0;
            color: #00cccc;
            selection-background-color: #f5f5f5;
            selection-color: #00cccc;
            border: 1px solid #00cccc;
        }
    """

    QLabel = """
        QLabel {
            color: #00cccc;
            padding: 5px;
            border-radius: 3px;
            height: 30px;
            background-color: #ebebeb;
        }
    """

    InfoLabel = """
        QLabel {
            color: #00cccc;
            padding: 5px;
            border-radius: 3px;
            height: 30px;
            background-color: #f5f5f5;
        }
    """

    Tab = """
        QTabWidget::pane {
            border: none;
        }

        QTabBar::tab {
            background: #f5f5f5;
            color: #555555;
            width: 260px;
            height: 40px;
        }

        QTabBar::tab:selected {
            background: #e0e0e0;
            color: #00cccc;
            font-weight: bold;
        }
    """

    SubTab = """
        QTabBar::tab {
            background: #f5f5f5;
            color: #555555;
            width: 50px;
            height: 140px;
        }

        QTabBar::tab:selected {
            background: #e0e0e0;
            color: #00cccc;
            font-weight: bold;
        }
    """

    App = """
        QWidget {
            background-color: #f5f5f5;
            color: #333333;
        }

        QLabel {
            color: #333333;
        }
    """

    CentralWidget = """
        QFrame {
            border: 1px solid #f5f5f5;
            border-radius: 10px;
            background-color: #f5f5f5;
        }
    """

    QGroupBox = """
        QGroupBox {
            border: 1px solid #aaaaaa;
        }
    """

    StatusLabel = """
        QLabel {
            font-size: 14px;
            color: #666666;
            padding: 5px;
        }
    """

    QGroupBoxStatistics = """
        QGroupBox {
            font-size: 16px;
            font-weight: bold;
            color: #111111;
            border: 2px solid #bbbbbb;
            border-radius: 8px;
            margin-top: 10px;
            padding-top: 10px;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            left: 15px;
            padding: 0 5px;
        }
    """

    ThemeButton = """
        QPushButton {
            background-color: #e0e0e0;
            color: #00cccc;
            border: 1px solid #e0e0e0;
            border-radius: 3px;
            padding: 5px 10px;
        }

        QPushButton:hover {
            background-color: #f5f5f5;
            border: 1px solid #00cccc;
        }
    """

    Toolbar = "background: #f5f5f5; color: #333333;"

    StatsHeaderLabel = "font-weight: bold; font-size: 14px; color: #555555;"

    # Text colours of the time / status labels in the Statistics tab
    StatsTimeColor = "#008033"        # times and the "Finished" status
    StatsRunningColor = "#006FA6"
    StatsWaitingColor = "#A65F00"     # robot waiting during the run, "Paused"
    StatsNotStartedColor = "#666666"  # "Waiting" before the start

    DebugPanel = "background-color: #f0f0f5; border-right: 1px solid #cccccc;"

    DebugTitle = "color: #333333; font-weight: bold; font-size: 13px; background: transparent; border: none;"

    DebugKeyLabel = "color: #888888; font-size: 10px; background: transparent;"

    DebugValueLabel = "color: #444444; font-size: 10px; background: transparent;"

    # Status colours in the AGV Debug panel (keys are AGV state.status values)
    DebugStatusColors = {
        "running": "#006FA6",
        "iddling": "#995700",
        "finished": "#007A30",
        "other": "#606060",
    }

    DebugGroupBox = lambda color: (
        f"QGroupBox {{ color: {color}; font-weight: bold; font-size: 11px;"
        f" border: 1px solid {color}44; border-radius: 4px; margin-top: 10px;"
        f" background: #e8e8f0; }}"
        f"QGroupBox::title {{ subcontrol-origin: margin; left: 6px; padding: 0 2px; }}"
    )

    TimeLabel = lambda large=False: f"""
        QLabel {{
            font-size: {"24px" if large else "14px"};
            font-weight: bold;
            color: #008033;
            padding: 10px;
        }}
    """

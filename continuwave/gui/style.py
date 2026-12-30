"""The look of the program: its colours, fonts, style sheet and colour maps.

Warm dark greys and browns, cream lettering, one copper accent, and a serif face for titles and
results. Other modules take their colours from here.
"""

from pathlib import Path
from string import Template

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QFontDatabase, QIcon, QPalette
from PyQt6.QtWidgets import QApplication, QFrame, QLabel, QVBoxLayout, QWidget

ICON_FOLDER = Path(__file__).parent / "icons"

WINDOW = "#4b4545"
PANEL = "#3f3939"  # The side bar and the boxes
CARD = "#4e3e3e"  # Behind images and plots
PLOT = "#322d31"  # Inside plots
BORDER = "#655a59"
BORDER_STRONG = "#8a7c78"
TEXT = "#efe6d8"
TEXT_MUTED = "#b8aba0"
TEXT_DISABLED = "#81766f"
ACCENT = "#c98f6e"
ACCENT_BRIGHT = "#dba784"
ON_ACCENT = "#2b2424"
WARNING = "#eebb72"
SAGE = "#8fbdb6"

# As bytes, for painting the camera image. Where the two patterns coincide they add up to cream
REFERENCE_RGB = (222, 118, 68)
LIVE_RGB = (33, 122, 148)

SERIF_FAMILIES = ("Playfair Display", "Didot", "Bodoni MT", "Baskerville", "Georgia")
SANS_FAMILIES = ("Open Sans", "Avenir Next", "Segoe UI", "Noto Sans", "Helvetica Neue")

STYLE_SHEET = Template("""
* { font-family: "$sans"; font-size: 13px; color: $text; }
QMainWindow, QDialog, QWidget#window { background: $window; }
QToolTip { background: $panel; color: $text; border: 1px solid $border_strong; padding: 3px 6px; }

QToolBar { background: $window; border: none; border-bottom: 1px solid $border;
    padding: 10px 14px; spacing: 8px; }
QToolBar::separator { background: $border; width: 1px; margin: 6px 6px; }
QLabel#wordmark { font-family: "$serif"; font-size: 27px; padding-right: 18px; }

QToolButton, QPushButton { background: transparent; border: 1px solid $border; border-radius: 15px;
    padding: 0px 13px; min-height: 28px; }
QToolButton:hover, QPushButton:hover { background: $card; border-color: $accent; }
QToolButton:pressed, QPushButton:pressed { background: $panel; }
QToolButton:focus, QPushButton:focus { border-color: $accent; }
QToolButton:disabled, QPushButton:disabled { color: $text_disabled; }
QToolButton::menu-indicator { image: none; }
QToolButton#primary { background: $accent; border-color: $accent; color: $on_accent;
    font-weight: 600; }
QToolButton#primary:hover { background: $accent_bright; border-color: $accent_bright; }
QToolButton#live:checked { background: $card; border: 1px solid $accent; color: $accent_bright; }

QFrame#sideBar { background: $panel; border: 1px solid $border; border-radius: 10px; }
QFrame#card { background: $card; border: 1px solid $border; border-radius: 10px; }
QFrame#rule { background: $border; max-height: 1px; min-height: 1px; border: none; }
QFrame#columnRule { background: $border; max-width: 1px; min-width: 1px; border: none; }

QLabel { background: transparent; }
QLabel#sectionNumber { font-family: "$serif"; font-style: italic; font-size: 17px;
    color: $accent; }
QLabel#eyebrow { font-size: 11px; letter-spacing: 1.3px; color: $text_muted; }
QLabel#heading { font-size: 11px; letter-spacing: 1.3px; color: $text; }
QLabel#value { font-family: "$serif"; font-size: 25px; }
QLabel#unit { font-family: "$serif"; font-size: 14px; color: $text_muted; padding-bottom: 3px; }
QLabel#muted { color: $text_muted; font-size: 12px; }
QLabel#warning { color: $warning; }

QAbstractSpinBox, QComboBox { background: $field; border: 1px solid $border; border-radius: 6px;
    padding: 0px 9px; min-height: 28px; selection-background-color: $accent;
    selection-color: $on_accent; }
QAbstractSpinBox:hover, QComboBox:hover { border-color: $border_strong; }
QAbstractSpinBox:focus, QComboBox:focus { border-color: $accent; }
QAbstractSpinBox:disabled, QComboBox:disabled { color: $text_disabled; }
QComboBox::drop-down { border: none; width: 26px; }
QComboBox::down-arrow { image: url("$icons/chevron.svg"); width: 11px; height: 11px; }
QComboBox#pill { border-radius: 15px; background: transparent; padding-left: 13px; }
QComboBox QAbstractItemView, QMenu { background: $panel; border: 1px solid $border_strong;
    outline: none; padding: 4px; selection-background-color: $card; selection-color: $text; }
QComboBox QAbstractItemView::item { min-height: 24px; padding: 0px 8px; }
QMenu::item { padding: 5px 22px 5px 12px; border-radius: 4px; }
QMenu::item:selected { background: $card; }

QCheckBox { spacing: 8px; }
QCheckBox::indicator, QMenu::indicator { width: 14px; height: 14px; border: 1px solid $border_strong;
    border-radius: 4px; background: $field; }
QMenu::indicator { margin-left: 6px; }
QCheckBox::indicator:hover, QCheckBox::indicator:focus { border-color: $accent; }
QCheckBox::indicator:checked, QMenu::indicator:checked { background: $accent; border-color: $accent;
    image: url("$icons/tick.svg"); }

QSplitter::handle { background: transparent; width: 10px; }
QStatusBar { background: $window; border-top: 1px solid $border; min-height: 26px; }
QStatusBar::item { border: none; }
QStatusBar QLabel { color: $text_muted; font-size: 12px; padding-right: 10px; }
QScrollArea { border: none; background: transparent; }
QScrollBar:vertical { background: transparent; width: 9px; }
QScrollBar::handle:vertical { background: $border; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0px; }
""")


def _first_installed(families: tuple[str, ...]) -> str:
    """The first of ``families`` that this computer has, or else the last, for Qt to replace."""
    installed = set(QFontDatabase.families())
    return next((family for family in families if family in installed), families[-1])


def apply(app: QApplication) -> None:
    """Give the whole program its look. Call it before making any window."""
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Dark)  # Whatever the system uses

    roles = QPalette.ColorRole
    colours = {
        roles.Window: WINDOW,
        roles.WindowText: TEXT,
        roles.Base: PANEL,
        roles.AlternateBase: CARD,
        roles.Text: TEXT,
        roles.Button: PANEL,
        roles.ButtonText: TEXT,
        roles.PlaceholderText: TEXT_MUTED,
        roles.Highlight: ACCENT,
        roles.HighlightedText: ON_ACCENT,
    }
    palette = QPalette()
    for role, colour in colours.items():
        palette.setColor(role, QColor(colour))
    app.setPalette(palette)

    app.setStyleSheet(
        STYLE_SHEET.substitute(
            window=WINDOW,
            panel=PANEL,
            card=CARD,
            field="#383233",
            border=BORDER,
            border_strong=BORDER_STRONG,
            text=TEXT,
            text_muted=TEXT_MUTED,
            text_disabled=TEXT_DISABLED,
            accent=ACCENT,
            accent_bright=ACCENT_BRIGHT,
            on_accent=ON_ACCENT,
            warning=WARNING,
            serif=_first_installed(SERIF_FAMILIES),
            sans=_first_installed(SANS_FAMILIES),
            icons=ICON_FOLDER.as_posix(),
        )
    )
    pg.setConfigOptions(background=CARD, foreground=TEXT_MUTED, antialias=True)


def icon(name: str) -> QIcon:
    """One of the drawings in the ``icons`` folder."""
    return QIcon(str(ICON_FOLDER / f"{name}.svg"))


def small_capitals(text: str, name: str = "eyebrow") -> QLabel:
    """A small label in spaced capitals."""
    label = QLabel(text.upper())
    label.setObjectName(name)
    return label


def rule(name: str = "rule") -> QFrame:
    """A thin line between parts: "rule" lies flat, "columnRule" stands."""
    line = QFrame()
    line.setObjectName(name)
    return line


def card(content: QWidget, title: str = "") -> QFrame:
    """A rounded panel around ``content``, with an optional title."""
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(12, 10, 12, 10)
    if title:
        layout.addWidget(small_capitals(title))
    layout.addWidget(content, stretch=1)
    return frame


def diverging_colours() -> pg.ColorMap:
    """Sage for negative and copper for positive values, dark at zero."""
    colours = ["#d3efe7", SAGE, "#4d6f6e", PLOT, "#93583f", ACCENT_BRIGHT, "#fbe6cb"]
    return pg.ColorMap(np.linspace(0, 1, len(colours)), [QColor(colour) for colour in colours])


def intensity_colours() -> pg.ColorMap:
    """From the dark of the plots over copper to cream."""
    colours = [PLOT, "#6d4038", "#b5694a", ACCENT_BRIGHT, "#fff4df"]
    return pg.ColorMap(np.linspace(0, 1, len(colours)), [QColor(colour) for colour in colours])

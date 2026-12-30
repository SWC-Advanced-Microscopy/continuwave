"""Wavefront map, displacement maps, Zernike coefficients and summary numbers."""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from continuwave.core.focal_length import focal_length_m, longest_focal_length_m
from continuwave.core.psf import strehl_ratio
from continuwave.core.sensor import SensorSettings, Wavefront
from continuwave.core.zernike import TILT_X, TILT_Y, ZERNIKE_TERMS, short_name, subtract_terms
from continuwave.gui import style

VALID_WARNING_FRACTION = 0.9
TILT_TERMS = (TILT_X, TILT_Y)
UNITS = {"waves": ("waves", 1.0), "radians": ("rad", 2 * np.pi)}


class SteadyScale:
    """The limit of a symmetrical scale, which stays put while the values only flicker.

    It changes when a value goes beyond it, or when all have become much smaller.
    """

    MARGIN = 1.15  # Room above the largest value when the scale changes
    SMALLEST_FILL = 0.6  # The scale shrinks when the largest value is below this part of it

    def __init__(self):
        self._limit = 0.0

    def limit_for(self, largest: float) -> float:
        """The limit to use for values up to ``largest``."""
        largest = max(largest, 1e-3)
        if not self.SMALLEST_FILL * self._limit <= largest <= self._limit:
            self._limit = largest * self.MARGIN
        return self._limit


class MapPlot(pg.GraphicsLayoutWidget):
    """An image with a diverging colour scale centred on zero."""

    def __init__(self):
        super().__init__()
        self.unit_label = QLabel()  # For the card's heading
        self._scale = SteadyScale()
        self.ci.setContentsMargins(0, 0, 0, 0)
        self.plot = self.addPlot()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")

        self.image_item = pg.ImageItem()
        self.plot.addItem(self.image_item)
        self.bar = pg.ColorBarItem(colorMap=style.diverging_colours(), interactive=False, width=10)
        self.bar.setImageItem(self.image_item)
        self.addItem(self.bar)

    def set_map(self, values: np.ndarray, unit: str) -> None:
        """Show ``values``, labelled with ``unit``."""
        limit = self._scale.limit_for(float(np.abs(values).max()))
        self.image_item.setImage(values, autoLevels=False)
        self.image_item.setRect(QRectF(0, 0, values.shape[1], values.shape[0]))
        self.bar.setLevels((-limit, limit))
        self.unit_label.setText(unit)


class ResultCell(QWidget):
    """One number of the results strip: a small title, the value in large type, and a note."""

    def __init__(self, title: str):
        super().__init__()
        self._value, self._unit, self._note = QLabel("—"), QLabel(), QLabel()
        self._value.setObjectName("value")
        self._unit.setObjectName("unit")
        self._note.setObjectName("muted")

        number = QHBoxLayout()
        number.setSpacing(4)
        number.addWidget(self._value)
        number.addWidget(self._unit, alignment=Qt.AlignmentFlag.AlignBottom)
        number.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 8, 8, 8)
        layout.setSpacing(1)
        layout.addWidget(style.small_capitals(title))
        layout.addLayout(number)
        layout.addWidget(self._note)

    def show_value(self, value: str, unit: str = "", note: str = "") -> None:
        """Change what is shown."""
        self._value.setText(value)
        self._unit.setText(unit)
        self._note.setText(note)

    def value(self) -> str:
        """The number as shown."""
        return self._value.text()

    def unit(self) -> str:
        """Its unit."""
        return self._unit.text()

    def note(self) -> str:
        """The small print below it."""
        return self._note.text()


class ResultsView(QWidget):
    """Everything calculated by a measurement."""

    # Path difference (waves) without tilt or the terms subtracted, and the wavelength (nm)
    opd_shown = pyqtSignal(object, float)

    def __init__(self):
        super().__init__()
        self.wavefront_map = MapPlot()
        self.x_map = MapPlot()
        self.y_map = MapPlot()

        self.zernike_plot = pg.PlotWidget()
        self._zernike_scale = SteadyScale()
        self.zernike_plot.setMouseEnabled(False, False)
        self.zernike_plot.hideButtons()
        self.zernike_plot.invertY(True)
        self.zernike_plot.showGrid(x=True, alpha=0.15)
        self.zernike_plot.getAxis("left").setTextPen(style.TEXT)
        self.zernike_bars = pg.BarGraphItem(
            x0=0, y=[], height=0.7, width=[], brush=style.ACCENT, pen=None
        )
        self.zernike_plot.addItem(self.zernike_bars)

        self.units_box = QComboBox()
        self.units_box.setObjectName("pill")
        self.units_box.addItems(list(UNITS))
        self.units_box.setToolTip("Signs and scale as in Zemax")
        self.units_box.currentTextChanged.connect(self._redraw)
        self.subtract_tilt_box = QCheckBox("Subtract tilt")
        self.subtract_tilt_box.setToolTip("Show the wavefront without tilt")
        self.subtract_tilt_box.toggled.connect(self._redraw)

        self.terms_button = QToolButton()
        self.terms_button.setIcon(style.icon("chevron"))
        self.terms_button.setIconSize(QSize(11, 11))
        self.terms_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.terms_button.setLayoutDirection(Qt.LayoutDirection.RightToLeft)  # Arrow last
        self.terms_button.setToolTip("Zernike terms to subtract")
        self.terms_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.terms_button)
        self.term_actions = {}
        for index, (_, _, name) in enumerate(ZERNIKE_TERMS):
            if index > max(TILT_TERMS):  # Piston is never shown, and tilt has its own box
                action = menu.addAction(name)
                action.setCheckable(True)
                action.toggled.connect(self._on_terms)
                self.term_actions[index] = action
        self.terms_button.setMenu(menu)
        self.terms_button.setText("Subtract terms (00)")
        self.terms_button.setFixedWidth(self.terms_button.sizeHint().width())
        self.terms_button.setText("Subtract terms")

        self.peak_to_valley = ResultCell("Peak to valley")
        self.rms = ResultCell("RMS")
        self.strehl_ratio = ResultCell("Strehl ratio")
        self.focal_length = ResultCell("Focal length")
        strip = QFrame()
        strip.setObjectName("card")
        strip_layout = QHBoxLayout(strip)
        strip_layout.setContentsMargins(0, 0, 0, 0)
        strip_layout.setSpacing(0)
        for cell, stretch in (
            (self.peak_to_valley, 4),
            (self.rms, 4),
            (self.strehl_ratio, 4),
            (self.focal_length, 5),
        ):
            if strip_layout.count():
                strip_layout.addWidget(style.rule("columnRule"))
            cell.setMinimumWidth(110)
            strip_layout.addWidget(cell, stretch)

        self.lens_distance_box = QDoubleSpinBox()
        self.lens_distance_box.setRange(0, 10_000)
        self.lens_distance_box.setDecimals(1)
        self.lens_distance_box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        self.lens_distance_box.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.lens_distance_box.setFixedWidth(74)
        self.lens_distance_box.setKeyboardTracking(False)
        self.lens_distance_box.setToolTip("Lens to diffuser, if the reference is collimated")
        self.lens_distance_box.valueChanged.connect(self._redraw)
        self.timing_label = QLabel()
        self.timing_label.setObjectName("muted")
        self.warning_label = QLabel()
        self.warning_label.setObjectName("warning")

        controls = QHBoxLayout()
        controls.addWidget(self.units_box)
        controls.addWidget(self.subtract_tilt_box)
        controls.addWidget(self.terms_button)
        controls.addStretch()
        lens_label = QLabel("Lens gap (mm)")
        lens_label.setObjectName("muted")
        controls.addWidget(lens_label)
        controls.addWidget(self.lens_distance_box)

        messages = QHBoxLayout()
        messages.addWidget(self.warning_label, stretch=1)
        messages.addWidget(self.timing_label)

        plots = QGridLayout()
        plots.setSpacing(8)
        plots.addWidget(_plot_card(self.wavefront_map, "Wavefront"), 0, 0, 1, 2)
        self.zernike_unit = QLabel()
        plots.addWidget(
            _plot_card(self.zernike_plot, "Zernike coefficients", self.zernike_unit), 0, 2, 1, 2
        )
        plots.addWidget(_plot_card(self.x_map, "x displacement"), 1, 0, 1, 2)
        plots.addWidget(_plot_card(self.y_map, "y displacement"), 1, 2, 1, 2)
        for column in range(4):
            plots.setColumnStretch(column, 1)
        plots.setRowStretch(0, 3)
        plots.setRowStretch(1, 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(controls)
        layout.addWidget(strip)
        layout.addLayout(plots, stretch=1)
        layout.addLayout(messages)

        self._wavefront: Wavefront | None = None
        self._settings: SensorSettings | None = None
        self._failure = ""  # Why the last measurement failed, if it did
        self._camera_has_image = True

    def show_wavefront(self, wavefront: Wavefront, settings: SensorSettings) -> None:
        """Display a new result and remember the settings it was measured with."""
        self._wavefront, self._settings = wavefront, settings
        self._failure = ""
        self._redraw()

    def show_failure(self, reason: str) -> None:
        """Say why the last measurement failed, and that what is shown is out of date."""
        self._failure = reason
        self._show_warning()

    def show_camera_has_image(self, has_image: bool) -> None:
        """Say that the results are old for as long as the camera has no image."""
        self._camera_has_image = has_image
        self._show_warning()

    def _show_warning(self) -> None:
        text = ""
        problem = self._failure if self._camera_has_image else "The camera has no image"
        if problem:
            text = problem
            if self._wavefront is not None:
                text += ". These results are old"
        elif self._wavefront is None:
            pass
        elif self._wavefront.displacement.valid_fraction < VALID_WARNING_FRACTION:
            valid = self._wavefront.displacement.valid_fraction
            text = f"Warning: only {valid:.0%} of the pattern was tracked"
        self.warning_label.setText(text)

    def show_timing(self, duration_s: float, rate_hz: float | None) -> None:
        """Display the calculation time and, in live mode, the measurement rate."""
        rate = "" if rate_hz is None else f",  {rate_hz:.1f} measurements/s"
        self.timing_label.setText(f"{duration_s * 1000:.0f} ms{rate}")

    def _show_focal_length(self) -> None:
        if self._wavefront.displacement.valid_fraction < VALID_WARNING_FRACTION:
            self.focal_length.show_value("—", note="Too little was tracked")
            return
        length_m = focal_length_m(self._wavefront, self._settings, self.lens_distance_box.value())
        if length_m is None:
            limit = longest_focal_length_m(self._wavefront, self._settings)
            self.focal_length.show_value("—", note="None, or over " + " ".join(_length(limit)))
        else:
            self.focal_length.show_value(*_length(length_m), "Relative to reference")

    def _on_terms(self) -> None:
        count = sum(action.isChecked() for action in self.term_actions.values())
        self.terms_button.setText(f"Subtract terms ({count})" if count else "Subtract terms")
        self._redraw()

    def _redraw(self) -> None:
        wavefront = self._wavefront
        if wavefront is None:
            return
        unit, scale = UNITS[self.units_box.currentText()]
        terms = [index for index, action in self.term_actions.items() if action.isChecked()]
        # Tilt only moves the focal spot, so it never counts in the Strehl ratio
        untilted = subtract_terms(wavefront.opd_waves, [*TILT_TERMS, *terms])
        if self.subtract_tilt_box.isChecked():
            subtracted, shown = [*TILT_TERMS, *terms], untilted * scale
        else:
            subtracted, shown = terms, subtract_terms(wavefront.opd_waves, terms) * scale
        inside = _inside_circle(shown.shape[0])
        values = shown[inside]
        self.wavefront_map.set_map(shown - values.mean(), unit)  # Piston means nothing
        self.x_map.set_map(wavefront.displacement.x_px, "px")
        self.y_map.set_map(wavefront.displacement.y_px, "px")

        self.peak_to_valley.show_value(f"{np.ptp(values):.2f}", unit)
        self.rms.show_value(f"{values.std():.2f}", unit)
        diameter_mm = wavefront.circle_diameter_mm(self._settings.pixel_size_um)
        self.strehl_ratio.show_value(
            f"{strehl_ratio(untilted):.2f}", note=f"Ø {diameter_mm:.2f} mm, no tilt"
        )
        self._show_focal_length()

        hidden = {"Piston"}
        hidden |= {ZERNIKE_TERMS[index][2] for index in subtracted}
        bars = [
            (name, value * scale)
            for name, value in zip(wavefront.zernike_names, wavefront.zernike_waves)
            if name not in hidden
        ]
        positions = np.arange(len(bars))
        self.zernike_bars.setOpts(y=positions, width=[value for _, value in bars])
        self.zernike_plot.getAxis("left").setTicks(
            [[(position, short_name(name)) for position, (name, _) in zip(positions, bars)]]
        )
        limit = self._zernike_scale.limit_for(max((abs(value) for _, value in bars), default=0))
        self.zernike_plot.setXRange(-limit, limit, padding=0)
        self.zernike_plot.setYRange(-0.5, max(len(bars), 1) - 0.5, padding=0)
        self.zernike_unit.setText(f"{unit} RMS")

        self._show_warning()
        self.opd_shown.emit(untilted, self._settings.wavelength_nm)


def _plot_card(plot: QWidget, title: str, unit_label: QLabel | None = None) -> QFrame:
    """A card with the title of a plot on the left and its unit on the right."""
    unit_label = unit_label or plot.unit_label
    unit_label.setObjectName("muted")
    heading = QHBoxLayout()
    heading.addWidget(style.small_capitals(title))
    heading.addStretch()
    heading.addWidget(unit_label)

    content = QWidget()
    layout = QVBoxLayout(content)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    layout.addLayout(heading)
    layout.addWidget(plot, stretch=1)
    return style.card(content)


def _length(length_m: float) -> tuple[str, str]:
    """Three significant figures, in mm below one metre, and the unit."""
    if abs(length_m) < 1:
        return f"{length_m * 1000:.3g}", "mm"
    return (f"{length_m:.3g}" if abs(length_m) < 1000 else f"{length_m:.0f}"), "m"


def _inside_circle(side: int) -> np.ndarray:
    """Pixels of the inscribed circle, the area that the Zernike fit uses."""
    axis = (np.arange(side) + 0.5) * 2 / side - 1
    return np.hypot(*np.meshgrid(axis, axis)) <= 1

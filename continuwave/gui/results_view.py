"""Phase map, displacement maps, Zernike coefficients and summary numbers."""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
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
from continuwave.core.zernike import ZERNIKE_TERMS, edge_to_rms, subtract_terms

VALID_WARNING_FRACTION = 0.9
TILT_TERMS = (1, 2)  # Indices in ZERNIKE_TERMS
RMS_TERMS = "waves, RMS terms"  # Differs only in the Zernike coefficients
UNITS = {
    "radians": ("rad", 1.0),
    "waves": ("waves", 1 / (2 * np.pi)),
    RMS_TERMS: ("waves", 1 / (2 * np.pi)),
}


class MapPlot(pg.GraphicsLayoutWidget):
    """An image with a diverging colour scale centred on zero."""

    def __init__(self, title: str):
        super().__init__()
        self._title = title
        self.plot = self.addPlot(title=title)
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.setMouseEnabled(False, False)
        self.plot.hideButtons()
        self.plot.hideAxis("left")
        self.plot.hideAxis("bottom")

        self.image_item = pg.ImageItem()
        self.plot.addItem(self.image_item)
        self.bar = pg.ColorBarItem(colorMap=pg.colormap.get("CET-D1"), interactive=False, width=14)
        self.bar.setImageItem(self.image_item)
        self.addItem(self.bar)

    def set_map(self, values: np.ndarray, unit: str) -> None:
        """Show ``values``, labelled with ``unit``."""
        limit = max(float(np.abs(values).max()), 1e-3)
        self.image_item.setImage(values, autoLevels=False)
        self.image_item.setRect(QRectF(0, 0, values.shape[1], values.shape[0]))
        self.bar.setLevels((-limit, limit))
        self.plot.setTitle(f"{self._title} ({unit})")


class ResultsView(QWidget):
    """Everything calculated by a measurement."""

    # Phase (rad) without tilt or the terms subtracted, and the wavelength (nm)
    phase_shown = pyqtSignal(object, float)

    def __init__(self):
        super().__init__()
        self.phase_map = MapPlot("Phase")
        self.x_map = MapPlot("x displacement")
        self.y_map = MapPlot("y displacement")

        self.zernike_plot = pg.PlotWidget(title="Zernike coefficients")
        self.zernike_plot.setMouseEnabled(False, False)
        self.zernike_plot.hideButtons()
        self.zernike_plot.invertY(True)
        self.zernike_plot.showGrid(x=True, alpha=0.3)
        self.zernike_bars = pg.BarGraphItem(x0=0, y=[], height=0.7, width=[], brush="#5b9bd5")
        self.zernike_plot.addItem(self.zernike_bars)

        self.units_box = QComboBox()
        self.units_box.addItems(list(UNITS))
        self.units_box.setToolTip(
            "Zernike coefficients are the value at the edge of the circle,\n"
            "or with RMS terms the RMS over the circle, as in Zemax and RayCrafter"
        )
        self.units_box.currentTextChanged.connect(self._redraw)
        self.subtract_tilt_box = QCheckBox("Subtract tilt")
        self.subtract_tilt_box.setToolTip("Show the wavefront without tilt")
        self.subtract_tilt_box.toggled.connect(self._redraw)

        self.terms_button = QToolButton()
        self.terms_button.setToolTip("Zernike terms to subtract")
        self.terms_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu = QMenu(self.terms_button)
        self.term_actions = {}
        for index, (_, _, name) in enumerate(ZERNIKE_TERMS):
            if index > max(TILT_TERMS):  # Piston is never shown, and tilt has its own box
                action = menu.addAction(name.capitalize())
                action.setCheckable(True)
                action.toggled.connect(self._on_terms)
                self.term_actions[index] = action
        self.terms_button.setMenu(menu)
        self.terms_button.setText("Subtract terms (00)")
        self.terms_button.setFixedWidth(self.terms_button.sizeHint().width())
        self.terms_button.setText("Subtract terms")

        self.stats_label = QLabel("No measurement yet")
        self.focal_length_label = QLabel()
        self.lens_distance_box = QDoubleSpinBox()
        self.lens_distance_box.setRange(0, 10_000)
        self.lens_distance_box.setDecimals(1)
        self.lens_distance_box.setKeyboardTracking(False)
        self.lens_distance_box.setToolTip("Gap, if the reference is collimated")
        self.lens_distance_box.valueChanged.connect(self._redraw)
        self.timing_label = QLabel()
        self.warning_label = QLabel()
        self.warning_label.setStyleSheet("color: #ff9f43; font-weight: bold")

        controls = QHBoxLayout()
        controls.addWidget(self.units_box)
        controls.addWidget(self.subtract_tilt_box)
        controls.addWidget(self.terms_button)
        controls.addStretch()
        controls.addWidget(self.timing_label, alignment=Qt.AlignmentFlag.AlignRight)

        focal_length_row = QHBoxLayout()
        focal_length_row.addWidget(self.focal_length_label)
        focal_length_row.addStretch()
        focal_length_row.addWidget(QLabel("Lens to diffuser (mm)"))
        focal_length_row.addWidget(self.lens_distance_box)

        plots = QGridLayout()
        plots.addWidget(self.phase_map, 0, 0, 1, 2)
        plots.addWidget(self.zernike_plot, 0, 2, 1, 2)
        plots.addWidget(self.x_map, 1, 0, 1, 2)
        plots.addWidget(self.y_map, 1, 2, 1, 2)
        for column in range(4):
            plots.setColumnStretch(column, 1)
        plots.setRowStretch(0, 3)
        plots.setRowStretch(1, 2)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(controls)
        layout.addWidget(self.stats_label)
        layout.addLayout(focal_length_row)
        layout.addWidget(self.warning_label)
        layout.addLayout(plots, stretch=1)

        self._wavefront: Wavefront | None = None
        self._settings: SensorSettings | None = None
        self._failure = ""  # Why the last measurement failed, if it did

    def show_wavefront(self, wavefront: Wavefront, settings: SensorSettings) -> None:
        """Display a new result and remember the settings it was measured with."""
        self._wavefront, self._settings = wavefront, settings
        self._failure = ""
        self._redraw()

    def show_failure(self, reason: str) -> None:
        """Say why the last measurement failed, and that what is shown is out of date."""
        self._failure = reason
        self._show_warning()

    def _show_warning(self) -> None:
        text = ""
        if self._failure:
            text = self._failure
            if self._wavefront is not None:
                text += ". These results are old"
        elif self._wavefront.displacement.valid_fraction < VALID_WARNING_FRACTION:
            valid = self._wavefront.displacement.valid_fraction
            text = f"Warning: only {valid:.0%} of the pattern was tracked"
        self.warning_label.setText(text)

    def show_timing(self, duration_s: float, rate_hz: float | None) -> None:
        """Display the calculation time and, in live mode, the measurement rate."""
        rate = "" if rate_hz is None else f",  {rate_hz:.1f} measurements/s"
        self.timing_label.setText(f"{duration_s * 1000:.0f} ms{rate}")

    def _focal_length_text(self) -> str:
        if self._wavefront.displacement.valid_fraction < VALID_WARNING_FRACTION:
            return "Focal length: unknown, too little of the pattern was tracked"
        length_m = focal_length_m(self._wavefront, self._settings, self.lens_distance_box.value())
        if length_m is None:
            limit = _format_length(longest_focal_length_m(self._wavefront, self._settings))
            return f"Focal length: none, or longer than {limit}"
        return f"Focal length relative to reference: {_format_length(length_m)}"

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
        untilted = subtract_terms(wavefront.phase_rad, [*TILT_TERMS, *terms])
        if self.subtract_tilt_box.isChecked():
            subtracted, phase = [*TILT_TERMS, *terms], untilted * scale
        else:
            subtracted, phase = terms, subtract_terms(wavefront.phase_rad, terms) * scale
        self.phase_map.set_map(phase, unit)
        self.x_map.set_map(wavefront.displacement.x_px, "px")
        self.y_map.set_map(wavefront.displacement.y_px, "px")

        inside = _inside_circle(phase.shape[0])
        values = phase[inside]
        self.stats_label.setText(
            f"Peak to valley {np.ptp(values):.3f} {unit}     RMS {values.std():.3f} {unit}     "
            f"Strehl ratio {strehl_ratio(untilted):.2f}"
        )

        self.focal_length_label.setText(self._focal_length_text())

        rms_terms = self.units_box.currentText() == RMS_TERMS
        hidden = {"piston"}
        hidden |= {ZERNIKE_TERMS[index][2] for index in subtracted}
        bars = [
            (name, value * scale * (edge_to_rms(name) if rms_terms else 1))
            for name, value in zip(wavefront.zernike_names, wavefront.zernike_rad)
            if name not in hidden
        ]
        positions = np.arange(len(bars))
        self.zernike_bars.setOpts(y=positions, width=[value for _, value in bars])
        self.zernike_plot.getAxis("left").setTicks(
            [[(position, _short_name(name)) for position, (name, _) in zip(positions, bars)]]
        )
        limit = 1.1 * max([abs(value) for _, value in bars] + [1e-3])
        self.zernike_plot.setXRange(-limit, limit, padding=0)
        self.zernike_plot.setYRange(-0.5, max(len(bars), 1) - 0.5, padding=0)
        self.zernike_plot.setLabel("bottom", f"{unit} RMS" if rms_terms else unit)

        self._show_warning()
        self.phase_shown.emit(untilted, self._settings.wavelength_nm)


def _format_length(length_m: float) -> str:
    """Three significant figures, in mm below one metre."""
    if abs(length_m) < 1:
        return f"{length_m * 1000:.3g} mm"
    return f"{length_m:.3g} m" if abs(length_m) < 1000 else f"{length_m:.0f} m"


def _short_name(name: str) -> str:
    """Abbreviate the longest Zernike names, so that the chart fits a small window."""
    return name.replace("secondary", "2nd").replace("astigmatism", "astig.")


def _inside_circle(side: int) -> np.ndarray:
    """Pixels of the inscribed circle, the area that the Zernike fit uses."""
    axis = (np.arange(side) + 0.5) * 2 / side - 1
    return np.hypot(*np.meshgrid(axis, axis)) <= 1

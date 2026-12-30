"""Window that shows the focal spot expected from a wavefront."""

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from continuwave.core.psf import PointSpreadFunction, point_spread_function
from continuwave.core.zernike import ZERNIKE_TERMS, zernike_surface
from continuwave.gui import style

MEASURED = "Measured wavefront"
UPDATE_INTERVAL_MS = 150  # Live measurements redraw the window no more often than this
TERM_PIXELS = 128
FLAT_WAVEFRONT = np.zeros((TERM_PIXELS, TERM_PIXELS))


class PsfWindow(QWidget):
    """Sections of the 3D point spread function, above those of a flat wavefront."""

    def __init__(self, parent: QWidget):
        super().__init__(parent, Qt.WindowType.Window)
        self.setObjectName("window")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setWindowTitle("Point spread function")
        self._opd: np.ndarray | None = None
        self._opd_wavelength_nm = 0.0  # That of the measurement
        self._term_wavelength_nm = 0.0  # That of the settings, for the Zernike terms
        self._ideal_optics: tuple | None = None  # Those of the lower row, which rarely change

        self.source_box = QComboBox()
        self.source_box.addItems([MEASURED] + [name for _, _, name in ZERNIKE_TERMS[1:]])
        self.source_box.setToolTip("Wavefront to use")
        self.amplitude_box = self._number_box(-10, 10, 0.1, 0.05, "Size of the Zernike term")
        self.aperture_box = self._number_box(0.01, 1.6, 0.5, 0.05, "Numerical aperture")
        self.index_box = self._number_box(1.0, 1.7, 1.0, 0.01, "Refractive index at the focus")
        self.field_box = self._number_box(0.5, 3, 1.0, 0.5, "Size of the field shown")
        self.source_box.currentTextChanged.connect(self._on_source)

        controls = QHBoxLayout()
        for label, box in (
            ("Wavefront", self.source_box),
            ("Amplitude (waves RMS)", self.amplitude_box),
            ("NA", self.aperture_box),
            ("Refractive index", self.index_box),
            ("Field", self.field_box),
        ):
            controls.addWidget(QLabel(label))
            controls.addWidget(box)
        controls.addStretch()
        self.message_label = QLabel()

        graphics = pg.GraphicsLayoutWidget()
        self._images = [
            [self._add_section(graphics, row, column) for column in range(3)] for row in range(2)
        ]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.addLayout(controls)
        layout.addWidget(self.message_label)
        layout.addWidget(style.card(graphics), stretch=1)
        self.resize(950, 700)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.redraw)
        self._on_source(MEASURED)

    def set_wavefront(self, opd_waves: np.ndarray, wavelength_nm: float) -> None:
        """Use a new measurement. Redraws soon, if the window is open."""
        self._opd, self._opd_wavelength_nm = opd_waves, wavelength_nm
        self._schedule()

    def set_wavelength(self, wavelength_nm: float) -> None:
        """Wavelength for the Zernike terms, which need no measurement."""
        self._term_wavelength_nm = wavelength_nm
        self._schedule()

    def showEvent(self, event) -> None:
        """Bring the plots up to date when the window opens."""
        super().showEvent(event)
        self._schedule()

    def redraw(self) -> None:
        """Calculate and draw the sections."""
        source = self.source_box.currentText()
        if source == MEASURED:
            opd, wavelength_nm = self._opd, self._opd_wavelength_nm
        else:
            wavelength_nm = self._term_wavelength_nm
            index = self.source_box.currentIndex()
            opd = self.amplitude_box.value() * zernike_surface(index, TERM_PIXELS)
        if opd is None:
            self.message_label.setText("No measurement yet")
            return

        optics = (
            wavelength_nm,
            self.aperture_box.value(),
            self.index_box.value(),
            self.field_box.value(),
        )
        try:
            spot = point_spread_function(opd, *optics)
            if optics != self._ideal_optics:
                self._draw(1, "Flat wavefront", point_spread_function(FLAT_WAVEFRONT, *optics))
                self._ideal_optics = optics
        except ValueError as error:
            self.message_label.setText(str(error))
            return
        self._draw(0, source, spot)
        message = f"Brightest point: {spot.intensity.max():.2f} of that of a flat wavefront"
        if spot.brightest()[0] in (0, len(spot.z_um) - 1):
            message += ". The focus may be outside the field: increase it"
        self.message_label.setText(message)

    def _draw(self, row: int, name: str, spot: PointSpreadFunction) -> None:
        """Show three sections through the brightest point, each scaled to that point."""
        z, y, x = spot.brightest()
        peak = spot.intensity[z, y, x]
        lateral, axial = spot.lateral_um, spot.z_um
        for (plot, image), title, section, vertical in zip(
            self._images[row],
            ("xy", "xz", "yz"),
            (spot.intensity[z], spot.intensity[:, y, :], spot.intensity[:, :, x]),
            (lateral, axial, axial),
        ):
            image.setImage(section / peak, autoLevels=False, levels=(0, 1))
            image.setRect(_extent(lateral, vertical))
            plot.setTitle(f"{name}: {title}")

    def _add_section(self, graphics: pg.GraphicsLayoutWidget, row: int, column: int) -> tuple:
        plot = graphics.addPlot(row=row, col=column)
        plot.setMouseEnabled(False, False)
        plot.hideButtons()
        plot.invertY(column == 0)  # y increases downwards, as in the camera image
        plot.setLabel("bottom", ("x", "x", "y")[column] + " (µm)")
        plot.setLabel("left", ("y", "z", "z")[column] + " (µm)")
        image = pg.ImageItem()
        image.setColorMap(style.intensity_colours())
        plot.addItem(image)
        return plot, image

    def _number_box(
        self, low: float, high: float, value: float, step: float, tooltip: str
    ) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setRange(low, high)
        box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        box.setSingleStep(step)
        box.setValue(value)
        box.setKeyboardTracking(False)
        box.setToolTip(tooltip)
        box.valueChanged.connect(self._schedule)
        return box

    def _on_source(self, source: str) -> None:
        self.amplitude_box.setEnabled(source != MEASURED)
        self._schedule()

    def _schedule(self) -> None:
        if self.isVisible() and not self._timer.isActive():
            self._timer.start(UPDATE_INTERVAL_MS)


def _extent(horizontal: np.ndarray, vertical: np.ndarray) -> QRectF:
    """Rectangle that puts the centre of each pixel at its position."""
    step_x, step_y = horizontal[1] - horizontal[0], vertical[1] - vertical[0]
    return QRectF(
        horizontal[0] - step_x / 2,
        vertical[0] - step_y / 2,
        step_x * len(horizontal),
        step_y * len(vertical),
    )

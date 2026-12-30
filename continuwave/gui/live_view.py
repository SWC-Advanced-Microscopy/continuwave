"""The camera image, with the reference overlay and the region of interest."""

import cv2
import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from continuwave.core.sensor import Region
from continuwave.gui import style

DISPLAY_SIDE_PX = 800  # Larger images are downscaled for display
SMALLEST_REGION_PX = 64


def _for_display(image: np.ndarray) -> np.ndarray:
    """A small 8-bit copy of a square image."""
    if image.shape[0] > DISPLAY_SIDE_PX:
        size = (DISPLAY_SIDE_PX, DISPLAY_SIDE_PX)
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    if image.dtype != np.uint8:
        image = cv2.convertScaleAbs(image, alpha=255 / max(float(image.max()), 1))
    return image


class LiveView(QWidget):
    """Shows frames. With a reference, it is copper and the frame is blue: together, cream."""

    region_changed = pyqtSignal(object)  # Region, or None

    def __init__(self):
        super().__init__()
        graphics = pg.GraphicsLayoutWidget()
        self._view = graphics.addViewBox(lockAspect=True, invertY=True, enableMouse=False)
        self.image_item = pg.ImageItem()
        self._view.addItem(self.image_item)

        self.roi = pg.ROI(
            (0, 0), (1, 1), aspectLocked=True, pen=pg.mkPen(style.ACCENT_BRIGHT, width=2)
        )
        self.roi.addScaleHandle((1, 1), (0, 0))
        self.roi.addScaleHandle((0, 0), (1, 1))
        self.roi.setVisible(False)
        self.roi.sigRegionChangeFinished.connect(self._emit_region)
        self._view.addItem(self.roi)

        self.message_label = QLabel()  # Below the image, always there so that nothing moves
        self.message_label.setWordWrap(True)
        self.message_label.setObjectName("warning")
        self.message_label.setFixedHeight(3 * self.message_label.fontMetrics().lineSpacing() + 4)

        self.overlay_box = QCheckBox("Reference overlay")
        self.overlay_box.setChecked(True)
        self.overlay_box.setToolTip("Reference copper, live blue")
        self.overlay_box.toggled.connect(self._redraw)
        self.roi_box = QCheckBox("Region of interest")
        self.roi_box.setToolTip("Analyse only a square part")
        self.roi_box.toggled.connect(self._toggle_roi)

        boxes = QHBoxLayout()
        boxes.addWidget(self.overlay_box)
        boxes.addWidget(self.roi_box)
        boxes.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.addWidget(graphics, stretch=1)
        content_layout.addWidget(self.message_label)
        layout.addWidget(style.card(content, "Camera"), stretch=1)
        layout.addLayout(boxes)

        self._side = 0
        self._frame: np.ndarray | None = None
        self._reference: np.ndarray | None = None
        self._small_reference: np.ndarray | None = None

    def region(self) -> Region | None:
        """The region of interest in image pixels, or None when it is off."""
        if not self.roi_box.isChecked() or not self._side:
            return None
        side = int(np.clip(round(self.roi.size().x()), SMALLEST_REGION_PX, self._side))
        left = int(np.clip(round(self.roi.pos().x()), 0, self._side - side))
        top = int(np.clip(round(self.roi.pos().y()), 0, self._side - side))
        return Region(left, top, side)

    def set_region(self, region: Region | None) -> None:
        """Move the region of interest, or turn it off."""
        self.roi_box.setChecked(region is not None)
        if region is not None:
            self.roi.setPos((region.left, region.top), finish=False)
            self.roi.setSize((region.side, region.side), finish=False)
        self._emit_region()

    def show_frame(self, frame: np.ndarray) -> None:
        """Display a square frame."""
        self._frame = frame
        self.image_item.setOpacity(1)
        if frame.shape[0] != self._side:
            self._set_side(frame.shape[0])
        self._redraw()

    def show_message(self, message: str, image_is_old: bool) -> None:
        """Show what the camera has to say. An image that is out of date is dimmed."""
        self.message_label.setText(message)
        self.image_item.setOpacity(0.25 if image_is_old else 1)

    def set_reference(self, reference: np.ndarray | None) -> None:
        """Set or clear the reference shown under the frames."""
        self._reference = reference
        self._small_reference = None if reference is None else _for_display(reference)
        self._redraw()

    def _set_side(self, side: int) -> None:
        """Fit the view and the region to a new image size."""
        self._side = side
        self._view.setRange(QRectF(0, 0, side, side), padding=0.01)
        self.roi.maxBounds = QRectF(0, 0, side, side)
        self.roi.setPos((side / 8, side / 8), finish=False)
        self.roi.setSize((side * 3 / 4, side * 3 / 4), finish=False)
        self._emit_region()

    def _redraw(self) -> None:
        if self._frame is None:
            return
        shown = _for_display(self._frame)
        reference = self._small_reference
        overlay = self.overlay_box.isChecked() and reference is not None
        if overlay and reference.shape == shown.shape:
            shown = cv2.merge(
                [
                    cv2.addWeighted(reference, ours / 255, shown, theirs / 255, 0)
                    for ours, theirs in zip(style.REFERENCE_RGB, style.LIVE_RGB)
                ]
            )
        self.image_item.setImage(shown, autoLevels=False, levels=(0, 255))
        self.image_item.setRect(QRectF(0, 0, self._side, self._side))

    def _toggle_roi(self, on: bool) -> None:
        self.roi.setVisible(on)
        self._emit_region()

    def _emit_region(self) -> None:
        self.region_changed.emit(self.region())

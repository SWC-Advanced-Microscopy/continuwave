"""The PyQt6 window of the wavefront sensor."""

import pyqtgraph as pg

# Images are (row, column) arrays. Set here so that it holds before any image item is made
pg.setConfigOptions(imageAxisOrder="row-major")

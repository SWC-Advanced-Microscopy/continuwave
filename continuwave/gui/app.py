"""Start the wavefront sensor window."""

import argparse
import sys

from PyQt6.QtWidgets import QApplication

from continuwave.gui import style
from continuwave.gui.main_window import MainWindow


def main() -> None:
    """Run the program. ``--simulated`` uses the example images instead of a camera."""
    parser = argparse.ArgumentParser(description="ContinuWave: diffuser wavefront sensor")
    parser.add_argument("--simulated", action="store_true", help="use the simulated camera")
    arguments, qt_arguments = parser.parse_known_args()

    app = QApplication(sys.argv[:1] + qt_arguments)
    style.apply(app)
    window = MainWindow(simulated=arguments.simulated)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

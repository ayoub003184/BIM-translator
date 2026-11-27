"""Entry point: python main.py (run from the project root)."""
import sys

# Pre-load TensorFlow before PyQt6 on Windows to avoid a DLL initialization
# conflict inside _pywrap_tensorflow_internal when Qt loads first.
try:
    import tensorflow as _tf  # noqa: F401
except Exception:
    pass

from PyQt6.QtWidgets import QApplication

from src.ui.app_window import AppWindow


def main() -> None:
    app = QApplication(sys.argv)
    window = AppWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

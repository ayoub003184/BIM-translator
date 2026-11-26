"""Entry point: python main.py (run from the project root)."""
import sys

from PyQt6.QtWidgets import QApplication

from src.ui.app_window import AppWindow


def main() -> None:
    app = QApplication(sys.argv)
    window = AppWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

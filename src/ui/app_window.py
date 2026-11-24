"""Main window. For now it only holds the translation view."""
from PyQt6.QtWidgets import QMainWindow

from src.ui.translation_view import TranslationView


class AppWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("BIM Translator")
        self.translation_view = TranslationView()
        self.setCentralWidget(self.translation_view)

    def closeEvent(self, event) -> None:
        """Release the camera before the window closes."""
        self.translation_view.stop_camera()
        super().closeEvent(event)

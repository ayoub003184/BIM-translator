"""Main window: a navigation bar plus one page per screen."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QButtonGroup, QHBoxLayout, QLabel, QMainWindow,
                             QPushButton, QStackedWidget, QVBoxLayout, QWidget)

from src.audio.tts_engine import TTSEngine
from src.ui.translation_view import TranslationView
from src.utils.model_adapter import DummyModelAdapter, ModelAdapter, ModelLoadError

# Used only if A's load_vocabulary() is not available yet.
PLACEHOLDER_VOCABULARY = [
    {"id": "placeholder_1", "label_ms": "Contoh 1"},
    {"id": "placeholder_2", "label_ms": "Contoh 2"},
    {"id": "placeholder_3", "label_ms": "Contoh 3"},
]


def load_vocabulary_or_placeholder() -> tuple[list[dict], str]:
    """Uses A's vocabulary loader when it exists; otherwise placeholder labels."""
    try:
        from src.utils.vocabulary import load_vocabulary
        return load_vocabulary(), ""
    except Exception:
        return PLACEHOLDER_VOCABULARY, "placeholder labels"


def create_model_adapter():
    """Returns (adapter, status text). Falls back to the dummy model with a visible warning."""
    try:
        adapter = ModelAdapter()
        return adapter, f"Model {adapter.model_version} loaded"
    except ModelLoadError as exc:
        vocabulary, note = load_vocabulary_or_placeholder()
        status = f"⚠ Placeholder model, predictions are NOT real ({exc})"
        if note:
            status += f"; {note}"
        return DummyModelAdapter(vocabulary), status


class AppWindow(QMainWindow):
    PAGE_NAMES = ("Translation", "Quiz", "Practice")

    def __init__(self):
        super().__init__()
        self.setWindowTitle("BIM Translator")
        self.resize(1000, 760)

        self.adapter, model_status = create_model_adapter()
        self.tts = TTSEngine()

        # Pages. Quiz and Practice are placeholders until C's views are ready.
        self.translation_view = TranslationView(self.adapter, self.tts, model_status)
        self.quiz_page = self._placeholder("Quiz — coming soon")
        self.practice_page = self._placeholder("Live practice — coming soon")

        self.pages = QStackedWidget()
        for page in (self.translation_view, self.quiz_page, self.practice_page):
            self.pages.addWidget(page)

        # Navigation bar: one checkable button per page; only one can be active.
        self.nav_group = QButtonGroup(self)
        nav_layout = QHBoxLayout()
        for index, name in enumerate(self.PAGE_NAMES):
            button = QPushButton(name)
            button.setCheckable(True)
            self.nav_group.addButton(button, index)
            nav_layout.addWidget(button)
        self.nav_group.button(0).setChecked(True)
        self.nav_group.idClicked.connect(self.show_page)

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.addLayout(nav_layout)
        layout.addWidget(self.pages, stretch=1)
        self.setCentralWidget(central)

        self.statusBar().showMessage("Ready")

    def show_page(self, index: int) -> None:
        """Switches page. Leaving the translation page releases the camera."""
        if index == self.pages.currentIndex():
            return
        if self.pages.currentWidget() is self.translation_view:
            self.translation_view.stop_camera()
        self.pages.setCurrentIndex(index)
        self.statusBar().showMessage(f"{self.PAGE_NAMES[index]} page")

    @staticmethod
    def _placeholder(text: str) -> QLabel:
        label = QLabel(text)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        return label

    def closeEvent(self, event) -> None:
        """Release the camera, worker threads and speech before the window closes."""
        self.translation_view.stop_camera()
        self.tts.shutdown()
        super().closeEvent(event)

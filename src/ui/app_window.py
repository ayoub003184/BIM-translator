"""Main window: BIMT top pill navigation bar plus one page per screen."""
# Load TensorFlow before PyQt6 on Windows so _pywrap_tensorflow_internal
# initializes cleanly even when AppWindow is imported directly.
try:
    import tensorflow as _tf  # noqa: F401
except Exception:
    pass

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from src.audio.tts_engine import TTSEngine
from src.ui.quiz_view import PracticeView, QuizView
from src.ui.theme import (
    APP_STYLESHEET,
    FONT_FAMILY,
    TEXT_MUTED,
    TEXT_PRIMARY,
    build_brand_curve_pixmap,
    build_logo_pixmap,
    build_wordmark_label,
    ensure_fonts_loaded,
)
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
        ensure_fonts_loaded()
        app_inst = QApplication.instance()
        if app_inst is not None:
            app_inst.setFont(QFont(FONT_FAMILY, 10))
        self.setWindowTitle("BIMT")
        self.resize(1060, 820)
        self.setStyleSheet(APP_STYLESHEET)

        self.adapter, model_status = create_model_adapter()
        self.tts = TTSEngine()
        vocabulary, _ = load_vocabulary_or_placeholder()

        self.translation_view = TranslationView(self.adapter, self.tts, model_status)
        self.quiz_page = QuizView(vocabulary)
        self.practice_page = PracticeView(self.adapter, vocabulary, model_status)

        self.pages = QStackedWidget()
        for page in (self.translation_view, self.quiz_page, self.practice_page):
            self.pages.addWidget(page)

        # --- Top floating pill navigation bar (KlinikAku-inspired layout) ---
        nav_bar = QFrame()
        nav_bar.setObjectName("TopNavBar")
        nav_bar_layout = QHBoxLayout(nav_bar)
        nav_bar_layout.setContentsMargins(18, 10, 18, 10)
        nav_bar_layout.setSpacing(14)

        # Left: BIMT vector icon + wordmark
        brand_layout = QHBoxLayout()
        brand_layout.setSpacing(10)
        logo_icon = QLabel()
        logo_icon.setPixmap(build_logo_pixmap(36))
        wordmark_box = QVBoxLayout()
        wordmark_box.setSpacing(0)
        wordmark_box.setContentsMargins(0, 0, 0, 0)
        wordmark_box.addWidget(build_wordmark_label())
        curve = QLabel()
        curve.setPixmap(build_brand_curve_pixmap(58, 8))
        wordmark_box.addWidget(curve)
        brand_layout.addWidget(logo_icon)
        brand_layout.addLayout(wordmark_box)
        nav_bar_layout.addLayout(brand_layout)

        nav_bar_layout.addStretch(1)

        # Center: Pill tabs
        self.nav_group = QButtonGroup(self)
        tabs_layout = QHBoxLayout()
        tabs_layout.setSpacing(8)
        for index, name in enumerate(self.PAGE_NAMES):
            button = QPushButton(name)
            button.setObjectName("NavTabButton")
            button.setCheckable(True)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.nav_group.addButton(button, index)
            tabs_layout.addWidget(button)
        self.nav_group.button(0).setChecked(True)
        self.nav_group.idClicked.connect(self.show_page)
        nav_bar_layout.addLayout(tabs_layout)

        nav_bar_layout.addStretch(1)

        # Right: Model status badge matching top-right profile/action cluster
        right_cluster = QHBoxLayout()
        right_cluster.setSpacing(10)
        badge = QLabel("AI")
        badge.setObjectName("StatusBadgeIcon")
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setFixedSize(34, 34)
        is_placeholder = "Placeholder" in model_status
        version_text = getattr(self.adapter, "model_version", "Demo")
        meta_label = QLabel(
            f'<span style="color:{TEXT_MUTED}; font-size:11px;">BIM Signs ({len(vocabulary)})</span><br>'
            f'<span style="color:{TEXT_PRIMARY}; font-weight:700; font-size:12px;">'
            f'{"Demo Mode" if is_placeholder else f"BIMT {version_text}"}</span>'
        )
        right_cluster.addWidget(badge)
        right_cluster.addWidget(meta_label)
        nav_bar_layout.addLayout(right_cluster)

        central = QWidget()
        central.setObjectName("AppCentral")
        layout = QVBoxLayout(central)
        layout.setContentsMargins(20, 16, 20, 12)
        layout.setSpacing(14)
        layout.addWidget(nav_bar)
        layout.addWidget(self.pages, stretch=1)
        self.setCentralWidget(central)

        self.statusBar().showMessage("Ready")

    def show_page(self, index: int) -> None:
        """Switches page. Leaving a camera page releases its camera cleanly."""
        if index == self.pages.currentIndex():
            return
        current = self.pages.currentWidget()
        if current is self.translation_view:
            self.translation_view.stop_camera()
        elif current is self.practice_page:
            self.practice_page.stop_camera()
        self.pages.setCurrentIndex(index)
        self.statusBar().showMessage(f"{self.PAGE_NAMES[index]} page")

    def closeEvent(self, event) -> None:
        """Release the camera, worker threads and speech before the window closes."""
        self.translation_view.stop_camera()
        self.practice_page.stop_camera()
        self.tts.shutdown()
        super().closeEvent(event)

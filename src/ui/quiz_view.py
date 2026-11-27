"""Interactive Quiz and Live Sign Practice screens for BIMT (PyQt6)."""

from __future__ import annotations

from pathlib import Path
import queue
from typing import Any

import cv2
from PyQt6.QtCore import QSize, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QFont, QImage, QMovie, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.quiz.practice_evaluator import PracticeEvaluator, PracticeState
from src.quiz.quiz_engine import QuizEngine, QuizMode, QuizOption, QuizQuestion
from src.ui.theme import (
    BG_CARD_INNER,
    BLUE_PRIMARY,
    BORDER_SUBTLE,
    ERROR_RED,
    FONT_FAMILY,
    SUCCESS_GREEN,
    TEXT_MUTED,
    TEXT_PRIMARY,
    WARNING_AMBER,
)
from src.utils import config
from src.utils.translations import format_bilingual
from src.vision.camera_worker import CameraWorker
from src.vision.mediapipe_extractor import draw_landmarks_on_frame
from src.vision.prediction_worker import default_extractor_factory, detected_groups

VIDEO_EXTENSIONS = (".mp4", ".webm", ".avi", ".mov")


def resolve_preview_media(asset_rel_path: str) -> Path | None:
    """Resolve sign preview path, preferring real video (.mp4/.webm/.avi) over .gif."""
    if not asset_rel_path:
        return None
    base_path = config.PROJECT_ROOT / asset_rel_path
    for ext in VIDEO_EXTENSIONS:
        candidate = base_path.with_suffix(ext)
        if candidate.is_file():
            return candidate
    if base_path.is_file():
        return base_path
    return None


class _PreviewWidget(QLabel):
    """Plays real sign videos (.mp4/.webm/.avi) via OpenCV or animated GIFs via QMovie."""

    def __init__(self, size: QSize = QSize(210, 210), parent: QWidget | None = None):
        super().__init__(parent)
        self._target_size = size
        self._movie: QMovie | None = None
        self._video_frames: list[QPixmap] = []
        self._video_idx = 0
        self._video_timer = QTimer(self)
        self._video_timer.timeout.connect(self._advance_video_frame)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setFixedSize(size)
        self.setWordWrap(True)
        self.setStyleSheet(
            "background-color: #12161f; color: #cbd5e1; "
            "border: 1px solid #e5e7eb; border-radius: 14px;"
        )

    def load_preview(self, asset_rel_path: str, fallback_text: str = "") -> None:
        self.clear_preview()
        resolved = resolve_preview_media(asset_rel_path)
        if resolved is None:
            note = Path(asset_rel_path).name if asset_rel_path else "No preview"
            self.setText(f"{note}\n{fallback_text}".strip())
            return

        if resolved.suffix.lower() in VIDEO_EXTENSIONS:
            if self._load_video_frames(resolved):
                return

        movie = QMovie(str(resolved))
        if not movie.isValid():
            self.setText(f"Unavailable\n({resolved.name})")
            return

        movie.setScaledSize(self._target_size - QSize(10, 10))
        self._movie = movie
        self.setMovie(movie)
        movie.start()

    def _load_video_frames(self, video_path: Path) -> bool:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return False
        frames: list[QPixmap] = []
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        if fps <= 1.0 or fps > 60.0:
            fps = 15.0
        target_w = max(40, self._target_size.width() - 10)
        target_h = max(40, self._target_size.height() - 10)
        try:
            while len(frames) < 120:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                h, w, ch = frame_rgb.shape
                img = QImage(
                    frame_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888
                ).copy()
                pix = QPixmap.fromImage(img).scaled(
                    target_w,
                    target_h,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                frames.append(pix)
        finally:
            cap.release()

        if not frames:
            return False

        self._video_frames = frames
        self._video_idx = 0
        self.setPixmap(self._video_frames[0])
        self._video_timer.start(max(30, int(1000.0 / fps)))
        return True

    def _advance_video_frame(self) -> None:
        if not self._video_frames:
            self._video_timer.stop()
            return
        self._video_idx = (self._video_idx + 1) % len(self._video_frames)
        self.setPixmap(self._video_frames[self._video_idx])

    @property
    def has_media(self) -> bool:
        return bool(self._video_frames) or self._movie is not None

    def clear_preview(self) -> None:
        self._video_timer.stop()
        self._video_frames.clear()
        self._video_idx = 0
        if self._movie is not None:
            self._movie.stop()
            self.setMovie(None)
            self._movie.deleteLater()
            self._movie = None
        self.clear()


class QuizView(QWidget):
    """Bidirectional BIM Quiz screen (Sign -> Word and Word -> Sign)."""

    def __init__(self, vocabulary: list[dict[str, str]], parent: QWidget | None = None):
        super().__init__(parent)
        self.engine = QuizEngine(vocabulary, prefer_video_previews=True)
        self.current_mode = QuizMode.SIGN_TO_WORD
        self.current_question: QuizQuestion | None = None
        self._answered = False

        # --- Page Header ---
        header_box = QVBoxLayout()
        header_box.setSpacing(2)
        title_label = QLabel("Quiz")
        title_label.setObjectName("PageTitle")
        header_box.addWidget(title_label)

        # --- Card 1: Mode & Score Bar ---
        controls_card = QFrame()
        controls_card.setObjectName("SectionCard")
        mode_bar = QHBoxLayout(controls_card)
        mode_bar.setContentsMargins(18, 12, 18, 12)
        mode_bar.setSpacing(10)

        self.mode_group = QButtonGroup(self)
        self.sign_to_word_btn = QPushButton("Sign -> Word")
        self.sign_to_word_btn.setObjectName("ModePill")
        self.sign_to_word_btn.setCheckable(True)
        self.sign_to_word_btn.setChecked(True)
        self.sign_to_word_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self.word_to_sign_btn = QPushButton("Word -> Sign")
        self.word_to_sign_btn.setObjectName("ModePill")
        self.word_to_sign_btn.setCheckable(True)
        self.word_to_sign_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self.mode_group.addButton(self.sign_to_word_btn, 0)
        self.mode_group.addButton(self.word_to_sign_btn, 1)
        self.mode_group.idClicked.connect(self._on_mode_changed)

        self.stats_label = QLabel()
        self.stats_label.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.stats_label.setStyleSheet(
            f"color: {TEXT_PRIMARY}; font-size: 13px; font-weight: 600;"
        )

        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setObjectName("SecondaryPill")
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.clicked.connect(self._on_reset_clicked)

        mode_bar.addWidget(self.sign_to_word_btn)
        mode_bar.addWidget(self.word_to_sign_btn)
        mode_bar.addStretch(1)
        mode_bar.addWidget(self.stats_label)
        mode_bar.addWidget(self.reset_btn)

        # --- Card 2: Question & Options Stage ---
        stage_card = QFrame()
        stage_card.setObjectName("SectionCard")
        stage_layout = QVBoxLayout(stage_card)
        stage_layout.setContentsMargins(18, 16, 18, 16)
        stage_layout.setSpacing(12)

        self.prompt_title = QLabel()
        self.prompt_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        prompt_font = QFont(FONT_FAMILY, 20)
        prompt_font.setBold(True)
        self.prompt_title.setFont(prompt_font)
        self.prompt_title.setStyleSheet(f"color: {TEXT_PRIMARY};")

        self.prompt_preview = _PreviewWidget(QSize(220, 220))

        self.options_grid = QGridLayout()
        self.options_grid.setSpacing(12)
        self._option_cards: list[tuple[QFrame, _PreviewWidget, QPushButton]] = []
        for idx in range(self.engine.num_options):
            card = QFrame()
            card.setObjectName("InnerWhiteCard")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(10, 10, 10, 10)
            card_layout.setSpacing(8)
            preview = _PreviewWidget(QSize(160, 160))
            btn = QPushButton(f"Option {idx + 1}")
            btn.setObjectName("QuizOptionButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setMinimumHeight(42)
            btn.clicked.connect(lambda _checked=False, i=idx: self._on_option_clicked(i))
            card_layout.addWidget(preview, alignment=Qt.AlignmentFlag.AlignCenter)
            card_layout.addWidget(btn)
            self.options_grid.addWidget(card, idx // 2, idx % 2)
            self._option_cards.append((card, preview, btn))

        bottom_row = QHBoxLayout()
        self.feedback_label = QLabel("")
        self.feedback_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        feedback_font = QFont(FONT_FAMILY, 13)
        feedback_font.setBold(True)
        self.feedback_label.setFont(feedback_font)

        self.next_btn = QPushButton("Next")
        self.next_btn.setObjectName("PrimaryButton")
        self.next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.next_btn.setMinimumHeight(38)
        self.next_btn.clicked.connect(self.load_next_question)

        bottom_row.addWidget(self.feedback_label, stretch=1)
        bottom_row.addWidget(self.next_btn)

        stage_layout.addWidget(self.prompt_title)
        stage_layout.addWidget(self.prompt_preview, alignment=Qt.AlignmentFlag.AlignCenter)
        stage_layout.addLayout(self.options_grid, stretch=1)
        stage_layout.addLayout(bottom_row)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addLayout(header_box)
        layout.addWidget(controls_card)
        layout.addWidget(stage_card, stretch=1)

        self._update_stats_label()
        self.load_next_question()

    def _on_mode_changed(self, button_id: int) -> None:
        self.current_mode = (
            QuizMode.SIGN_TO_WORD if button_id == 0 else QuizMode.WORD_TO_SIGN
        )
        self.load_next_question()

    def _on_reset_clicked(self) -> None:
        self.engine.reset()
        self._update_stats_label()
        self.load_next_question()

    def _update_stats_label(self) -> None:
        s = self.engine.stats
        self.stats_label.setText(
            f"Score: {s.score}/{s.attempts} ({s.accuracy:.0%}) · Streak: {s.streak}"
        )

    def load_next_question(self) -> None:
        self._answered = False
        self.feedback_label.setText("")
        self.feedback_label.setStyleSheet("")
        self.current_question = self.engine.next_question(self.current_mode)

        is_s2w = self.current_mode == QuizMode.SIGN_TO_WORD
        if is_s2w:
            self.prompt_title.setText("Which sign is this?")
            self.prompt_preview.setVisible(True)
            self.prompt_preview.load_preview(self.current_question.target.preview_asset)
        else:
            self.prompt_title.setText(
                format_bilingual(
                    self.current_question.target.class_id,
                    self.current_question.target.label_ms,
                )
            )
            self.prompt_preview.clear_preview()
            self.prompt_preview.setVisible(False)

        for idx, (card, preview, btn) in enumerate(self._option_cards):
            card.setStyleSheet(
                f"background-color: {BG_CARD_INNER}; border: 1px solid {BORDER_SUBTLE}; border-radius: 16px;"
            )
            if idx < len(self.current_question.options):
                opt: QuizOption = self.current_question.options[idx]
                card.setVisible(True)
                btn.setEnabled(True)
                if is_s2w:
                    preview.clear_preview()
                    preview.setVisible(False)
                    btn.setText(format_bilingual(opt.class_id, opt.label_ms))
                else:
                    preview.setVisible(True)
                    preview.load_preview(opt.preview_asset)
                    btn.setText(f"Sign {idx + 1}")
            else:
                card.setVisible(False)

        self.next_btn.setEnabled(False)

    def _on_option_clicked(self, index: int) -> None:
        if self._answered or self.current_question is None:
            return
        if index >= len(self.current_question.options):
            return

        selected_opt = self.current_question.options[index]
        result = self.engine.submit_answer(self.current_question, selected_opt.class_id)
        self._answered = True

        for idx, (card, _preview, btn) in enumerate(self._option_cards):
            btn.setEnabled(False)
            if idx >= len(self.current_question.options):
                continue
            opt = self.current_question.options[idx]
            if opt.class_id == result.correct_id:
                card.setStyleSheet(
                    f"background-color: #F0FDF4; border: 2px solid {SUCCESS_GREEN}; border-radius: 16px;"
                )
            elif idx == index and not result.is_correct:
                card.setStyleSheet(
                    f"background-color: #FEF2F2; border: 2px solid {ERROR_RED}; border-radius: 16px;"
                )

        correct_bilingual = format_bilingual(result.correct_id, result.correct_label_ms)
        if result.is_correct:
            self.feedback_label.setText(f"Correct — {correct_bilingual}")
            self.feedback_label.setStyleSheet(f"color: {SUCCESS_GREEN};")
        else:
            self.feedback_label.setText(f"Answer: {correct_bilingual}")
            self.feedback_label.setStyleSheet(f"color: {ERROR_RED};")

        self._update_stats_label()
        self.next_btn.setEnabled(True)


class _PracticeExtractorWorker(QThread):
    """Background landmark extractor for live sign practice (never blocks GUI)."""

    vector_ready = pyqtSignal(object)
    overlay_ready = pyqtSignal(object, dict)
    error = pyqtSignal(str)

    def __init__(self, extractor_factory=default_extractor_factory, parent=None):
        super().__init__(parent)
        self.extractor_factory = extractor_factory
        self._frames: queue.Queue = queue.Queue(maxsize=1)
        self._running = False

    def submit(self, frame_bgr) -> None:
        try:
            self._frames.put_nowait(frame_bgr)
        except queue.Full:
            try:
                self._frames.get_nowait()
            except queue.Empty:
                pass
            self._frames.put_nowait(frame_bgr)

    def run(self) -> None:
        self._running = True
        extractor = None
        try:
            extractor = self.extractor_factory()
        except Exception as exc:
            self.error.emit(f"Landmark extractor unavailable: {exc}")
            return

        try:
            while self._running:
                try:
                    frame_bgr = self._frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    vector, results = extractor.extract(frame_bgr)
                except Exception as exc:
                    self.error.emit(f"Extraction failed: {exc}")
                    continue
                groups = detected_groups(results)
                self.overlay_ready.emit(results, groups)
                self.vector_ready.emit(vector)
        finally:
            if extractor is not None:
                extractor.close()

    def stop(self) -> None:
        self._running = False
        self.wait()


class PracticeView(QWidget):
    """Live Word-to-Sign practice screen backed by PracticeEvaluator + ModelAdapter."""

    def __init__(
        self,
        adapter: Any,
        vocabulary: list[dict[str, str]],
        model_status: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.adapter = adapter
        self.vocabulary = vocabulary
        self.evaluator = PracticeEvaluator(
            adapter,
            vocabulary,
            prefer_video_previews=True,
        )

        self.camera_worker: CameraWorker | None = None
        self.extractor_worker: _PracticeExtractorWorker | None = None
        self._latest_results = None
        self._hands_visible = False
        self._no_hands_streak = 0

        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(1000)
        self._countdown_timer.timeout.connect(self._on_countdown_tick)

        # --- Page Header ---
        header_box = QVBoxLayout()
        header_box.setSpacing(2)
        title_label = QLabel("Practice")
        title_label.setObjectName("PageTitle")
        self.model_status_label = QLabel(model_status)
        self.model_status_label.setObjectName("AccentStatus")
        if "Placeholder" in model_status:
            self.model_status_label.setStyleSheet(f"color: {ERROR_RED}; font-weight: 600;")
        header_box.addWidget(title_label)
        header_box.addWidget(self.model_status_label)

        # --- Card 1: Target Sign & Attempt Controls ---
        top_card = QFrame()
        top_card.setObjectName("SectionCard")
        top_bar = QHBoxLayout(top_card)
        top_bar.setContentsMargins(18, 12, 18, 12)
        top_bar.setSpacing(10)

        self.target_combo = QComboBox()
        for entry in vocabulary:
            self.target_combo.addItem(
                format_bilingual(entry["id"], entry["label_ms"]),
                entry["id"],
            )
        self.target_combo.currentIndexChanged.connect(self._on_target_selected)

        self.random_btn = QPushButton("Random")
        self.random_btn.setObjectName("SecondaryPill")
        self.random_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.random_btn.clicked.connect(self._on_random_target)

        self.hint_checkbox = QCheckBox("Hint")
        self.hint_checkbox.toggled.connect(self._on_hint_toggled)

        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_btn.clicked.connect(self.start_attempt)

        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setObjectName("SecondaryPill")
        self.cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_attempt)

        top_bar.addWidget(self.target_combo, stretch=1)
        top_bar.addWidget(self.random_btn)
        top_bar.addWidget(self.hint_checkbox)
        top_bar.addWidget(self.start_btn)
        top_bar.addWidget(self.cancel_btn)

        # --- Card 2: Practice Stage & Feedback ---
        stage_card = QFrame()
        stage_card.setObjectName("SectionCard")
        stage_card_layout = QVBoxLayout(stage_card)
        stage_card_layout.setContentsMargins(18, 14, 18, 14)
        stage_card_layout.setSpacing(10)

        self.prompt_label = QLabel()
        self.prompt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        prompt_font = QFont(FONT_FAMILY, 22)
        prompt_font.setBold(True)
        self.prompt_label.setFont(prompt_font)
        self.prompt_label.setStyleSheet(f"color: {TEXT_PRIMARY};")

        stage_layout = QHBoxLayout()
        stage_layout.setSpacing(14)
        self.video_label = QLabel("Camera off")
        self.video_label.setObjectName("CameraStage")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(480, 320)
        self.video_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )

        self.hint_preview = _PreviewWidget(QSize(210, 210))
        self.hint_preview.setVisible(False)

        stage_layout.addWidget(self.video_label, stretch=1)
        stage_layout.addWidget(self.hint_preview)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, self.evaluator.required_frames)
        self.progress_bar.setValue(0)

        feedback_card = QFrame()
        feedback_card.setObjectName("InnerWhiteCard")
        feedback_layout = QVBoxLayout(feedback_card)
        feedback_layout.setContentsMargins(14, 10, 14, 10)

        self.state_label = QLabel("Ready")
        self.state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        state_font = QFont(FONT_FAMILY, 14)
        state_font.setBold(True)
        self.state_label.setFont(state_font)
        feedback_layout.addWidget(self.state_label)

        stage_card_layout.addWidget(self.prompt_label)
        stage_card_layout.addLayout(stage_layout, stretch=1)
        stage_card_layout.addWidget(self.progress_bar)
        stage_card_layout.addWidget(feedback_card)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addLayout(header_box)
        layout.addWidget(top_card)
        layout.addWidget(stage_card, stretch=1)

        self._select_target_in_combo(self.evaluator.start_prompt().class_id)

    def _select_target_in_combo(self, class_id: str) -> None:
        idx = self.target_combo.findData(class_id)
        if idx >= 0:
            self.target_combo.blockSignals(True)
            self.target_combo.setCurrentIndex(idx)
            self.target_combo.blockSignals(False)
        self._refresh_target_display()

    def _on_target_selected(self, index: int) -> None:
        class_id = self.target_combo.itemData(index)
        if class_id:
            self._countdown_timer.stop()
            self.evaluator.start_prompt(str(class_id))
            self._refresh_target_display()

    def _on_random_target(self) -> None:
        self._countdown_timer.stop()
        target = self.evaluator.start_prompt()
        self._select_target_in_combo(target.class_id)

    def _on_hint_toggled(self, checked: bool) -> None:
        self.hint_preview.setVisible(checked)
        if checked and self.evaluator.target is not None:
            self.hint_preview.load_preview(self.evaluator.target.preview_asset)
        else:
            self.hint_preview.clear_preview()

    def _refresh_target_display(self) -> None:
        target = self.evaluator.target
        if target is None:
            return
        self.prompt_label.setText(format_bilingual(target.class_id, target.label_ms))
        self.progress_bar.setValue(0)
        self.state_label.setStyleSheet(f"color: {BLUE_PRIMARY};")
        self.state_label.setText("Press Start")
        if self.hint_checkbox.isChecked():
            self.hint_preview.load_preview(target.preview_asset)

    def _ensure_workers_running(self) -> None:
        if self.extractor_worker is None:
            self.extractor_worker = _PracticeExtractorWorker()
            self.extractor_worker.overlay_ready.connect(self._on_overlay_ready)
            self.extractor_worker.vector_ready.connect(self._on_vector_ready)
            self.extractor_worker.error.connect(self._on_worker_error)
            self.extractor_worker.start()

        if self.camera_worker is None:
            self.camera_worker = CameraWorker()
            self.camera_worker.frame_ready.connect(self._on_frame_ready)
            self.camera_worker.error.connect(self._on_worker_error)
            self.camera_worker.finished.connect(self._on_camera_finished)
            self.camera_worker.start()

    def _on_overlay_ready(self, results, groups: dict) -> None:
        has_hand = bool(groups.get("left_hand") or groups.get("right_hand"))
        self._hands_visible = has_hand
        if has_hand:
            self._no_hands_streak = 0
            self._latest_results = results
        else:
            self._no_hands_streak += 1
            if self._no_hands_streak >= config.NO_HANDS_RESET_FRAMES:
                self._latest_results = None
            else:
                self._latest_results = results

    def start_attempt(self) -> None:
        if self.evaluator.target is None:
            self.evaluator.start_prompt()
        self._no_hands_streak = 0
        self._ensure_workers_running()
        state = self.evaluator.begin_countdown()
        self.progress_bar.setValue(0)
        self.state_label.setStyleSheet(f"color: {BLUE_PRIMARY};")
        self.cancel_btn.setEnabled(True)
        self.start_btn.setEnabled(False)
        if state == PracticeState.COUNTDOWN:
            self.state_label.setText(f"Get ready... {self.evaluator.countdown_remaining}")
            self._countdown_timer.start()
        else:
            self.state_label.setText("Sign now!")

    def _on_countdown_tick(self) -> None:
        state = self.evaluator.tick_countdown()
        if state == PracticeState.COUNTDOWN:
            self.state_label.setText(f"Get ready... {self.evaluator.countdown_remaining}")
        elif state == PracticeState.CAPTURING:
            self._countdown_timer.stop()
            self.state_label.setText("Sign now!")
        else:
            self._countdown_timer.stop()

    def cancel_attempt(self) -> None:
        self._countdown_timer.stop()
        self.evaluator.cancel()
        self.progress_bar.setValue(0)
        self.state_label.setStyleSheet(f"color: {TEXT_MUTED};")
        self.state_label.setText("Cancelled")
        self.cancel_btn.setEnabled(False)
        self.start_btn.setEnabled(True)

    def _on_frame_ready(self, frame_bgr) -> None:
        if self.extractor_worker is not None:
            self.extractor_worker.submit(frame_bgr)

        rendered = (
            draw_landmarks_on_frame(frame_bgr, self._latest_results)
            if self._latest_results is not None
            else frame_bgr
        )
        display_frame = cv2.flip(rendered, 1)
        frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        height, width, channels = frame_rgb.shape
        image = QImage(
            frame_rgb.data, width, height, channels * width, QImage.Format.Format_RGB888
        )
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio
        )
        self.video_label.setPixmap(pixmap)

    def _on_vector_ready(self, vector) -> None:
        if self.evaluator.state != PracticeState.CAPTURING:
            return
        # Wait until at least one hand enters view before starting the 30-frame window
        if self.evaluator.captured_frames == 0 and not self._hands_visible:
            self.state_label.setText("Raise hands to sign...")
            return
        if (
            self.evaluator.captured_frames > 0
            and not self._hands_visible
            and self._no_hands_streak >= config.NO_HANDS_RESET_FRAMES
        ):
            # User lowered hands completely mid-attempt; restart capture window cleanly
            self.evaluator.begin_capturing()
            self.progress_bar.setValue(0)
            self.state_label.setText("Raise hands and hold sign...")
            return
        if self.evaluator.captured_frames == 0 and self._hands_visible:
            self.state_label.setText("Capturing sign...")

        result = self.evaluator.push_frame_vector(vector)
        self.progress_bar.setValue(self.evaluator.captured_frames)
        if self.evaluator.state == PracticeState.ERROR:
            self.state_label.setStyleSheet(f"color: {ERROR_RED};")
            self.state_label.setText(f"⚠ {self.evaluator.error_message}")
            self.cancel_btn.setEnabled(False)
            self.start_btn.setEnabled(True)
            return

        if result is not None:
            self.cancel_btn.setEnabled(False)
            self.start_btn.setEnabled(True)
            pred_bilingual = format_bilingual(
                result.predicted_id, result.predicted_label_ms
            )
            if result.matched and result.passes_confidence:
                self.state_label.setStyleSheet(f"color: {SUCCESS_GREEN};")
                self.state_label.setText(f"Match! {pred_bilingual} ({result.confidence:.0%})")
            elif result.matched:
                self.state_label.setStyleSheet(f"color: {WARNING_AMBER};")
                self.state_label.setText(f"Close: {pred_bilingual} ({result.confidence:.0%})")
            else:
                self.state_label.setStyleSheet(f"color: {ERROR_RED};")
                self.state_label.setText(f"Detected: {pred_bilingual} ({result.confidence:.0%})")

    def _on_worker_error(self, message: str) -> None:
        self._countdown_timer.stop()
        self.evaluator.fail(message)
        self.state_label.setStyleSheet(f"color: {ERROR_RED};")
        self.state_label.setText(f"⚠ {message}")
        self.cancel_btn.setEnabled(False)
        self.start_btn.setEnabled(True)

    def _on_camera_finished(self) -> None:
        self.camera_worker = None
        self.video_label.clear()
        self.video_label.setText("Camera off")

    def stop_camera(self) -> None:
        """Stop timers, extractor worker, and camera thread cleanly."""
        self._countdown_timer.stop()
        if self.evaluator.state in (PracticeState.COUNTDOWN, PracticeState.CAPTURING):
            self.evaluator.cancel()
        if self.extractor_worker is not None:
            self.extractor_worker.stop()
            self.extractor_worker = None
        if self.camera_worker is not None:
            self.camera_worker.stop()
            self.camera_worker = None
        self._latest_results = None
        self._hands_visible = False
        self._no_hands_streak = 0
        self.cancel_btn.setEnabled(False)
        self.start_btn.setEnabled(True)

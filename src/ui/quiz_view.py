from pathlib import Path
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QPixmap, QMovie
from PyQt6.QtWidgets import (
    QApplication,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)
from src.quiz.quiz_engine import QuizEngine, QuizQuestion
from src.quiz.practice_evaluator import PracticeEvaluator, PracticeState


class QuizView(QWidget):
    def __init__(
        self,
        engine: QuizEngine | None = None,
        evaluator: PracticeEvaluator | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.engine = engine if engine is not None else QuizEngine()
        self.evaluator = evaluator
        self.current_mode = "sign_to_word"
        self.current_question: QuizQuestion | None = None
        self._active_movies: list[QMovie] = []
        self._countdown_left = 0

        self._countdown_timer = QTimer(self)
        self._countdown_timer.timeout.connect(self._on_countdown_tick)

        self._build_ui()
        self._load_next_question()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)

        nav = QHBoxLayout()
        self.btn_s2w = QPushButton("Sign-to-Word")
        self.btn_w2s = QPushButton("Word-to-Sign")
        self.btn_practice = QPushButton("Live Practice")
        self.btn_reset = QPushButton("Reset Stats")

        self.btn_s2w.clicked.connect(lambda: self._switch_mode("sign_to_word"))
        self.btn_w2s.clicked.connect(lambda: self._switch_mode("word_to_sign"))
        self.btn_practice.clicked.connect(self._open_practice)
        self.btn_reset.clicked.connect(self.reset)

        for btn in (self.btn_s2w, self.btn_w2s, self.btn_practice, self.btn_reset):
            nav.addWidget(btn)
        root.addLayout(nav)

        self.stats_label = QLabel()
        self.stats_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.stats_label)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_quiz_page())
        self.stack.addWidget(self._build_practice_page())
        root.addWidget(self.stack)

        self._refresh_stats()

    def _build_quiz_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        self.prompt_label = QLabel()
        self.prompt_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.prompt_label.setMinimumHeight(180)
        self.prompt_label.setStyleSheet("border: 1px solid #888; font-size: 20px; padding: 12px;")
        layout.addWidget(self.prompt_label)

        grid = QGridLayout()
        self.option_buttons: list[QPushButton] = []
        for idx in range(4):
            btn = QPushButton()
            btn.setMinimumHeight(90)
            btn.clicked.connect(lambda _, i=idx: self._on_option_clicked(i))
            self.option_buttons.append(btn)
            grid.addWidget(btn, idx // 2, idx % 2)
        layout.addLayout(grid)

        self.feedback_label = QLabel("")
        self.feedback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.feedback_label.setStyleSheet("font-size: 16px; font-weight: bold;")
        layout.addWidget(self.feedback_label)

        self.next_btn = QPushButton("Next Question")
        self.next_btn.clicked.connect(self._load_next_question)
        self.next_btn.setEnabled(False)
        layout.addWidget(self.next_btn)

        return page

    def _build_practice_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        self.practice_target_label = QLabel("Target Sign: -")
        self.practice_target_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.practice_target_label.setStyleSheet("font-size: 22px; font-weight: bold;")
        layout.addWidget(self.practice_target_label)

        self.practice_status_label = QLabel("State: IDLE")
        self.practice_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.practice_status_label)

        self.practice_result_label = QLabel("")
        self.practice_result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.practice_result_label.setWordWrap(True)
        layout.addWidget(self.practice_result_label)

        controls = QHBoxLayout()
        self.btn_start_practice = QPushButton("Start Attempt")
        self.btn_cancel_practice = QPushButton("Cancel")
        self.btn_start_practice.clicked.connect(self.start_practice_attempt)
        self.btn_cancel_practice.clicked.connect(self.cancel_practice)
        controls.addWidget(self.btn_start_practice)
        controls.addWidget(self.btn_cancel_practice)
        layout.addLayout(controls)

        return page

    def _clear_movies(self) -> None:
        for movie in self._active_movies:
            movie.stop()
        self._active_movies.clear()

    def _set_preview(self, label: QLabel, path_str: str) -> None:
        path = Path(path_str) if path_str else None
        if not path or not path.is_file():
            label.setPixmap(QPixmap())
            label.setText(f"[Preview unavailable]\n{path_str or 'No asset path'}")
            return

        if path.suffix.lower() == ".gif":
            movie = QMovie(str(path))
            if movie.isValid():
                label.setMovie(movie)
                movie.start()
                self._active_movies.append(movie)
                return

        pixmap = QPixmap(str(path))
        if pixmap.isNull():
            label.setText(f"[Corrupt or unsupported preview]\n{path.name}")
            return

        scaled = pixmap.scaled(240, 160, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        label.setPixmap(scaled)

    def _switch_mode(self, mode: str) -> None:
        self.stop()
        self.current_mode = mode
        self.stack.setCurrentIndex(0)
        self._load_next_question()

    def _open_practice(self) -> None:
        self.stack.setCurrentIndex(1)
        if self.evaluator is None:
            self.practice_status_label.setText("State: ERROR")
            self.practice_result_label.setText("Practice evaluator or model adapter is not connected.")

    def _load_next_question(self) -> None:
        self._clear_movies()
        self.feedback_label.setText("")
        self.next_btn.setEnabled(False)

        try:
            self.current_question = self.engine.next_question(self.current_mode)
        except ValueError as exc:
            self.prompt_label.setText(str(exc))
            for btn in self.option_buttons:
                btn.setEnabled(False)
            return

        q = self.current_question
        if q.mode == "sign_to_word":
            self._set_preview(self.prompt_label, q.prompt_preview)
            for btn, opt in zip(self.option_buttons, q.options):
                btn.setText(opt.label)
                btn.setEnabled(True)
        else:
            self.prompt_label.setPixmap(QPixmap())
            self.prompt_label.setText(f"Select the sign for:\n{q.prompt_label}")
            for btn, opt in zip(self.option_buttons, q.options):
                preview_name = Path(opt.preview_path).name if opt.preview_path else "No preview"
                btn.setText(f"[Sign Preview]\n{preview_name}")
                btn.setEnabled(True)

    def _on_option_clicked(self, index: int) -> None:
        if self.current_question is None:
            return
        selected_id = self.current_question.options[index].vocab_id
        result = self.engine.submit_answer(selected_id)

        for btn in self.option_buttons:
            btn.setEnabled(False)

        if result.is_correct:
            self.feedback_label.setText(f"Correct! ({result.correct_label})")
        else:
            self.feedback_label.setText(f"Incorrect. Correct answer: {result.correct_label}")

        self.next_btn.setEnabled(True)
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        s = self.engine.stats
        self.stats_label.setText(
            f"Score: {s.score} | Attempts: {s.attempts} | Accuracy: {s.accuracy:.1f}% | Streak: {s.streak}"
        )

    def start_practice_attempt(self) -> None:
        if self.evaluator is None:
            self.practice_status_label.setText("State: ERROR")
            self.practice_result_label.setText("Live practice is unavailable (no evaluator connected).")
            return

        q = self.engine.next_question("sign_to_word")
        self.evaluator.start_prompt(q.prompt_id, q.prompt_label)
        self.evaluator.start_countdown()
        self.practice_target_label.setText(f"Target Sign: {q.prompt_label}")
        self.practice_result_label.setText("")
        self._countdown_left = 3
        self.practice_status_label.setText(f"State: COUNTDOWN ({self._countdown_left})")
        self._countdown_timer.start(1000)

    def _on_countdown_tick(self) -> None:
        self._countdown_left -= 1
        if self._countdown_left > 0:
            self.practice_status_label.setText(f"State: COUNTDOWN ({self._countdown_left})")
            return

        self._countdown_timer.stop()
        if self.evaluator is not None:
            self.evaluator.start_capturing()
            self.practice_status_label.setText("State: CAPTURING (perform the sign now...)")

    def on_features_received(self, features) -> None:
        if self.evaluator is None or self.evaluator.state != PracticeState.CAPTURING:
            return
        result = self.evaluator.push_frame(features)
        if self.evaluator.state == PracticeState.RESULT and result is not None:
            match_text = "MATCH" if result.is_match else "TRY AGAIN"
            self.practice_status_label.setText(f"State: RESULT ({match_text})")
            self.practice_result_label.setText(
                f"Requested: {result.target_label} | Predicted: {result.predicted_label} "
                f"({result.confidence * 100:.1f}%)\n{result.feedback_note}"
            )
        elif self.evaluator.state == PracticeState.ERROR:
            self.practice_status_label.setText("State: ERROR")
            self.practice_result_label.setText(self.evaluator.error_message or "Unknown error.")

    def cancel_practice(self) -> None:
        self._countdown_timer.stop()
        if self.evaluator is not None:
            self.evaluator.cancel()
        self.practice_status_label.setText("State: IDLE")

    def start(self) -> None:
        self._refresh_stats()

    def stop(self) -> None:
        self._countdown_timer.stop()
        if self.evaluator is not None:
            self.evaluator.cancel()

    def reset(self) -> None:
        self.stop()
        self.engine.reset_stats()
        if self.evaluator is not None:
            self.evaluator.reset()
        self._refresh_stats()
        self._load_next_question()

    def shutdown(self) -> None:
        self.stop()
        self._clear_movies()


if __name__ == "__main__":
    app = QApplication([])
    view = QuizView()
    view.setWindowTitle("BIM Quiz & Live Practice (Preview)")
    view.resize(720, 520)
    view.show()
    app.exec()
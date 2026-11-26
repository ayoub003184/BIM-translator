"""Live translation screen: camera preview, subtitle, speech and model status."""
import cv2
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QImage, QPixmap
from PyQt6.QtWidgets import (QCheckBox, QLabel, QPushButton, QSizePolicy, QVBoxLayout,
                             QWidget)

from src.vision.camera_worker import CameraWorker
from src.vision.prediction_worker import PredictionWorker


class TranslationView(QWidget):
    def __init__(self, adapter, tts, model_status: str = "", parent=None):
        super().__init__(parent)
        self.adapter = adapter
        self.tts = tts
        self.worker: CameraWorker | None = None
        self.prediction_worker: PredictionWorker | None = None

        self.video_label = QLabel("Camera off")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        # Subtitle: only stable predictions are shown here.
        self.subtitle_label = QLabel("—")
        self.subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle_font = QFont()
        subtitle_font.setPointSize(28)
        subtitle_font.setBold(True)
        self.subtitle_label.setFont(subtitle_font)

        # Current top guess and confidence, so unstable output is visible too.
        self.detail_label = QLabel("")
        self.detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Which model is running (e.g. a placeholder warning). Never hidden.
        self.model_status_label = QLabel(model_status)
        self.model_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Speech is optional: the user can turn it off; disabled if no voice works.
        self.speech_checkbox = QCheckBox(f"Speak subtitles ({tts.status})")
        self.speech_checkbox.setChecked(tts.available)
        self.speech_checkbox.setEnabled(tts.available)

        # Which landmark groups the extractor finds, and how fast it runs.
        self.landmark_label = QLabel("")
        self.landmark_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.extraction_fps = 0.0

        self.status_label = QLabel("")
        self.start_button = QPushButton("Start camera")
        self.start_button.clicked.connect(self.toggle_camera)

        layout = QVBoxLayout(self)
        layout.addWidget(self.video_label, stretch=1)
        layout.addWidget(self.subtitle_label)
        layout.addWidget(self.detail_label)
        layout.addWidget(self.model_status_label)
        layout.addWidget(self.speech_checkbox, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.landmark_label)
        layout.addWidget(self.status_label)
        layout.addWidget(self.start_button)

    def toggle_camera(self) -> None:
        if self.worker is None:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self) -> None:
        self.status_label.setText("")
        self.adapter.reset()  # old predictions must not count towards stability

        self.prediction_worker = PredictionWorker(self.adapter)
        self.prediction_worker.prediction_ready.connect(self.show_prediction)
        self.prediction_worker.error.connect(self.show_error)
        self.prediction_worker.landmarks_ready.connect(self.show_landmarks)
        self.prediction_worker.extraction_fps.connect(self._on_extraction_fps)
        self.prediction_worker.start()

        self.worker = CameraWorker()
        self.worker.frame_ready.connect(self.show_frame)
        self.worker.error.connect(self.show_error)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()
        self.start_button.setText("Stop camera")

    def stop_camera(self) -> None:
        """Stops both threads and waits for them, so nothing is left running."""
        self._stop_prediction_worker()
        if self.worker is not None:
            self.worker.stop()

    def _stop_prediction_worker(self) -> None:
        if self.prediction_worker is not None:
            self.prediction_worker.stop()
            self.prediction_worker = None

    def show_frame(self, frame_bgr) -> None:
        """Runs in the GUI thread: hands the original frame to prediction, shows a mirrored copy."""
        if self.prediction_worker is not None:
            self.prediction_worker.submit(frame_bgr)

        display_frame = cv2.flip(frame_bgr, 1)  # mirror for display only; prediction gets the original
        frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        height, width, channels = frame_rgb.shape
        image = QImage(frame_rgb.data, width, height, channels * width,
                       QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio)
        self.video_label.setPixmap(pixmap)

    def show_prediction(self, prediction) -> None:
        self.detail_label.setText(
            f"Top guess: {prediction.label_ms} ({prediction.confidence:.0%})")
        # Speak only when a new stable phrase appears, not on every prediction.
        if prediction.is_stable and prediction.label_ms != self.subtitle_label.text():
            self.subtitle_label.setText(prediction.label_ms)
            if self.speech_checkbox.isChecked():
                self.tts.speak(prediction.label_ms)

    def show_landmarks(self, groups: dict) -> None:
        names = (("pose", "Pose"), ("face", "Face"),
                 ("left_hand", "Left hand"), ("right_hand", "Right hand"))
        parts = [f"{label} {'✓' if groups.get(key) else '✗'}" for key, label in names]
        parts.append(f"Extractor {self.extraction_fps:.0f} fps")
        self.landmark_label.setText(" | ".join(parts))

    def _on_extraction_fps(self, fps: float) -> None:
        self.extraction_fps = fps

    def show_error(self, message: str) -> None:
        self.status_label.setText(f"⚠ {message}")

    def _on_worker_finished(self) -> None:
        """Called when the camera thread ends, whether stopped or after an error."""
        self._stop_prediction_worker()
        self.worker = None
        self.video_label.clear()
        self.video_label.setText("Camera off")
        self.subtitle_label.setText("—")
        self.detail_label.setText("")
        self.landmark_label.setText("")
        self.start_button.setText("Start camera")

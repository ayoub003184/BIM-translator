"""Live translation screen. For now: camera preview only."""
import cv2
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from src.vision.camera_worker import CameraWorker


class TranslationView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker: CameraWorker | None = None

        self.video_label = QLabel("Camera off")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        self.status_label = QLabel("")
        self.start_button = QPushButton("Start camera")
        self.start_button.clicked.connect(self.toggle_camera)

        layout = QVBoxLayout(self)
        layout.addWidget(self.video_label, stretch=1)
        layout.addWidget(self.status_label)
        layout.addWidget(self.start_button)

    def toggle_camera(self) -> None:
        if self.worker is None:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self) -> None:
        self.status_label.setText("")
        self.worker = CameraWorker()
        self.worker.frame_ready.connect(self.show_frame)
        self.worker.error.connect(self.show_error)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.start()
        self.start_button.setText("Stop camera")

    def stop_camera(self) -> None:
        if self.worker is not None:
            self.worker.stop()

    def show_frame(self, frame_bgr) -> None:
        """Runs in the GUI thread: converts the frame and displays it."""
        display_frame = cv2.flip(frame_bgr, 1)  # mirror for display only; the extractor gets the original
        frame_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        height, width, channels = frame_rgb.shape
        image = QImage(frame_rgb.data, width, height, channels * width,
                       QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(image).scaled(
            self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio)
        self.video_label.setPixmap(pixmap)

    def show_error(self, message: str) -> None:
        self.status_label.setText(f"⚠ {message}")

    def _on_worker_finished(self) -> None:
        """Called when the thread ends, whether stopped or after an error."""
        self.worker = None
        self.video_label.clear()
        self.video_label.setText("Camera off")
        self.start_button.setText("Start camera")

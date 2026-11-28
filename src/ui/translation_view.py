"""Live translation screen: camera preview, big bilingual subtitles, English speech."""
import cv2
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont, QImage, QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.ui.theme import BLUE_PRIMARY, ERROR_RED, FONT_FAMILY, TEXT_MUTED, TEXT_PRIMARY
from src.utils.translations import format_bilingual, get_english_speech
from src.vision.camera_worker import CameraWorker
from src.vision.mediapipe_extractor import draw_landmarks_on_frame
from src.vision.prediction_worker import PredictionWorker


class TranslationView(QWidget):
    def __init__(self, adapter, tts, model_status: str = "", parent=None):
        super().__init__(parent)
        self.adapter = adapter
        self.tts = tts
        self.worker: CameraWorker | None = None
        self.prediction_worker: PredictionWorker | None = None
        self.hands_present = False
        self._latest_results = None

        # --- Page Header (clean KlinikAku style) ---
        header_box = QVBoxLayout()
        header_box.setSpacing(2)
        title_label = QLabel("Individual signs")
        title_label.setObjectName("PageTitle")
        self.model_status_label = QLabel(model_status)
        self.model_status_label.setObjectName("AccentStatus")
        if "unavailable" in model_status.lower():
            self.model_status_label.setStyleSheet(f"color: {ERROR_RED}; font-weight: 600;")
        header_box.addWidget(title_label)
        header_box.addWidget(self.model_status_label)

        # --- Card 1: Camera & Big Subtitles ---
        camera_card = QFrame()
        camera_card.setObjectName("SectionCard")
        camera_card_layout = QVBoxLayout(camera_card)
        camera_card_layout.setContentsMargins(18, 14, 18, 14)
        camera_card_layout.setSpacing(10)

        cam_head = QHBoxLayout()
        cam_title = QLabel("Live Camera")
        cam_title.setObjectName("CardTitle")

        self.speech_checkbox = QCheckBox(f"Voice ({tts.status})")
        self.speech_checkbox.setChecked(tts.available)
        self.speech_checkbox.setEnabled(tts.available)

        self.start_button = QPushButton("Start camera")
        self.start_button.setObjectName("PrimaryButton")
        self.start_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.start_button.clicked.connect(self.toggle_camera)
        self.start_button.setEnabled(getattr(adapter, "model_version", "") != "Unavailable")

        cam_head.addWidget(cam_title)
        cam_head.addStretch(1)
        cam_head.addWidget(self.speech_checkbox)
        cam_head.addWidget(self.start_button)
        camera_card_layout.addLayout(cam_head)

        self.video_label = QLabel("Camera off")
        self.video_label.setObjectName("CameraStage")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 330)
        self.video_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored
        )
        camera_card_layout.addWidget(self.video_label, stretch=1)

        # Prominent big bilingual subtitle card
        subtitle_card = QFrame()
        subtitle_card.setObjectName("InnerWhiteCard")
        subtitle_card_layout = QVBoxLayout(subtitle_card)
        subtitle_card_layout.setContentsMargins(18, 14, 18, 14)
        subtitle_card_layout.setSpacing(4)

        self.subtitle_label = QLabel("—")
        self.subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subtitle_label.setWordWrap(True)
        subtitle_font = QFont(FONT_FAMILY, 36)
        subtitle_font.setBold(True)
        self.subtitle_label.setFont(subtitle_font)
        self.subtitle_label.setStyleSheet(f"color: {TEXT_PRIMARY};")

        self.detail_label = QLabel("")
        self.detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_label.setStyleSheet(
            f"color: {BLUE_PRIMARY}; font-size: 13px; font-weight: 500;"
        )

        subtitle_card_layout.addWidget(self.subtitle_label)
        subtitle_card_layout.addWidget(self.detail_label)
        camera_card_layout.addWidget(subtitle_card)

        meta_row = QHBoxLayout()
        self.landmark_label = QLabel("")
        self.landmark_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
        self.status_label = QLabel("")
        self.status_label.setStyleSheet(
            f"color: {ERROR_RED}; font-size: 12px; font-weight: 500;"
        )
        meta_row.addWidget(self.landmark_label)
        meta_row.addStretch(1)
        meta_row.addWidget(self.status_label)
        camera_card_layout.addLayout(meta_row)

        self.extraction_fps = 0.0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        layout.addLayout(header_box)
        layout.addWidget(camera_card, stretch=1)

    def toggle_camera(self) -> None:
        if self.worker is None:
            self.start_camera()
        else:
            self.stop_camera()

    def start_camera(self) -> None:
        self.status_label.setText("")
        self.adapter.reset()
        self.hands_present = False
        self._latest_results = None
        self.subtitle_label.setText("—")
        self.detail_label.setText("Perform one sign, then lower both hands out of view.")

        self.prediction_worker = PredictionWorker(self.adapter)
        self.prediction_worker.prediction_ready.connect(self.show_prediction)
        self.prediction_worker.error.connect(self.show_error)
        self.prediction_worker.capture_status.connect(self.detail_label.setText)
        self.prediction_worker.landmarks_ready.connect(self.show_landmarks)
        self.prediction_worker.overlay_ready.connect(self._on_overlay_ready)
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
        self._latest_results = None

    def _on_overlay_ready(self, results) -> None:
        self._latest_results = results

    def show_frame(self, frame_bgr) -> None:
        """Runs in the GUI thread: hands the original frame to prediction, shows a mirrored copy."""
        if self.prediction_worker is not None:
            self.prediction_worker.submit(frame_bgr)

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

    def show_prediction(self, prediction) -> None:
        bilingual = format_bilingual(prediction.class_id, prediction.label_ms)
        self.detail_label.setText(f"{bilingual} · {prediction.confidence:.0%}")
        if prediction.is_stable:
            self.subtitle_label.setText(bilingual)
            if self.speech_checkbox.isChecked():
                self.tts.speak(get_english_speech(prediction.class_id, prediction.label_ms))
        else:
            self.subtitle_label.setText("Please try again")
            self.detail_label.setText(f"Uncertain result ({prediction.confidence:.0%}). Repeat the complete sign.")

    def show_landmarks(self, groups: dict) -> None:
        names = (
            ("pose", "Pose"),
            ("face", "Face"),
            ("left_hand", "L"),
            ("right_hand", "R"),
        )
        parts = [f"{label} {'✓' if groups.get(key) else '✗'}" for key, label in names]
        parts.append(f"{self.extraction_fps:.0f} fps")
        self.landmark_label.setText(" · ".join(parts))
        active = groups.get("hands_active")
        if active is None:
            active = bool(groups.get("left_hand") or groups.get("right_hand"))
        self.hands_present = bool(active)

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
        self.hands_present = False
        self.detail_label.setText("")
        self.landmark_label.setText("")
        self.start_button.setText("Start camera")

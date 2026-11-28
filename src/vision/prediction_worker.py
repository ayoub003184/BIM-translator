"""Runs feature extraction and prediction on its own thread, so the GUI never freezes.

The GUI hands over the newest camera frame with submit(). If the worker is still
busy, older frames are dropped: we always process the most recent frame.
"""
import queue
import time
import threading

from PyQt6.QtCore import QThread, pyqtSignal

from src.utils import config
from src.vision.sign_capture import SignCapture, has_active_signing_hand, resample_complete_sign


def default_extractor_factory():
    # Imported here so MediaPipe loads inside the worker thread that uses it.
    # model_complexity=1 gives crisp 3D shoulder, 468-face, and 21-hand landmarks
    # at ~18-22 FPS on CPU; lower tracking threshold (0.35) keeps both hands
    # locked during overlapping 2-handed signs like 'apa' (index on open palm).
    from src.vision.mediapipe_extractor import LandmarkExtractor
    return LandmarkExtractor(
        model_complexity=1,
        min_detection_confidence=0.45,
        min_tracking_confidence=0.35,
    )


def detected_groups(results) -> dict[str, bool]:
    """Which landmark groups MediaPipe found in this frame."""
    return {
        "pose": getattr(results, "pose_landmarks", None) is not None,
        "face": getattr(results, "face_landmarks", None) is not None,
        "left_hand": getattr(results, "left_hand_landmarks", None) is not None,
        "right_hand": getattr(results, "right_hand_landmarks", None) is not None,
    }


class PredictionWorker(QThread):
    prediction_ready = pyqtSignal(object)  # a Prediction record
    landmarks_ready = pyqtSignal(dict)     # detected groups for the latest frame
    overlay_ready = pyqtSignal(object)     # latest MediaPipe results (or None) for skeleton drawing
    extraction_fps = pyqtSignal(float)     # frames extracted per second
    error = pyqtSignal(str)
    capture_status = pyqtSignal(str)

    def __init__(
        self,
        adapter,
        min_sign_frames: int = config.MIN_SIGN_FRAMES,
        no_hands_reset_frames: int = config.NO_HANDS_RESET_FRAMES,
        extractor_factory=default_extractor_factory,
        parent=None,
    ):
        super().__init__(parent)
        self.adapter = adapter
        self.min_sign_frames = max(1, min(config.SEQUENCE_LENGTH, int(min_sign_frames)))
        self.no_hands_reset_frames = max(1, int(no_hands_reset_frames))
        self.extractor_factory = extractor_factory
        self._frames = queue.Queue(maxsize=1)
        self._stop_event = threading.Event()

    def submit(self, frame_bgr) -> None:
        """Called from the GUI thread with each new camera frame."""
        try:
            self._frames.put_nowait(frame_bgr)
        except queue.Full:
            try:
                self._frames.get_nowait()      # drop the older frame
            except queue.Empty:
                pass
            self._frames.put_nowait(frame_bgr)

    def run(self) -> None:
        extractor = None
        capture = SignCapture(min_frames=self.min_sign_frames, gap_frames=self.no_hands_reset_frames)
        last_status = None
        try:
            extractor = self.extractor_factory()
        except Exception as exc:
            self.error.emit(f"Landmark extractor unavailable: {exc}")
            return

        extracted, started = 0, time.monotonic()
        try:
            while not self._stop_event.is_set():
                try:
                    frame_bgr = self._frames.get(timeout=0.1)
                except queue.Empty:
                    continue

                if extractor is not None:
                    try:
                        vector, results = extractor.extract(frame_bgr)
                    except Exception as exc:
                        self.error.emit(f"Extraction failed: {exc}")
                        continue

                    extracted += 1
                    elapsed = time.monotonic() - started
                    if elapsed >= 1.0:
                        self.extraction_fps.emit(extracted / elapsed)
                        extracted, started = 0, time.monotonic()

                    groups = detected_groups(results)
                    # Always emit overlay_ready so face tracking is visible even before hands rise
                    self.overlay_ready.emit(results)

                    raw_hand = groups["left_hand"] or groups["right_hand"]
                    has_hand = has_active_signing_hand(vector, raw_hand)
                    groups["hands_active"] = has_hand
                    self.landmarks_ready.emit(groups)
                    complete = capture.push(vector, has_hand, time.monotonic())
                    if capture.status != last_status:
                        self.capture_status.emit(capture.status)
                        last_status = capture.status
                    if complete is None:
                        continue
                    try:
                        self.adapter.reset()
                        prediction = self.adapter.predict_completed(resample_complete_sign(complete))
                    except Exception as exc:
                        self.error.emit(f"Prediction failed: {exc}")
                        continue
                    self.prediction_ready.emit(prediction)

        finally:
            if extractor is not None:
                extractor.close()  # created in this thread, closed in this thread

    def stop(self) -> None:
        self._stop_event.set()
        self.wait()

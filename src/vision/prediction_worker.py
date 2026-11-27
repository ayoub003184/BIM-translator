"""Runs feature extraction and prediction on its own thread, so the GUI never freezes.

The GUI hands over the newest camera frame with submit(). If the worker is still
busy, older frames are dropped: we always process the most recent frame.
"""
import queue
import time

from PyQt6.QtCore import QThread, pyqtSignal

from src.utils import config
from src.vision.sequence_slicer import SequenceBuffer


def default_extractor_factory():
    # Imported here so MediaPipe loads inside the worker thread that uses it.
    # model_complexity=0 doubles CPU pose speed while keeping identical 21-point
    # hand models and 468-point face landmarks.
    from src.vision.mediapipe_extractor import LandmarkExtractor
    return LandmarkExtractor(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.45,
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

    def __init__(
        self,
        adapter,
        predict_every: int = config.PREDICT_EVERY_N_FRAMES,
        no_hands_reset_frames: int = config.NO_HANDS_RESET_FRAMES,
        extractor_factory=default_extractor_factory,
        parent=None,
    ):
        super().__init__(parent)
        self.adapter = adapter
        self.predict_every = max(1, int(predict_every))
        self.no_hands_reset_frames = max(1, int(no_hands_reset_frames))
        self.extractor_factory = extractor_factory
        self._frames = queue.Queue(maxsize=1)
        self._running = False
        self._frame_count = 0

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
        self._running = True
        extractor = None
        buffer = SequenceBuffer()
        no_hands_streak = 0
        try:
            extractor = self.extractor_factory()
        except Exception as exc:  # e.g. MediaPipe missing: keep running without it
            self.error.emit(f"Landmark extractor unavailable: {exc}")

        extracted, started = 0, time.monotonic()
        try:
            while self._running:
                try:
                    frame_bgr = self._frames.get(timeout=0.1)
                except queue.Empty:
                    continue
                self._frame_count += 1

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
                    has_hand = groups["left_hand"] or groups["right_hand"]
                    if has_hand:
                        no_hands_streak = 0
                        groups["hands_active"] = True
                        self.overlay_ready.emit(results)
                        self.landmarks_ready.emit(groups)
                        buffer.push(vector)
                    else:
                        no_hands_streak += 1
                        if len(buffer) > 0 and no_hands_streak < self.no_hands_reset_frames:
                            # Brief motion-blur dropout mid-sign: push zero-filled
                            # hand slice (matching offline training) without wiping
                            # the 30-frame window or marking a false sentence gap.
                            groups["hands_active"] = True
                            self.overlay_ready.emit(results)
                            self.landmarks_ready.emit(groups)
                            buffer.push(vector)
                        else:
                            # Sustained no-hands gap separates isolated signs.
                            groups["hands_active"] = False
                            self.overlay_ready.emit(None)
                            self.landmarks_ready.emit(groups)
                            if len(buffer) > 0:
                                buffer.clear()
                                self.adapter.reset()
                            continue

                    if not buffer.is_full():
                        continue
                else:
                    continue

                if self._frame_count % self.predict_every:
                    continue
                sequence = buffer.get()

                try:
                    prediction = self.adapter.predict(sequence)
                except Exception as exc:  # show the problem instead of crashing the thread
                    self.error.emit(f"Prediction failed: {exc}")
                    continue
                self.prediction_ready.emit(prediction)
        finally:
            if extractor is not None:
                extractor.close()  # created in this thread, closed in this thread

    def stop(self) -> None:
        self._running = False
        self.wait()

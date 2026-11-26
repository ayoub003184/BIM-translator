"""Runs feature extraction and prediction on its own thread, so the GUI never freezes.

The GUI hands over the newest camera frame with submit(). If the worker is still
busy, older frames are dropped: we always process the most recent frame.
"""
import queue
import time

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from src.utils import config


def placeholder_sequence() -> np.ndarray:
    """Stand-in model input until Team 1's SequenceBuffer is ready."""
    return np.zeros((config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float32)


def default_extractor_factory():
    # Imported here so MediaPipe loads inside the worker thread that uses it.
    from src.vision.mediapipe_extractor import LandmarkExtractor
    return LandmarkExtractor()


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
    extraction_fps = pyqtSignal(float)     # frames extracted per second
    error = pyqtSignal(str)

    def __init__(self, adapter, predict_every: int = config.PREDICT_EVERY_N_FRAMES,
                 extractor_factory=default_extractor_factory, parent=None):
        super().__init__(parent)
        self.adapter = adapter
        self.predict_every = predict_every   # predict on every Nth processed frame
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
                    self.landmarks_ready.emit(detected_groups(results))
                    extracted += 1
                    elapsed = time.monotonic() - started
                    if elapsed >= 1.0:
                        self.extraction_fps.emit(extracted / elapsed)
                        extracted, started = 0, time.monotonic()
                    # TODO (integration): Team 1's SequenceBuffer:
                    #   buffer.push(vector)
                    #   if not buffer.is_full(): continue
                    #   sequence = buffer.get()

                if self._frame_count % self.predict_every:
                    continue
                sequence = placeholder_sequence()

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

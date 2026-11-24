"""Runs feature extraction and prediction on its own thread, so the GUI never freezes.

The GUI hands over the newest camera frame with submit(). If the worker is still
busy, older frames are dropped: we always predict on the most recent frame.
"""
import queue

import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from src.utils import config


def placeholder_sequence() -> np.ndarray:
    """Stand-in input until A's extractor and Team 1's SequenceBuffer are ready."""
    return np.zeros((config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float32)


class PredictionWorker(QThread):
    prediction_ready = pyqtSignal(object)  # a Prediction record
    error = pyqtSignal(str)

    def __init__(self, adapter, predict_every: int = 5, parent=None):
        super().__init__(parent)
        self.adapter = adapter
        self.predict_every = predict_every   # predict on every Nth frame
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
        while self._running:
            try:
                frame_bgr = self._frames.get(timeout=0.1)
            except queue.Empty:
                continue
            self._frame_count += 1

            # TODO (integration): replace with A's extractor + Team 1's SequenceBuffer:
            #   vector, _ = extractor.extract(frame_bgr)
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

    def stop(self) -> None:
        self._running = False
        self.wait()

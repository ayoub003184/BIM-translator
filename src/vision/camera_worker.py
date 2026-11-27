"""Camera capture on its own thread, so the GUI never freezes.

The worker only reads frames and sends them out with a Qt signal.
It never touches any widget: only the GUI thread may do that.
"""
import platform

import cv2
from PyQt6.QtCore import QThread, pyqtSignal

from src.utils import config


def _open_capture(camera_index: int) -> cv2.VideoCapture:
    """Open webcam cleanly; prefer DirectShow on Windows to avoid MSMF COM stalls."""
    if platform.system() == "Windows" and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(camera_index)


class CameraWorker(QThread):
    """Reads frames from the webcam in a background thread."""

    frame_ready = pyqtSignal(object)  # one BGR frame (numpy array)
    error = pyqtSignal(str)           # a user-facing error message

    def __init__(self, camera_index: int = config.CAMERA_INDEX, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self._running = False

    def run(self) -> None:
        """Runs in the background thread after start() is called."""
        capture = _open_capture(self.camera_index)
        if not capture.isOpened():
            self.error.emit(f"Camera {self.camera_index} not found or already in use.")
            return

        self._running = True
        try:
            while self._running:
                ok, frame = capture.read()
                if not ok:
                    self.error.emit("Lost connection to the camera.")
                    break
                self.frame_ready.emit(frame)
                self.msleep(15)
        finally:
            capture.release()  # always release, even after an error

    def stop(self) -> None:
        """Asks the loop to end and waits until the camera is released."""
        self._running = False
        if not self.wait(3000):
            self.terminate()
            self.wait(1000)

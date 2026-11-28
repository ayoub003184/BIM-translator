"""Bounded capture of one whole isolated sign, ending on a sustained hand gap."""
import numpy as np

from src.utils import config
from src.vision.sequence_slicer import validate_frame_vector


class SignCapture:
    def __init__(self, min_frames=config.MIN_SIGN_FRAMES, gap_frames=config.NO_HANDS_RESET_FRAMES,
                 max_frames=config.MAX_SIGN_FRAMES, max_seconds=config.MAX_SIGN_SECONDS):
        self.min_frames = min_frames
        self.gap_frames = gap_frames
        self.max_frames = max_frames
        self.max_seconds = max_seconds
        self.reset()

    def reset(self):
        self.frames = []
        self.pending_gap = []
        self.started = None
        self.blocked = False
        self.status = "Perform one sign, then lower both hands out of view."

    def push(self, vector, has_hand, timestamp):
        """Return a complete raw episode once; tolerate short tracking dropouts."""
        vector = validate_frame_vector(vector)
        if not has_hand:
            self.pending_gap.append(vector)
            if len(self.pending_gap) < self.gap_frames:
                return None
            complete = np.asarray(self.frames, dtype=np.float32) if len(self.frames) >= self.min_frames and not self.blocked else None
            too_short = bool(self.frames) and complete is None and not self.blocked
            self.reset()
            if too_short:
                self.status = "Sign was too short. Repeat the whole movement more slowly."
            return complete
        if self.blocked:
            self.pending_gap.clear()
            return None
        if self.started is None:
            self.started = timestamp
        self.frames.extend(self.pending_gap if self.frames else [])
        self.pending_gap.clear()
        self.frames.append(vector)
        self.status = "Capturing sign — lower both hands out of view when finished."
        if len(self.frames) > self.max_frames or timestamp - self.started > self.max_seconds:
            self.frames.clear()
            self.blocked = True
            self.status = "Capture too long. Lower both hands, then repeat one sign."
        return None


def resample_complete_sign(frames, target_length=config.SEQUENCE_LENGTH):
    """Sample the whole trajectory uniformly, including both endpoints.

    Short live captures repeat frames throughout the trajectory rather than
    fabricating a long end hold. Public training clips are already sampled to 30.
    """
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or len(arr) < 2 or arr.shape[1] != config.FEATURE_DIM or not np.isfinite(arr).all():
        raise ValueError("Expected a finite complete sign with at least two landmark frames.")
    indices = np.rint(np.linspace(0, len(arr) - 1, target_length)).astype(int)
    return arr[indices]

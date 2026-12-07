"""Bounded capture of one whole isolated sign, ending on a sustained hand gap."""
import numpy as np

from src.utils import config
from src.vision.sequence_slicer import validate_frame_vector


class SignCapture:
    def __init__(self, min_frames=config.MIN_SIGN_FRAMES, gap_frames=config.NO_HANDS_RESET_FRAMES,
                 max_frames=config.MAX_SIGN_FRAMES, max_seconds=config.MAX_SIGN_SECONDS):
        self.min_frames = min_frames
        self.gap_frames = max(1, int(gap_frames))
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
        # Do not append zero-filled tracking failures to the gesture. They are
        # tolerated as a gap and the next valid frame continues the same sign.
        self.pending_gap.clear()
        self.frames.append(vector)
        self.status = "Capturing sign — lower both hands out of view when finished."
        if len(self.frames) > self.max_frames or timestamp - self.started > self.max_seconds:
            self.frames.clear()
            self.blocked = True
            self.status = "Capture too long. Lower both hands, then repeat one sign."
        return None


def has_active_signing_hand(vector: np.ndarray, has_raw_hand: bool) -> bool:
    """Return True when at least one detected hand is above the lap/desk resting zone.

    On laptop webcams and portrait videos, lowered hands resting on the user's
    lap or desk often remain visible near the bottom edge of the frame. Treating
    hands below ``shoulder_mid_y + 1.50 * shoulder_width_x`` (in 16:9-normalized
    coordinates) as lowered lets ``SignCapture`` finish cleanly as soon as the
    signer lowers their hands after a gesture.
    """
    if not has_raw_hand:
        return False
    arr = np.asarray(vector, dtype=np.float32)
    if arr.shape != (config.FEATURE_DIM,):
        return has_raw_hand
    pose = arr[:132].reshape(33, 4)
    if pose[11, 3] <= 0.2 or pose[12, 3] <= 0.2:
        return has_raw_hand
    sw_x = abs(float(pose[11, 0] - pose[12, 0]))
    if sw_x < 0.05:
        return has_raw_hand
    sh_y = 0.5 * float(pose[11, 1] + pose[12, 1])
    waist_y = sh_y + 1.50 * sw_x

    lh = arr[1536:1599].reshape(21, 3)
    rh = arr[1599:1662].reshape(21, 3)
    for hand in (lh, rh):
        if np.any(hand != 0.0):
            hy = 0.5 * float(hand[0, 1] + hand[9, 1])
            if hy <= waist_y:
                return True
    return False


def _clean_gesture_episode(arr: np.ndarray) -> np.ndarray:
    """Strip passive lap-resting hands and isolate the primary active signing bout."""
    seq = np.array(arr, dtype=np.float32, copy=True)
    num_frames = len(seq)
    if num_frames < 4:
        return seq

    pose = seq[:, :132].reshape(num_frames, 33, 4)
    lh = seq[:, 1536:1599].reshape(num_frames, 21, 3)
    rh = seq[:, 1599:1662].reshape(num_frames, 21, 3)

    sh_ok = (
        (pose[:, 11, 3] > 0.2)
        & (pose[:, 12, 3] > 0.2)
        & (np.abs(pose[:, 11, 0] - pose[:, 12, 0]) > 0.05)
    )
    if not np.any(sh_ok):
        return seq

    ls = pose[sh_ok, 11, :2]
    rs = pose[sh_ok, 12, :2]
    sw = max(float(np.median(np.abs(ls[:, 0] - rs[:, 0]))), 0.10)
    sh_y = float(np.median(0.5 * (ls[:, 1] + rs[:, 1])))

    # 1. Zero frames where a hand sits in the lap/stomach resting zone
    waist_y = sh_y + 1.50 * sw
    for hand_arr in (lh, rh):
        h_on = np.any(hand_arr != 0.0, axis=(-1, -2))
        if np.any(h_on):
            hy = 0.5 * (hand_arr[:, 0, 1] + hand_arr[:, 9, 1])
            resting = h_on & (hy > waist_y)
            rh_active = np.any(rh != 0.0, axis=(-1, -2)) & (
                0.5 * (rh[:, 0, 1] + rh[:, 9, 1]) <= waist_y
            )
            if np.any(h_on & ~resting) or (hand_arr is lh and np.any(rh_active)):
                hand_arr[resting] = 0.0

    # 2. Zero passive desk/waist-resting hand during 1-handed signs (left or right)
    lh_on = np.any(lh != 0.0, axis=(-1, -2))
    rh_on = np.any(rh != 0.0, axis=(-1, -2))
    if np.any(lh_on) and np.any(rh_on):
        lh_hy = 0.5 * (lh[lh_on, 0, 1] + lh[lh_on, 9, 1])
        rh_hy = 0.5 * (rh[rh_on, 0, 1] + rh[rh_on, 9, 1])
        lh_span = (
            float(np.ptp(lh[lh_on, 8, :2], axis=0).sum()) if len(lh_hy) > 1 else 0.0
        )
        rh_span = (
            float(np.ptp(rh[rh_on, 8, :2], axis=0).sum()) if len(rh_hy) > 1 else 0.0
        )
        if (
            float(np.min(lh_hy)) > sh_y + 1.10 * sw
            and float(np.min(rh_hy)) < sh_y + 0.15 * sw
            and float(np.median(lh_hy) - np.median(rh_hy)) > 0.75 * sw
            and lh_span < 0.40 * max(rh_span, 0.05)
        ):
            lh[:] = 0.0
            lh_on[:] = False
        elif (
            float(np.min(rh_hy)) > sh_y + 1.10 * sw
            and float(np.min(lh_hy)) < sh_y + 0.15 * sw
            and float(np.median(rh_hy) - np.median(lh_hy)) > 0.75 * sw
            and rh_span < 0.40 * max(lh_span, 0.05)
        ):
            rh[:] = 0.0
            rh_on[:] = False

    # 3. Isolate primary contiguous active bout when separated by >=6 empty frames
    any_h = lh_on | rh_on
    idx = np.flatnonzero(any_h)
    if len(idx) >= 2:
        gaps = np.where(np.diff(idx) >= 6)[0]
        bouts: list[tuple[int, int]] = []
        start_i = 0
        for g in gaps:
            bouts.append((int(idx[start_i]), int(idx[g]) + 1))
            start_i = int(g) + 1
        bouts.append((int(idx[start_i]), int(idx[-1]) + 1))
        best_s0, best_s1 = max(bouts, key=lambda b: int(any_h[b[0] : b[1]].sum()))
        if best_s1 - best_s0 >= 2 and int(any_h[best_s0:best_s1].sum()) >= 2:
            seq = seq[best_s0:best_s1]

    return seq


def resample_complete_sign(frames, target_length=config.SEQUENCE_LENGTH):
    """Sample the whole trajectory uniformly, including both endpoints.

    Short live captures repeat frames throughout the trajectory rather than
    fabricating a long end hold. Public training clips are already sampled to 30.
    """
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2 or len(arr) < 2 or arr.shape[1] != config.FEATURE_DIM or not np.isfinite(arr).all():
        raise ValueError("Expected a finite complete sign with at least two landmark frames.")
    cleaned = _clean_gesture_episode(arr)
    indices = np.rint(np.linspace(0, len(cleaned) - 1, target_length)).astype(int)
    return cleaned[indices]

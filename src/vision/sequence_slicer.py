"""Canonical 30-frame sequence slicing and live rolling-window buffer.

Shared across offline BIM-SIGN Pose clip conversion (Team 2 export + Team 1
training loader) and live webcam inference (Team 2 ``PredictionWorker``) so
training and inference follow identical tensor shape, dtype, and framing rules.

Contracts (from ``src/utils/config.py`` and ``docs/ALIGNMENT.md`` #9-#10):
    - Frame vector:  1D ``float32`` of shape ``(FEATURE_DIM,)`` (default 1662).
    - Output window: 2D ``float32`` of shape ``(SEQUENCE_LENGTH, FEATURE_DIM)``
                     (default ``(30, 1662)``).
    - Live buffer API: ``SequenceBuffer`` with ``push(vector)``, ``is_full()``,
      ``get()``, and ``clear()``.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils import config

SUPPORTED_PAD_MODES: tuple[str, ...] = ("zero", "edge")
SUPPORTED_TRIM_MODES: tuple[str, ...] = ("uniform", "center", "tail")


def validate_frame_vector(
    vector: Any,
    feature_dim: int = config.FEATURE_DIM,
) -> np.ndarray:
    """Validate one extracted landmark frame vector as 1D ``float32``."""
    if not isinstance(feature_dim, int) or feature_dim <= 0:
        raise ValueError(f"feature_dim must be a positive integer, got {feature_dim!r}.")

    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != feature_dim:
        raise ValueError(
            f"Expected 1D frame vector with shape ({feature_dim},), got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Frame vector contains NaN or infinite values.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def validate_raw_sequence(
    frames: Any,
    feature_dim: int = config.FEATURE_DIM,
) -> np.ndarray:
    """Validate a variable-length clip shaped ``(num_frames, feature_dim)``."""
    if not isinstance(feature_dim, int) or feature_dim <= 0:
        raise ValueError(f"feature_dim must be a positive integer, got {feature_dim!r}.")

    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D sequence array (num_frames, {feature_dim}), "
            f"got ndim={arr.ndim} with shape {arr.shape}."
        )
    if arr.shape[0] < 1:
        raise ValueError("Sequence cannot be empty (0 frames).")
    if arr.shape[1] != feature_dim:
        raise ValueError(
            f"Feature dimension mismatch: expected {feature_dim}, got {arr.shape[1]}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Sequence contains NaN or infinite values.")
    return np.ascontiguousarray(arr, dtype=np.float32)


def _pad_short_sequence(
    sequence: np.ndarray,
    target_length: int,
    pad_mode: str,
) -> np.ndarray:
    """Pad a sequence with fewer than ``target_length`` frames up to ``target_length``."""
    num_frames, feature_dim = sequence.shape
    pad_count = target_length - num_frames
    if pad_count <= 0:
        return sequence

    if pad_mode == "zero":
        padding = np.zeros((pad_count, feature_dim), dtype=np.float32)
    elif pad_mode == "edge":
        padding = np.repeat(sequence[-1:, :], repeats=pad_count, axis=0)
    else:
        raise ValueError(
            f"Unsupported pad_mode {pad_mode!r}. Expected one of {SUPPORTED_PAD_MODES}."
        )

    return np.ascontiguousarray(
        np.concatenate([sequence, padding], axis=0),
        dtype=np.float32,
    )


def _trim_long_sequence(
    sequence: np.ndarray,
    target_length: int,
    trim_mode: str,
) -> np.ndarray:
    """Reduce a sequence longer than ``target_length`` frames down to ``target_length``."""
    num_frames = sequence.shape[0]
    if num_frames <= target_length:
        return sequence

    if trim_mode == "uniform":
        # Evenly sample across the full gesture timeline (start -> apex -> end)
        indices = np.rint(
            np.linspace(0, num_frames - 1, num=target_length)
        ).astype(np.int64)
        return np.ascontiguousarray(sequence[indices], dtype=np.float32)

    if trim_mode == "center":
        start = (num_frames - target_length) // 2
        return np.ascontiguousarray(
            sequence[start : start + target_length],
            dtype=np.float32,
        )

    if trim_mode == "tail":
        # Matches a live rolling window containing the latest target_length frames
        return np.ascontiguousarray(sequence[-target_length:], dtype=np.float32)

    raise ValueError(
        f"Unsupported trim_mode {trim_mode!r}. Expected one of {SUPPORTED_TRIM_MODES}."
    )


def slice_sequence(
    frames: Any,
    target_length: int = config.SEQUENCE_LENGTH,
    *,
    feature_dim: int = config.FEATURE_DIM,
    pad_mode: str = "zero",
    trim_mode: str = "uniform",
) -> np.ndarray:
    """Standardize a variable-length landmark clip into ``(target_length, feature_dim)``.

    Handles all clip lengths found in BIM-SIGN Pose (5-712 frames):
        - ``num_frames < target_length``: padded using ``pad_mode`` (``"zero"``
          appends zero-filled frames; ``"edge"`` repeats the final frame).
        - ``num_frames == target_length``: returned as contiguous ``float32``.
        - ``num_frames > target_length``: reduced using ``trim_mode``
          (``"uniform"`` samples evenly across the clip; ``"center"`` takes the
          middle window; ``"tail"`` takes the last ``target_length`` frames).
    """
    if not isinstance(target_length, int) or target_length <= 0:
        raise ValueError(
            f"target_length must be a positive integer, got {target_length!r}."
        )
    normalized_pad = pad_mode.strip().lower()
    if normalized_pad not in SUPPORTED_PAD_MODES:
        raise ValueError(
            f"Unsupported pad_mode {pad_mode!r}. Expected one of {SUPPORTED_PAD_MODES}."
        )
    normalized_trim = trim_mode.strip().lower()
    if normalized_trim not in SUPPORTED_TRIM_MODES:
        raise ValueError(
            f"Unsupported trim_mode {trim_mode!r}. Expected one of {SUPPORTED_TRIM_MODES}."
        )

    seq = validate_raw_sequence(frames, feature_dim=feature_dim)
    if seq.shape[0] < target_length:
        out = _pad_short_sequence(seq, target_length, normalized_pad)
    elif seq.shape[0] > target_length:
        out = _trim_long_sequence(seq, target_length, normalized_trim)
    else:
        out = seq

    if out.shape != (target_length, feature_dim) or out.dtype != np.float32:
        raise ValueError(
            f"Sliced sequence contract violated: got shape={out.shape}, dtype={out.dtype}."
        )
    return out


def slice_sliding_windows(
    frames: Any,
    window_length: int = config.SEQUENCE_LENGTH,
    *,
    stride: int = 15,
    feature_dim: int = config.FEATURE_DIM,
    pad_mode: str = "zero",
    include_tail: bool = True,
    max_windows: int | None = None,
) -> list[np.ndarray]:
    """Slice one clip into one or more fixed-length ``(window_length, feature_dim)`` windows.

    All windows returned by this function originate from the same clip and must
    be kept in the same train/validation/test split to prevent data leakage.
    """
    if not isinstance(window_length, int) or window_length <= 0:
        raise ValueError(
            f"window_length must be a positive integer, got {window_length!r}."
        )
    if not isinstance(stride, int) or stride <= 0:
        raise ValueError(f"stride must be a positive integer, got {stride!r}.")
    if max_windows is not None and (not isinstance(max_windows, int) or max_windows <= 0):
        raise ValueError(
            f"max_windows must be None or a positive integer, got {max_windows!r}."
        )

    seq = validate_raw_sequence(frames, feature_dim=feature_dim)
    num_frames = seq.shape[0]

    if num_frames <= window_length:
        return [
            slice_sequence(
                seq,
                target_length=window_length,
                feature_dim=feature_dim,
                pad_mode=pad_mode,
            )
        ]

    starts = list(range(0, num_frames - window_length + 1, stride))
    last_start = num_frames - window_length
    if include_tail and starts[-1] != last_start:
        starts.append(last_start)

    if max_windows is not None and len(starts) > max_windows:
        selected = np.rint(
            np.linspace(0, len(starts) - 1, num=max_windows)
        ).astype(np.int64)
        starts = [starts[int(i)] for i in selected]

    return [
        np.ascontiguousarray(seq[start : start + window_length], dtype=np.float32)
        for start in starts
    ]


def convert_clip_file(
    input_path: Path | str,
    output_path: Path | str,
    *,
    target_length: int = config.SEQUENCE_LENGTH,
    feature_dim: int = config.FEATURE_DIM,
    pad_mode: str = "zero",
    trim_mode: str = "uniform",
) -> tuple[int, tuple[int, int]]:
    """Load one raw ``.npy`` clip, standardize to ``(target_length, feature_dim)``, and save.

    Returns ``(original_num_frames, saved_shape)`` for Team 2's export summary.
    """
    src = Path(input_path)
    dst = Path(output_path)
    raw = np.load(src)
    orig_frames = int(raw.shape[0]) if raw.ndim >= 1 else 0
    standardized = slice_sequence(
        raw,
        target_length=target_length,
        feature_dim=feature_dim,
        pad_mode=pad_mode,
        trim_mode=trim_mode,
    )
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.save(dst, standardized)
    return orig_frames, tuple(standardized.shape)


class SequenceBuffer:
    """Rolling fixed-length buffer holding the latest ``sequence_length`` frames.

    Matches the live-inference contract in ``docs/ALIGNMENT.md`` (#10) and
    ``src/vision/prediction_worker.py``:
        buffer.push(vector)
        if buffer.is_full():
            sequence = buffer.get()   # float32 array shaped (30, 1662)
    """

    def __init__(
        self,
        sequence_length: int = config.SEQUENCE_LENGTH,
        feature_dim: int = config.FEATURE_DIM,
    ) -> None:
        if not isinstance(sequence_length, int) or sequence_length <= 0:
            raise ValueError(
                f"sequence_length must be a positive integer, got {sequence_length!r}."
            )
        if not isinstance(feature_dim, int) or feature_dim <= 0:
            raise ValueError(
                f"feature_dim must be a positive integer, got {feature_dim!r}."
            )
        self.sequence_length: int = sequence_length
        self.feature_dim: int = feature_dim
        self._frames: deque[np.ndarray] = deque(maxlen=sequence_length)

    def push(self, vector: Any) -> None:
        """Validate and append one ``(feature_dim,)`` float32 frame vector."""
        validated = validate_frame_vector(vector, feature_dim=self.feature_dim)
        self._frames.append(validated.copy())

    def is_full(self) -> bool:
        """Return True once ``sequence_length`` frames are buffered."""
        return len(self._frames) == self.sequence_length

    def get(self) -> np.ndarray:
        """Return the newest ``(sequence_length, feature_dim)`` float32 tensor.

        Raises ``ValueError`` if called before ``is_full()`` is True.
        """
        if not self.is_full():
            raise ValueError(
                f"SequenceBuffer is not full yet ({len(self._frames)}/{self.sequence_length} frames)."
            )
        return np.ascontiguousarray(np.stack(list(self._frames), axis=0), dtype=np.float32)

    def get_padded(self, pad_mode: str = "zero") -> np.ndarray:
        """Return a ``(sequence_length, feature_dim)`` tensor even if partially filled."""
        if len(self._frames) == 0:
            raise ValueError("SequenceBuffer is empty; cannot build padded sequence.")
        stacked = np.stack(list(self._frames), axis=0)
        return slice_sequence(
            stacked,
            target_length=self.sequence_length,
            feature_dim=self.feature_dim,
            pad_mode=pad_mode,
        )

    def clear(self) -> None:
        """Reset the buffer (e.g., when restarting camera or switching signs)."""
        self._frames.clear()

    def __len__(self) -> int:
        return len(self._frames)

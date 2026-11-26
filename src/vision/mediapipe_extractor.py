"""MediaPipe Holistic frame-to-feature extractor shared across collection,
live translation, and live practice.

All landmark dimensions and ordering rules are read from src/utils/config.py so
live extraction matches Team 1's training preprocessing contract.
"""

from __future__ import annotations

from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from src.utils import config

_GROUP_SPECS: dict[str, tuple[str, int, int, bool]] = {
    # group_name: (mediapipe_attr, num_landmarks, values_per_landmark, include_visibility)
    "pose": ("pose_landmarks", config.POSE_LANDMARKS, config.POSE_VALUES, True),
    "face": ("face_landmarks", config.FACE_LANDMARKS, config.FACE_VALUES, False),
    "left_hand": ("left_hand_landmarks", config.HAND_LANDMARKS, config.HAND_VALUES, False),
    "right_hand": ("right_hand_landmarks", config.HAND_LANDMARKS, config.HAND_VALUES, False),
}


def get_expected_feature_dim(landmark_order: tuple[str, ...] | None = None) -> int:
    """Compute the expected 1D feature vector length for the given landmark order."""
    order = landmark_order if landmark_order is not None else config.LANDMARK_ORDER
    total = 0
    for group in order:
        if group not in _GROUP_SPECS:
            raise ValueError(f"Unsupported landmark group in LANDMARK_ORDER: {group!r}")
        _, count, values, _ = _GROUP_SPECS[group]
        total += count * values
    return total


def _extract_group(
    landmark_list: Any,
    num_landmarks: int,
    values_per_landmark: int,
    include_visibility: bool,
) -> np.ndarray:
    """Flatten one MediaPipe landmark group to float32, or zero-fill if missing."""
    expected_size = num_landmarks * values_per_landmark
    if landmark_list is None or not getattr(landmark_list, "landmark", None):
        return np.zeros(expected_size, dtype=np.float32)

    landmarks = landmark_list.landmark[:num_landmarks]
    if include_visibility:
        arr = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility] for lm in landmarks],
            dtype=np.float32,
        ).reshape(-1)
    else:
        arr = np.array(
            [[lm.x, lm.y, lm.z] for lm in landmarks],
            dtype=np.float32,
        ).reshape(-1)

    if arr.size < expected_size:
        padded = np.zeros(expected_size, dtype=np.float32)
        padded[: arr.size] = arr
        return padded

    return arr[:expected_size]


def results_to_feature_vector(
    results: Any,
    landmark_order: tuple[str, ...] | None = None,
    feature_dim: int | None = None,
) -> np.ndarray:
    """Convert MediaPipe Holistic results into a fixed-order float32 vector.

    Missing landmark groups are zero-filled without changing feature length.
    """
    order = landmark_order if landmark_order is not None else config.LANDMARK_ORDER
    expected_dim = feature_dim if feature_dim is not None else config.FEATURE_DIM
    computed_dim = get_expected_feature_dim(order)
    if computed_dim != expected_dim:
        raise ValueError(
            f"Landmark order {order} produces {computed_dim} features, "
            f"which does not match FEATURE_DIM={expected_dim}."
        )

    parts: list[np.ndarray] = []
    for group in order:
        attr_name, num_landmarks, values_per_landmark, include_visibility = _GROUP_SPECS[group]
        group_landmarks = getattr(results, attr_name, None) if results is not None else None
        parts.append(
            _extract_group(
                group_landmarks,
                num_landmarks=num_landmarks,
                values_per_landmark=values_per_landmark,
                include_visibility=include_visibility,
            )
        )

    vector = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
    if vector.shape != (expected_dim,):
        raise ValueError(
            f"Unexpected feature vector shape {vector.shape}; expected ({expected_dim},)."
        )
    return vector


class LandmarkExtractor:
    """Reusable MediaPipe Holistic extractor for BGR OpenCV frames."""

    def __init__(
        self,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
        static_image_mode: bool = False,
        landmark_order: tuple[str, ...] | None = None,
        feature_dim: int | None = None,
        holistic_processor: Any | None = None,
    ) -> None:
        self.landmark_order: tuple[str, ...] = (
            tuple(landmark_order) if landmark_order is not None else tuple(config.LANDMARK_ORDER)
        )
        self.feature_dim: int = (
            int(feature_dim) if feature_dim is not None else int(config.FEATURE_DIM)
        )

        computed_dim = get_expected_feature_dim(self.landmark_order)
        if computed_dim != self.feature_dim:
            raise ValueError(
                f"Configured LANDMARK_ORDER {self.landmark_order} has {computed_dim} values, "
                f"but FEATURE_DIM is {self.feature_dim}."
            )

        if holistic_processor is not None:
            self._holistic = holistic_processor
        else:
            # refine_face_landmarks=False keeps face landmarks at 468 (not 478)
            self._holistic = mp.solutions.holistic.Holistic(
                static_image_mode=static_image_mode,
                model_complexity=model_complexity,
                refine_face_landmarks=False,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        self._closed = False

    def extract(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, Any]:
        """Extract one (FEATURE_DIM,) float32 feature vector from a BGR frame.

        Returns:
            (vector, results): `vector` is a 1D float32 numpy array of shape
            `(self.feature_dim,)`; `results` is the MediaPipe Holistic output
            intended solely for optional UI drawing.
        """
        if self._closed:
            raise RuntimeError("Cannot call extract() after LandmarkExtractor.close().")

        if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError(
                "frame_bgr must be a 3-channel BGR numpy array with shape (H, W, 3)."
            )
        if frame_bgr.size == 0:
            raise ValueError("frame_bgr cannot be empty.")

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        frame_rgb.flags.writeable = False
        results = self._holistic.process(frame_rgb)
        vector = results_to_feature_vector(
            results,
            landmark_order=self.landmark_order,
            feature_dim=self.feature_dim,
        )
        return vector, results

    def close(self) -> None:
        """Release underlying MediaPipe Holistic resources safely (idempotent)."""
        if not self._closed and self._holistic is not None:
            close_fn = getattr(self._holistic, "close", None)
            if callable(close_fn):
                close_fn()
            self._closed = True

    def __enter__(self) -> LandmarkExtractor:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

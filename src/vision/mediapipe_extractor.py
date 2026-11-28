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

_UPPER_POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
)

_HAND_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    mp.solutions.hands.HAND_CONNECTIONS
)

_FACE_CONTOUR_CONNECTIONS: tuple[tuple[int, int], ...] = tuple(
    set(mp.solutions.face_mesh.FACEMESH_FACE_OVAL)
    | set(mp.solutions.face_mesh.FACEMESH_LIPS)
    | set(mp.solutions.face_mesh.FACEMESH_LEFT_EYEBROW)
    | set(mp.solutions.face_mesh.FACEMESH_RIGHT_EYEBROW)
)
_FACE_BIM_ZONE_LANDMARKS: tuple[int, ...] = (10, 1, 13, 152, 234, 454)


def draw_landmarks_on_frame(frame_bgr: np.ndarray, results: Any) -> np.ndarray:
    """Return an annotated copy of ``frame_bgr`` showing face zones, arms, and hands.

    Draws a clean face contour (oval, eyebrows, lips, and key BIM facial anchor
    zones: forehead, nose, lips, chin, cheeks) alongside upper-body arms and
    21-point hand skeletons so the user sees exact face-and-hand alignment.
    """
    annotated = frame_bgr.copy()
    if results is None or annotated.size == 0:
        return annotated

    height, width = annotated.shape[:2]

    # 1. Face contour + BIM facial anchor points (forehead, nose, lips, chin, cheeks)
    face_lm = getattr(results, "face_landmarks", None)
    if face_lm is not None and getattr(face_lm, "landmark", None):
        f_pts = face_lm.landmark
        for a, b in _FACE_CONTOUR_CONNECTIONS:
            if a < len(f_pts) and b < len(f_pts):
                xa, ya = int(f_pts[a].x * width), int(f_pts[a].y * height)
                xb, yb = int(f_pts[b].x * width), int(f_pts[b].y * height)
                cv2.line(annotated, (xa, ya), (xb, yb), (248, 189, 56), 1, cv2.LINE_AA)
        for idx in _FACE_BIM_ZONE_LANDMARKS:
            if idx < len(f_pts):
                fx, fy = int(f_pts[idx].x * width), int(f_pts[idx].y * height)
                cv2.circle(annotated, (fx, fy), 3, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(annotated, (fx, fy), 2, (245, 158, 11), -1, cv2.LINE_AA)

    # 2. Upper-body shoulder & arm connections
    pose_lm = getattr(results, "pose_landmarks", None)
    if pose_lm is not None and getattr(pose_lm, "landmark", None):
        pts = pose_lm.landmark
        for a, b in _UPPER_POSE_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                pa, pb = pts[a], pts[b]
                if getattr(pa, "visibility", 1.0) >= 0.35 and getattr(pb, "visibility", 1.0) >= 0.35:
                    xa, ya = int(pa.x * width), int(pa.y * height)
                    xb, yb = int(pb.x * width), int(pb.y * height)
                    cv2.line(annotated, (xa, ya), (xb, yb), (250, 165, 96), 2, cv2.LINE_AA)

    hand_specs = (
        ("left_hand_landmarks", (235, 99, 37)),   # Royal blue #2563EB in BGR
        ("right_hand_landmarks", (129, 185, 16)), # Emerald #10B981 in BGR
    )
    for attr_name, color_bgr in hand_specs:
        hand_lm = getattr(results, attr_name, None)
        if hand_lm is None or not getattr(hand_lm, "landmark", None):
            continue
        pts = hand_lm.landmark
        pixel_pts = [(int(lm.x * width), int(lm.y * height)) for lm in pts]
        for a, b in _HAND_CONNECTIONS:
            if a < len(pixel_pts) and b < len(pixel_pts):
                cv2.line(
                    annotated,
                    pixel_pts[a],
                    pixel_pts[b],
                    color_bgr,
                    2,
                    cv2.LINE_AA,
                )
        for px, py in pixel_pts:
            cv2.circle(annotated, (px, py), 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(annotated, (px, py), 3, color_bgr, -1, cv2.LINE_AA)

    return annotated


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


def match_training_aspect(
    vector: np.ndarray,
    frame_width: int,
    frame_height: int,
    target_aspect: float = config.TRAINING_FRAME_ASPECT,
    landmark_order: tuple[str, ...] | None = None,
) -> np.ndarray:
    """Rescale normalized y so geometry matches a ``target_aspect`` (W/H) frame.

    MediaPipe divides x by frame width and y by frame height. A hand touching
    the chin is therefore vertically closer to the shoulders, in normalized
    units, on a 4:3 webcam than in the 16:9 training videos. Scaling y about
    the frame centre by ``target_aspect / (W / H)`` restores the training
    proportions; the signer-centred normalization removes the remaining
    translation and scale. Missing (zero-filled) groups stay zero.
    """
    if frame_width <= 0 or frame_height <= 0 or not target_aspect:
        return vector
    factor = float(target_aspect) / (float(frame_width) / float(frame_height))
    if abs(factor - 1.0) < 1e-3:
        return vector
    out = np.array(vector, dtype=np.float32, copy=True)
    order = landmark_order if landmark_order is not None else config.LANDMARK_ORDER
    offset = 0
    for group in order:
        _, count, values, _ = _GROUP_SPECS[group]
        size = count * values
        segment = out[offset : offset + size]
        if np.any(segment != 0.0):
            ys = segment[1::values]
            segment[1::values] = 0.5 + (ys - 0.5) * factor
        offset += size
    return out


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
        target_aspect: float | None = config.TRAINING_FRAME_ASPECT,
    ) -> None:
        self.target_aspect = target_aspect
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
        if self.target_aspect:
            height, width = frame_bgr.shape[:2]
            vector = match_training_aspect(
                vector, width, height, self.target_aspect, self.landmark_order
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

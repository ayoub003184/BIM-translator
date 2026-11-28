"""Unit tests for src/vision/mediapipe_extractor.py."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from src.utils import config
from src.vision.mediapipe_extractor import (
    LandmarkExtractor,
    draw_landmarks_on_frame,
    get_expected_feature_dim,
    match_training_aspect,
    results_to_feature_vector,
)


def _make_landmarks(count: int, base: float, include_visibility: bool = False) -> SimpleNamespace:
    items = []
    for i in range(count):
        if include_visibility:
            items.append(
                SimpleNamespace(
                    x=base + i * 0.001,
                    y=base + 0.1,
                    z=base + 0.2,
                    visibility=0.85,
                )
            )
        else:
            items.append(
                SimpleNamespace(
                    x=base + i * 0.001,
                    y=base + 0.1,
                    z=base + 0.2,
                )
            )
    return SimpleNamespace(landmark=items)


class _FakeHolistic:
    """Deterministic stand-in for MediaPipe Holistic in unit tests."""

    def __init__(self, results: SimpleNamespace | None) -> None:
        self._results = results
        self.last_rgb_frame: np.ndarray | None = None
        self.closed = False

    def process(self, image_rgb: np.ndarray) -> SimpleNamespace | None:
        self.last_rgb_frame = image_rgb.copy()
        return self._results

    def close(self) -> None:
        self.closed = True


def test_config_feature_dim_matches_landmark_order() -> None:
    assert get_expected_feature_dim(config.LANDMARK_ORDER) == config.FEATURE_DIM


def test_deterministic_landmark_order_and_dtype() -> None:
    fake_results = SimpleNamespace(
        pose_landmarks=_make_landmarks(config.POSE_LANDMARKS, 1.0, include_visibility=True),
        face_landmarks=_make_landmarks(config.FACE_LANDMARKS, 2.0, include_visibility=False),
        left_hand_landmarks=_make_landmarks(config.HAND_LANDMARKS, 3.0, include_visibility=False),
        right_hand_landmarks=_make_landmarks(config.HAND_LANDMARKS, 4.0, include_visibility=False),
    )

    holistic = _FakeHolistic(fake_results)
    extractor = LandmarkExtractor(holistic_processor=holistic)

    frame_bgr = np.zeros((64, 64, 3), dtype=np.uint8)
    frame_bgr[:, :, 0] = 200  # Blue channel in BGR -> channel 2 in RGB

    vector, results = extractor.extract(frame_bgr)

    assert vector.dtype == np.float32
    assert vector.shape == (config.FEATURE_DIM,)
    assert results is fake_results
    assert holistic.last_rgb_frame is not None
    assert holistic.last_rgb_frame[0, 0, 2] == 200
    assert holistic.last_rgb_frame[0, 0, 0] == 0

    offset = 0
    expected_starts = {
        "pose": (config.POSE_LANDMARKS * config.POSE_VALUES, 1.0),
        "face": (config.FACE_LANDMARKS * config.FACE_VALUES, 2.0),
        "left_hand": (config.HAND_LANDMARKS * config.HAND_VALUES, 3.0),
        "right_hand": (config.HAND_LANDMARKS * config.HAND_VALUES, 4.0),
    }
    for group in config.LANDMARK_ORDER:
        size, expected_first_val = expected_starts[group]
        assert np.isclose(vector[offset], expected_first_val)
        if group == "pose":
            assert np.isclose(vector[offset + 3], 0.85)
        offset += size

    assert offset == config.FEATURE_DIM


def test_missing_landmark_groups_are_zero_filled() -> None:
    partial_results = SimpleNamespace(
        pose_landmarks=_make_landmarks(config.POSE_LANDMARKS, 1.0, include_visibility=True),
        face_landmarks=None,
        left_hand_landmarks=None,
        right_hand_landmarks=_make_landmarks(config.HAND_LANDMARKS, 4.0, include_visibility=False),
    )

    vector = results_to_feature_vector(partial_results)
    assert vector.dtype == np.float32
    assert vector.shape == (config.FEATURE_DIM,)

    offset = 0
    sizes = {
        "pose": config.POSE_LANDMARKS * config.POSE_VALUES,
        "face": config.FACE_LANDMARKS * config.FACE_VALUES,
        "left_hand": config.HAND_LANDMARKS * config.HAND_VALUES,
        "right_hand": config.HAND_LANDMARKS * config.HAND_VALUES,
    }
    for group in config.LANDMARK_ORDER:
        size = sizes[group]
        segment = vector[offset : offset + size]
        if group in ("face", "left_hand"):
            assert np.all(segment == 0.0)
        else:
            assert not np.all(segment == 0.0)
        offset += size


def test_all_missing_landmarks_return_zero_vector() -> None:
    vector = results_to_feature_vector(None)
    assert vector.dtype == np.float32
    assert vector.shape == (config.FEATURE_DIM,)
    assert np.all(vector == 0.0)


def test_mismatched_feature_dim_raises_value_error() -> None:
    with pytest.raises(ValueError):
        LandmarkExtractor(
            landmark_order=("pose", "left_hand", "right_hand"),
            feature_dim=1662,
            holistic_processor=_FakeHolistic(None),
        )


def test_invalid_frame_rejected() -> None:
    extractor = LandmarkExtractor(holistic_processor=_FakeHolistic(None))
    with pytest.raises(ValueError):
        extractor.extract(np.zeros((64, 64), dtype=np.uint8))
    with pytest.raises(ValueError):
        extractor.extract(np.zeros((0, 0, 3), dtype=np.uint8))


def test_close_is_idempotent_and_blocks_further_extraction() -> None:
    holistic = _FakeHolistic(None)
    with LandmarkExtractor(holistic_processor=holistic) as extractor:
        vec, _ = extractor.extract(np.zeros((32, 32, 3), dtype=np.uint8))
        assert vec.shape == (config.FEATURE_DIM,)

    assert holistic.closed is True
    extractor.close()  # idempotent

    with pytest.raises(RuntimeError):
        extractor.extract(np.zeros((32, 32, 3), dtype=np.uint8))


def test_real_mediapipe_blank_frame_smoke() -> None:
    """Verify real MediaPipe Holistic initializes, outputs valid float32 shape, and closes."""
    blank_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    with LandmarkExtractor(static_image_mode=True) as extractor:
        vector, _ = extractor.extract(blank_bgr)
        assert vector.dtype == np.float32
        assert vector.shape == (config.FEATURE_DIM,)
        assert not np.isnan(vector).any()


def test_draw_landmarks_on_frame_preserves_input_and_draws_skeleton() -> None:
    frame_bgr = np.zeros((120, 160, 3), dtype=np.uint8)
    fake_results = SimpleNamespace(
        pose_landmarks=_make_landmarks(config.POSE_LANDMARKS, 0.3, include_visibility=True),
        face_landmarks=None,
        left_hand_landmarks=_make_landmarks(config.HAND_LANDMARKS, 0.4, include_visibility=False),
        right_hand_landmarks=_make_landmarks(config.HAND_LANDMARKS, 0.5, include_visibility=False),
    )
    annotated = draw_landmarks_on_frame(frame_bgr, fake_results)
    assert np.all(frame_bgr == 0)  # never mutates raw input frame
    assert annotated.shape == frame_bgr.shape
    assert int(annotated.sum()) > 0


def test_match_training_aspect_rescales_vertical_axis_and_keeps_missing_zero() -> None:
    vec = np.zeros((config.FEATURE_DIM,), dtype=np.float32)
    vec[0] = 0.40  # pose[0].x
    vec[1] = 0.30  # pose[0].y (above center 0.5)
    vec[3] = 0.90  # pose[0].visibility
    # 16:9 frame (1280x720) -> no change
    same = match_training_aspect(vec, 1280, 720)
    np.testing.assert_allclose(same, vec, atol=1e-6)
    # 4:3 webcam frame (640x480) -> y distance from 0.5 scales by (16/9)/(4/3) = 4/3
    rescaled = match_training_aspect(vec, 640, 480)
    assert rescaled[0] == pytest.approx(0.40)
    assert rescaled[1] == pytest.approx(0.5 + (0.30 - 0.5) * (4.0 / 3.0), abs=1e-5)
    assert np.all(rescaled[132:] == 0.0)  # missing face/hands remain zero


def test_prediction_worker_survives_transient_hand_dropout_and_resets_after_gap() -> None:
    import time
    from src.vision.prediction_worker import PredictionWorker

    hand_results = SimpleNamespace(
        pose_landmarks=_make_landmarks(config.POSE_LANDMARKS, 0.3, include_visibility=True),
        face_landmarks=None,
        left_hand_landmarks=None,
        right_hand_landmarks=_make_landmarks(config.HAND_LANDMARKS, 0.5, include_visibility=False),
    )
    no_hand_results = SimpleNamespace(
        pose_landmarks=_make_landmarks(config.POSE_LANDMARKS, 0.3, include_visibility=True),
        face_landmarks=None,
        left_hand_landmarks=None,
        right_hand_landmarks=None,
    )

    # Sequence of 30 frames with a 2-frame motion-blur hand drop in the middle (frames 14-15),
    # followed by 5 no-hand frames to trigger a true sign-boundary reset.
    scripted = (
        [hand_results] * 14
        + [no_hand_results] * 2
        + [hand_results] * 14
        + [no_hand_results] * 5
    )

    class _ScriptedExtractor:
        def __init__(self) -> None:
            self.idx = 0

        def extract(self, _frame_bgr: np.ndarray):
            res = scripted[min(self.idx, len(scripted) - 1)]
            self.idx += 1
            return results_to_feature_vector(res), res

        def close(self) -> None:
            pass

    class _RecorderAdapter:
        def __init__(self) -> None:
            self.predict_calls = 0
            self.reset_calls = 0

        def predict_completed(self, seq: np.ndarray):
            assert seq.shape == (config.SEQUENCE_LENGTH, config.FEATURE_DIM)
            self.predict_calls += 1
            return SimpleNamespace(class_id="hi", confidence=0.95, is_stable=True)

        def reset(self) -> None:
            self.reset_calls += 1

    adapter = _RecorderAdapter()
    worker = PredictionWorker(
        adapter,
        no_hands_reset_frames=5,
        extractor_factory=_ScriptedExtractor,
    )
    worker.start()
    dummy_frame = np.zeros((32, 32, 3), dtype=np.uint8)
    try:
        for _ in range(len(scripted)):
            worker.submit(dummy_frame)
            time.sleep(0.008)
        time.sleep(0.05)
    finally:
        worker.stop()

    # Despite the 2-frame mid-sign dropout, the 30-frame window completed and predicted,
    # and the trailing 5-frame gap then reset the adapter cleanly once.
    assert adapter.predict_calls == 1
    assert adapter.reset_calls == 1

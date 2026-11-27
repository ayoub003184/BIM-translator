"""Unit tests for PracticeEvaluator state machine and model-adapter integration."""

import time
import numpy as np
import pytest

from src.quiz.practice_evaluator import PracticeEvaluator, PracticeState
from src.utils import config
from src.utils.model_adapter import Prediction, StabilityFilter

SAMPLE_VOCAB = [
    {"id": "hi", "label_ms": "Hai", "category": "greeting", "preview_asset": "assets/sign_previews/hi.gif"},
    {"id": "baik", "label_ms": "Baik", "category": "adjective", "preview_asset": "assets/sign_previews/baik.gif"},
    {"id": "baik_2", "label_ms": "Baik (varian 2)", "category": "adjective", "preview_asset": "assets/sign_previews/baik_2.gif"},
]


class _FakeAdapter:
    def __init__(self, predicted_id: str, predicted_label: str, confidence: float):
        self.predicted_id = predicted_id
        self.predicted_label = predicted_label
        self.confidence = confidence
        self.stability = StabilityFilter(threshold=0.80, window=5, min_agree=4)
        self.reset_calls = 0

    def reset(self) -> None:
        self.reset_calls += 1

    def predict(self, sequence: np.ndarray) -> Prediction:
        assert sequence.shape == (config.SEQUENCE_LENGTH, config.FEATURE_DIM)
        return Prediction(
            class_id=self.predicted_id,
            class_index=0,
            label_ms=self.predicted_label,
            confidence=self.confidence,
            timestamp=time.time(),
            is_stable=True,
        )


def test_practice_countdown_capture_and_match():
    adapter = _FakeAdapter("baik_2", "Baik (varian 2)", 0.91)
    ev = PracticeEvaluator(adapter, SAMPLE_VOCAB, countdown_seconds=2, seed=42)
    assert ev.state == PracticeState.IDLE

    target = ev.start_prompt("baik")
    assert target.class_id == "baik"
    assert ev.state == PracticeState.PROMPT

    assert ev.begin_countdown() == PracticeState.COUNTDOWN
    assert ev.countdown_remaining == 2
    assert ev.tick_countdown() == PracticeState.COUNTDOWN
    assert ev.countdown_remaining == 1
    assert ev.tick_countdown() == PracticeState.CAPTURING
    assert adapter.reset_calls == 1

    frame = np.zeros((config.FEATURE_DIM,), dtype=np.float32)
    for _ in range(config.SEQUENCE_LENGTH - 1):
        assert ev.push_frame_vector(frame) is None
        assert ev.state == PracticeState.CAPTURING

    result = ev.push_frame_vector(frame)
    assert result is not None
    assert ev.state == PracticeState.RESULT
    assert result.matched is True
    assert result.passes_confidence is True


def test_practice_mismatch_and_low_confidence():
    adapter = _FakeAdapter("hi", "Hai", 0.55)
    ev = PracticeEvaluator(adapter, SAMPLE_VOCAB, countdown_seconds=0)
    ev.start_prompt("baik")
    assert ev.begin_countdown() == PracticeState.CAPTURING

    frame = np.zeros((config.FEATURE_DIM,), dtype=np.float32)
    result = None
    for _ in range(config.SEQUENCE_LENGTH):
        result = ev.push_frame_vector(frame)
    assert result is not None
    assert result.matched is False
    assert result.passes_confidence is False


def test_practice_cancel_error_and_reset():
    adapter = _FakeAdapter("hi", "Hai", 0.90)
    ev = PracticeEvaluator(adapter, SAMPLE_VOCAB, countdown_seconds=3)
    ev.start_prompt("hi")
    ev.begin_countdown()
    ev.cancel()
    assert ev.state == PracticeState.PROMPT
    assert ev.captured_frames == 0

    ev.fail("Camera disconnected")
    assert ev.state == PracticeState.ERROR
    assert "Camera" in ev.error_message

    ev.reset()
    assert ev.state == PracticeState.IDLE
    assert ev.target is None
    assert ev.error_message == ""

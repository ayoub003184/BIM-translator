"""State machine for live Word-to-Sign practice using the shared ModelAdapter.

Coordinates prompt selection, countdown, 30-frame sequence capture via
``SequenceBuffer``, and evaluation through ``ModelAdapter.predict()`` without
loading TensorFlow/Keras directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np

from src.quiz.quiz_engine import has_real_video_preview
from src.utils import config
from src.utils.vocabulary import canonical_class_id, load_vocabulary
from src.vision.sequence_slicer import SequenceBuffer


class PracticeState(str, Enum):
    """Lifecycle states for one live sign-practice attempt."""

    IDLE = "idle"
    PROMPT = "prompt"
    COUNTDOWN = "countdown"
    CAPTURING = "capturing"
    EVALUATING = "evaluating"
    RESULT = "result"
    ERROR = "error"


@dataclass(frozen=True)
class PracticeTarget:
    """Target BIM sign requested from the user."""

    class_id: str
    label_ms: str
    preview_asset: str
    category: str


@dataclass(frozen=True)
class PracticeResult:
    """Model feedback for one completed 30-frame practice attempt."""

    target_id: str
    target_label_ms: str
    predicted_id: str
    predicted_label_ms: str
    confidence: float
    matched: bool
    passes_confidence: bool
    feedback_text: str


PRACTICE_DISCLAIMER = (
    "Practice feedback reflects automated model recognition only and is not "
    "a formal assessment of BIM proficiency."
)


class PracticeEvaluator:
    """Manages live sign-practice states, frame buffering, and model feedback."""

    def __init__(
        self,
        adapter: Any,
        vocabulary: Sequence[dict[str, str]] | None = None,
        *,
        dictionary_path: Path | str | None = None,
        sequence_length: int = config.SEQUENCE_LENGTH,
        feature_dim: int = config.FEATURE_DIM,
        countdown_seconds: int = config.PRACTICE_COUNTDOWN_SEC,
        confidence_threshold: float | None = None,
        seed: int | None = None,
        prefer_video_previews: bool = False,
    ) -> None:
        if adapter is None:
            raise ValueError("PracticeEvaluator requires a non-None model adapter.")
        if countdown_seconds < 0:
            raise ValueError(
                f"countdown_seconds must be >= 0, got {countdown_seconds}."
            )

        raw_entries = (
            list(vocabulary)
            if vocabulary is not None
            else load_vocabulary(dictionary_path)
        )
        if not raw_entries:
            raise ValueError("Cannot initialize PracticeEvaluator with empty vocabulary.")

        self._targets: tuple[PracticeTarget, ...] = tuple(
            PracticeTarget(
                class_id=str(entry["id"]).strip(),
                label_ms=str(entry["label_ms"]).strip(),
                preview_asset=str(entry.get("preview_asset", "")).strip(),
                category=str(entry.get("category", "general")).strip() or "general",
            )
            for entry in raw_entries
        )
        self._adapter = adapter
        self._buffer = SequenceBuffer(
            sequence_length=sequence_length,
            feature_dim=feature_dim,
        )
        self._countdown_seconds = int(countdown_seconds)
        self._countdown_remaining = 0
        self._prefer_video_previews = bool(prefer_video_previews)
        self._rng = random.Random(seed)

        # Read calibrated threshold from adapter stability filter if available
        adapter_thresh = getattr(
            getattr(adapter, "stability", None),
            "threshold",
            config.CONFIDENCE_THRESHOLD,
        )
        self._confidence_threshold = float(
            confidence_threshold if confidence_threshold is not None else adapter_thresh
        )

        self._state: PracticeState = PracticeState.IDLE
        self._target: PracticeTarget | None = None
        self._result: PracticeResult | None = None
        self._error_message: str = ""
        self._last_target_id: str | None = None

    @property
    def state(self) -> PracticeState:
        return self._state

    @property
    def target(self) -> PracticeTarget | None:
        return self._target

    @property
    def result(self) -> PracticeResult | None:
        return self._result

    @property
    def error_message(self) -> str:
        return self._error_message

    @property
    def countdown_remaining(self) -> int:
        return self._countdown_remaining

    @property
    def captured_frames(self) -> int:
        return len(self._buffer)

    @property
    def required_frames(self) -> int:
        return self._buffer.sequence_length

    @property
    def confidence_threshold(self) -> float:
        return self._confidence_threshold

    def start_prompt(self, target_id: str | None = None) -> PracticeTarget:
        """Select a target sign and move into PROMPT state."""
        self._buffer.clear()
        self._result = None
        self._error_message = ""
        self._countdown_remaining = 0

        if target_id is not None:
            matches = [item for item in self._targets if item.class_id == target_id]
            if not matches:
                raise ValueError(f"Unknown practice target ID {target_id!r}.")
            chosen = matches[0]
        else:
            pool = self._targets
            if self._prefer_video_previews:
                video_pool = tuple(
                    item for item in self._targets if has_real_video_preview(item.preview_asset)
                )
                if video_pool:
                    pool = video_pool
            candidates = (
                [item for item in pool if item.class_id != self._last_target_id]
                if len(pool) > 1 and self._last_target_id is not None
                else list(pool)
            )
            chosen = self._rng.choice(candidates)

        self._target = chosen
        self._last_target_id = chosen.class_id
        self._state = PracticeState.PROMPT
        return chosen

    def begin_countdown(self) -> PracticeState:
        """Transition from PROMPT/RESULT/ERROR into COUNTDOWN (or CAPTURING if 0s)."""
        if self._target is None:
            raise RuntimeError("Call start_prompt() before begin_countdown().")

        self._buffer.clear()
        self._result = None
        self._error_message = ""
        if self._countdown_seconds <= 0:
            return self.begin_capturing()

        self._countdown_remaining = self._countdown_seconds
        self._state = PracticeState.COUNTDOWN
        return self._state

    def tick_countdown(self) -> PracticeState:
        """Advance countdown by 1 second; starts capturing automatically at 0."""
        if self._state != PracticeState.COUNTDOWN:
            return self._state

        self._countdown_remaining = max(0, self._countdown_remaining - 1)
        if self._countdown_remaining == 0:
            return self.begin_capturing()
        return self._state

    def begin_capturing(self) -> PracticeState:
        """Clear old frames/stability history and start capturing 30 frames."""
        if self._target is None:
            raise RuntimeError("Call start_prompt() before begin_capturing().")

        self._buffer.clear()
        reset_fn = getattr(self._adapter, "reset", None)
        if callable(reset_fn):
            reset_fn()
        self._countdown_remaining = 0
        self._result = None
        self._error_message = ""
        self._state = PracticeState.CAPTURING
        return self._state

    def push_frame_vector(self, vector: np.ndarray) -> PracticeResult | None:
        """Append one extracted frame vector; evaluate once 30 frames are buffered."""
        if self._state != PracticeState.CAPTURING or self._target is None:
            return None

        try:
            self._buffer.push(vector)
        except Exception as exc:
            return self.fail(f"Invalid landmark frame during practice: {exc}")

        if not self._buffer.is_full():
            return None

        return self.evaluate_sequence(self._buffer.get())

    def evaluate_sequence(self, sequence: np.ndarray) -> PracticeResult | None:
        """Evaluate one complete, uniformly sampled practice gesture."""
        if self._state != PracticeState.CAPTURING or self._target is None:
            return None
        self._state = PracticeState.EVALUATING
        try:
            prediction = self._adapter.predict(sequence)
        except Exception as exc:
            return self.fail(f"Model evaluation failed: {exc}")

        target_canon = canonical_class_id(self._target.class_id)
        pred_canon = canonical_class_id(str(prediction.class_id))
        matched = (
            str(prediction.class_id) == self._target.class_id
            or pred_canon == target_canon
        )
        confidence = float(prediction.confidence)
        passes_conf = confidence >= self._confidence_threshold

        if matched and passes_conf:
            feedback = (
                f"Match! Recognized '{prediction.label_ms}' "
                f"with {confidence:.0%} confidence."
            )
        elif matched:
            feedback = (
                f"Close match: top prediction was '{prediction.label_ms}' "
                f"({confidence:.0%}), below the {self._confidence_threshold:.0%} threshold."
            )
        else:
            feedback = (
                f"Not matched: model predicted '{prediction.label_ms}' ({confidence:.0%}) "
                f"instead of '{self._target.label_ms}'."
            )

        self._result = PracticeResult(
            target_id=self._target.class_id,
            target_label_ms=self._target.label_ms,
            predicted_id=str(prediction.class_id),
            predicted_label_ms=str(prediction.label_ms),
            confidence=confidence,
            matched=matched,
            passes_confidence=passes_conf,
            feedback_text=feedback,
        )
        self._state = PracticeState.RESULT
        return self._result

    def cancel(self) -> None:
        """Cancel an in-progress countdown or capture and return to PROMPT/IDLE."""
        self._buffer.clear()
        self._countdown_remaining = 0
        self._error_message = ""
        self._state = PracticeState.PROMPT if self._target is not None else PracticeState.IDLE

    def fail(self, message: str) -> None:
        """Move safely into ERROR state with a user-facing message."""
        self._buffer.clear()
        self._countdown_remaining = 0
        self._error_message = str(message).strip() or "Practice interrupted."
        self._state = PracticeState.ERROR
        return None

    def reset(self) -> None:
        """Reset evaluator completely back to IDLE."""
        self._buffer.clear()
        reset_fn = getattr(self._adapter, "reset", None)
        if callable(reset_fn):
            reset_fn()
        self._target = None
        self._result = None
        self._error_message = ""
        self._countdown_remaining = 0
        self._state = PracticeState.IDLE

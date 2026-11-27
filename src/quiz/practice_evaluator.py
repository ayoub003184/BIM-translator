from dataclasses import dataclass
from enum import Enum
from typing import Any


class PracticeState(Enum):
    IDLE = "IDLE"
    PROMPT = "PROMPT"
    COUNTDOWN = "COUNTDOWN"
    CAPTURING = "CAPTURING"
    EVALUATING = "EVALUATING"
    RESULT = "RESULT"
    ERROR = "ERROR"


@dataclass
class PracticeResult:
    target_id: str
    target_label: str
    predicted_id: str
    predicted_label: str
    confidence: float
    is_match: bool
    feedback_note: str = "Model feedback only; not a certification of BIM proficiency."


class PracticeEvaluator:
    def __init__(self, sequence_buffer: Any, model_adapter: Any):
        self._buffer = sequence_buffer
        self._model = model_adapter
        self.state = PracticeState.IDLE
        self.target_id: str | None = None
        self.target_label: str | None = None
        self.last_result: PracticeResult | None = None
        self.error_message: str | None = None

    def start_prompt(self, target_id: str, target_label: str) -> None:
        if not target_id or not target_label:
            raise ValueError("Target vocabulary ID and label are required.")
        self.target_id = target_id
        self.target_label = target_label
        self.last_result = None
        self.error_message = None
        self.state = PracticeState.PROMPT

    def start_countdown(self) -> None:
        if self.state != PracticeState.PROMPT:
            raise RuntimeError("Countdown can only start from PROMPT state.")
        self.state = PracticeState.COUNTDOWN

    def start_capturing(self) -> None:
        if self.state != PracticeState.COUNTDOWN:
            raise RuntimeError("Capturing can only start from COUNTDOWN state.")
        self._buffer.clear()
        self.state = PracticeState.CAPTURING

    def push_frame(self, features: Any) -> PracticeResult | None:
        if self.state != PracticeState.CAPTURING:
            return None

        try:
            self._buffer.push(features)
        except Exception as exc:
            self.fail(f"Invalid frame input: {exc}")
            return None

        if not self._buffer.is_full():
            return None

        return self._evaluate()

    def _evaluate(self) -> PracticeResult | None:
        self.state = PracticeState.EVALUATING
        if self._model is None:
            self.fail("Model is not available.")
            return None

        try:
            sequence = self._buffer.get()
            prediction = self._model.predict(sequence)
            predicted_id = str(prediction.class_id)
            predicted_label = str(prediction.label_ms)
            confidence = float(prediction.confidence)
        except Exception as exc:
            self.fail(f"Inference failed: {exc}")
            return None

        self.last_result = PracticeResult(
            target_id=self.target_id or "",
            target_label=self.target_label or "",
            predicted_id=predicted_id,
            predicted_label=predicted_label,
            confidence=confidence,
            is_match=(predicted_id == self.target_id),
        )
        self.state = PracticeState.RESULT
        return self.last_result

    def cancel(self) -> None:
        self._buffer.clear()
        self.state = PracticeState.IDLE

    def fail(self, message: str) -> None:
        self._buffer.clear()
        self.error_message = message
        self.state = PracticeState.ERROR

    def reset(self) -> None:
        self._buffer.clear()
        self.state = PracticeState.IDLE
        self.target_id = None
        self.target_label = None
        self.last_result = None
        self.error_message = None
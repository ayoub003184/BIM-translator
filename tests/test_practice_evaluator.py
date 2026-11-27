from dataclasses import dataclass
from src.quiz.practice_evaluator import PracticeEvaluator, PracticeState


@dataclass
class DummyPrediction:
    class_id: str
    label_ms: str
    confidence: float


class FakeSequenceBuffer:
    def __init__(self, window_size: int = 30):
        self.window_size = window_size
        self.frames = []
        self.clear_count = 0

    def push(self, frame):
        self.frames.append(frame)

    def is_full(self) -> bool:
        return len(self.frames) >= self.window_size

    def get(self):
        return list(self.frames)

    def clear(self):
        self.frames.clear()
        self.clear_count += 1


class FakeModelAdapter:
    def __init__(self, prediction: DummyPrediction | None = None, should_fail: bool = False):
        self.prediction = prediction
        self.should_fail = should_fail

    def predict(self, sequence):
        if self.should_fail:
            raise RuntimeError("Mock inference failure")
        return self.prediction


def test_full_flow_fresh_sequence_and_match():
    buf = FakeSequenceBuffer(window_size=30)
    buf.push([0.0])
    model = FakeModelAdapter(DummyPrediction("tolong", "Tolong", 0.92))
    evaluator = PracticeEvaluator(buf, model)

    assert evaluator.state == PracticeState.IDLE
    evaluator.start_prompt("tolong", "Tolong")
    assert evaluator.state == PracticeState.PROMPT

    evaluator.start_countdown()
    assert evaluator.state == PracticeState.COUNTDOWN

    evaluator.start_capturing()
    assert evaluator.state == PracticeState.CAPTURING
    assert buf.clear_count == 1
    assert len(buf.frames) == 0

    result = None
    for i in range(30):
        result = evaluator.push_frame([float(i)])

    assert evaluator.state == PracticeState.RESULT
    assert result is not None
    assert result.is_match is True
    assert result.predicted_id == "tolong"
    assert result.confidence == 0.92


def test_mismatch_result():
    buf = FakeSequenceBuffer(window_size=30)
    model = FakeModelAdapter(DummyPrediction("air", "Air", 0.81))
    evaluator = PracticeEvaluator(buf, model)

    evaluator.start_prompt("tolong", "Tolong")
    evaluator.start_countdown()
    evaluator.start_capturing()

    result = None
    for _ in range(30):
        result = evaluator.push_frame([0.1])

    assert evaluator.state == PracticeState.RESULT
    assert result is not None
    assert result.is_match is False


def test_cancel_and_reset():
    buf = FakeSequenceBuffer(window_size=30)
    model = FakeModelAdapter(DummyPrediction("tolong", "Tolong", 0.9))
    evaluator = PracticeEvaluator(buf, model)

    evaluator.start_prompt("tolong", "Tolong")
    evaluator.start_countdown()
    evaluator.start_capturing()
    evaluator.push_frame([0.1])

    evaluator.cancel()
    assert evaluator.state == PracticeState.IDLE
    assert len(buf.frames) == 0

    evaluator.reset()
    assert evaluator.state == PracticeState.IDLE
    assert evaluator.target_id is None
    assert evaluator.last_result is None


def test_inference_error_and_missing_model():
    buf = FakeSequenceBuffer(window_size=30)
    failing_model = FakeModelAdapter(should_fail=True)
    evaluator = PracticeEvaluator(buf, failing_model)

    evaluator.start_prompt("tolong", "Tolong")
    evaluator.start_countdown()
    evaluator.start_capturing()

    for _ in range(30):
        evaluator.push_frame([0.1])

    assert evaluator.state == PracticeState.ERROR
    assert evaluator.error_message is not None

    evaluator_no_model = PracticeEvaluator(FakeSequenceBuffer(window_size=30), None)
    evaluator_no_model.start_prompt("tolong", "Tolong")
    evaluator_no_model.start_countdown()
    evaluator_no_model.start_capturing()
    for _ in range(30):
        evaluator_no_model.push_frame([0.1])
    assert evaluator_no_model.state == PracticeState.ERROR
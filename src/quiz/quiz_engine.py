from dataclasses import dataclass
import random
from src.utils.vocabulary import load_vocabulary


@dataclass
class QuizOption:
    vocab_id: str
    label: str
    preview_path: str


@dataclass
class QuizQuestion:
    mode: str
    prompt_id: str
    prompt_label: str
    prompt_preview: str
    options: list[QuizOption]


@dataclass
class AnswerResult:
    is_correct: bool
    selected_id: str
    correct_id: str
    correct_label: str


@dataclass
class SessionStats:
    score: int = 0
    attempts: int = 0
    streak: int = 0

    @property
    def accuracy(self) -> float:
        if self.attempts == 0:
            return 0.0
        return round((self.score / self.attempts) * 100, 1)


class QuizEngine:
    VALID_MODES = ("sign_to_word", "word_to_sign")

    def __init__(self, vocabulary: list[dict] | None = None, seed: int | None = None):
        raw_vocab = load_vocabulary() if vocabulary is None else vocabulary
        if not raw_vocab:
            raise ValueError("Vocabulary cannot be empty.")

        self._vocab = [self._parse_item(item) for item in raw_vocab]
        self._rng = random.Random(seed)
        self.stats = SessionStats()
        self.current_question: QuizQuestion | None = None
        self._last_prompt_id: str | None = None

    def _parse_item(self, item: dict) -> QuizOption:
        vocab_id = str(item.get("id", "")).strip()
        label = str(item.get("label_ms", "")).strip()
        preview_path = str(item.get("preview_asset", "")).strip()
        if not vocab_id or not label:
            raise ValueError("Each vocabulary item must have 'id' and 'label_ms'.")
        return QuizOption(vocab_id=vocab_id, label=label, preview_path=preview_path)

    def next_question(self, mode: str = "sign_to_word") -> QuizQuestion:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported quiz mode: {mode}")
        if len(self._vocab) < 4:
            raise ValueError("At least 4 vocabulary items are required to generate a question.")

        candidates = [v for v in self._vocab if v.vocab_id != self._last_prompt_id]
        target = self._rng.choice(candidates)
        self._last_prompt_id = target.vocab_id

        distractors = self._rng.sample(
            [v for v in self._vocab if v.vocab_id != target.vocab_id], 3
        )
        options = [target] + distractors
        self._rng.shuffle(options)

        self.current_question = QuizQuestion(
            mode=mode,
            prompt_id=target.vocab_id,
            prompt_label=target.label,
            prompt_preview=target.preview_path,
            options=options,
        )
        return self.current_question

    def submit_answer(self, selected_id: str) -> AnswerResult:
        if self.current_question is None:
            raise RuntimeError("No active question. Call next_question() first.")

        valid_ids = {opt.vocab_id for opt in self.current_question.options}
        if selected_id not in valid_ids:
            raise ValueError(f"Invalid answer ID: {selected_id}")

        is_correct = selected_id == self.current_question.prompt_id
        self.stats.attempts += 1
        if is_correct:
            self.stats.score += 1
            self.stats.streak += 1
        else:
            self.stats.streak = 0

        return AnswerResult(
            is_correct=is_correct,
            selected_id=selected_id,
            correct_id=self.current_question.prompt_id,
            correct_label=self.current_question.prompt_label,
        )

    def reset_stats(self) -> None:
        self.stats = SessionStats()
        self.current_question = None
        self._last_prompt_id = None
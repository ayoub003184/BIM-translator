"""Framework-independent BIM Quiz domain logic (Sign-to-Word & Word-to-Sign).

Reads vocabulary strictly through ``src.utils.vocabulary.load_vocabulary`` so
class IDs, Malay display labels, and preview asset paths remain synchronized
with ``data/bim_dictionary.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import random
from typing import Sequence

from src.utils import config
from src.utils.vocabulary import load_vocabulary

_VIDEO_SUFFIXES = (".mp4", ".webm", ".avi", ".mov")


def has_real_video_preview(preview_asset: str) -> bool:
    """Return True if a real video file (.mp4/.webm/.avi/.mov) exists for ``preview_asset``."""
    if not preview_asset:
        return False
    base = config.PROJECT_ROOT / preview_asset
    return any(base.with_suffix(ext).is_file() for ext in _VIDEO_SUFFIXES)


class QuizMode(str, Enum):
    """Supported bidirectional quiz formats."""

    SIGN_TO_WORD = "sign_to_word"
    WORD_TO_SIGN = "word_to_sign"


@dataclass(frozen=True)
class QuizOption:
    """One selectable answer option in a quiz question."""

    class_id: str
    label_ms: str
    preview_asset: str
    category: str


@dataclass(frozen=True)
class QuizQuestion:
    """One generated multiple-choice question."""

    mode: QuizMode
    target: QuizOption
    options: tuple[QuizOption, ...]

    @property
    def correct_id(self) -> str:
        return self.target.class_id


@dataclass(frozen=True)
class AnswerResult:
    """Immediate outcome after submitting an answer for a question."""

    question: QuizQuestion
    selected_id: str
    is_correct: bool
    correct_id: str
    correct_label_ms: str


@dataclass(frozen=True)
class QuizStats:
    """Session-level quiz statistics."""

    score: int = 0
    attempts: int = 0
    streak: int = 0
    best_streak: int = 0

    @property
    def accuracy(self) -> float:
        if self.attempts <= 0:
            return 0.0
        return self.score / self.attempts


class QuizEngine:
    """Generates Sign-to-Word and Word-to-Sign questions and tracks score."""

    def __init__(
        self,
        vocabulary: Sequence[dict[str, str]] | None = None,
        *,
        dictionary_path: Path | str | None = None,
        num_options: int = config.QUIZ_NUM_OPTIONS,
        seed: int | None = None,
        prefer_video_previews: bool = False,
    ) -> None:
        if num_options < 2:
            raise ValueError(f"num_options must be >= 2, got {num_options}.")

        raw_entries = (
            list(vocabulary)
            if vocabulary is not None
            else load_vocabulary(dictionary_path)
        )
        if not raw_entries:
            raise ValueError("Cannot initialize QuizEngine with an empty vocabulary.")

        seen_ids: set[str] = set()
        options: list[QuizOption] = []
        for entry in raw_entries:
            class_id = str(entry.get("id", "")).strip()
            label_ms = str(entry.get("label_ms", "")).strip()
            if not class_id or not label_ms:
                raise ValueError(
                    "Each vocabulary entry must include non-empty 'id' and 'label_ms'."
                )
            if class_id in seen_ids:
                raise ValueError(f"Duplicate vocabulary ID in QuizEngine: {class_id!r}")
            seen_ids.add(class_id)
            options.append(
                QuizOption(
                    class_id=class_id,
                    label_ms=label_ms,
                    preview_asset=str(entry.get("preview_asset", "")).strip(),
                    category=str(entry.get("category", "general")).strip() or "general",
                )
            )

        self._entries: tuple[QuizOption, ...] = tuple(options)
        self._num_options = min(int(num_options), len(self._entries))
        self._prefer_video_previews = bool(prefer_video_previews)
        self._rng = random.Random(seed)
        self._last_target_id: str | None = None

        self._score = 0
        self._attempts = 0
        self._streak = 0
        self._best_streak = 0

    @property
    def vocabulary_size(self) -> int:
        return len(self._entries)

    @property
    def num_options(self) -> int:
        return self._num_options

    @property
    def stats(self) -> QuizStats:
        return QuizStats(
            score=self._score,
            attempts=self._attempts,
            streak=self._streak,
            best_streak=self._best_streak,
        )

    def reset(self) -> None:
        """Reset all session score, attempt, and streak counters."""
        self._score = 0
        self._attempts = 0
        self._streak = 0
        self._best_streak = 0
        self._last_target_id = None

    def _active_pool(self) -> tuple[QuizOption, ...]:
        if not self._prefer_video_previews:
            return self._entries
        video_entries = tuple(
            opt for opt in self._entries if has_real_video_preview(opt.preview_asset)
        )
        if len(video_entries) >= max(4, self._num_options):
            return video_entries
        return self._entries

    def next_question(
        self,
        mode: QuizMode | str = QuizMode.SIGN_TO_WORD,
        *,
        target_id: str | None = None,
    ) -> QuizQuestion:
        """Generate a new multiple-choice question with unique shuffled options."""
        resolved_mode = QuizMode(mode)
        pool = self._active_pool()

        if target_id is not None:
            matches = [opt for opt in self._entries if opt.class_id == target_id]
            if not matches:
                raise ValueError(f"Unknown vocabulary ID {target_id!r}.")
            target = matches[0]
        else:
            candidates = (
                [opt for opt in pool if opt.class_id != self._last_target_id]
                if len(pool) > 1 and self._last_target_id is not None
                else list(pool)
            )
            target = self._rng.choice(candidates)

        self._last_target_id = target.class_id

        distractor_source = pool if target_id is None else self._entries
        distractor_pool = [opt for opt in distractor_source if opt.class_id != target.class_id]
        # Prefer distinct Malay display labels for distractors when possible so two
        # visually equivalent variants (e.g. baik / baik_2) do not confuse learners.
        distinct_label_pool = [
            opt for opt in distractor_pool if opt.label_ms.lower() != target.label_ms.lower()
        ]
        needed_distractors = self._num_options - 1
        if len(distinct_label_pool) >= needed_distractors:
            distractors = self._rng.sample(distinct_label_pool, needed_distractors)
        else:
            distractors = self._rng.sample(distractor_pool, needed_distractors)

        options = [target, *distractors]
        self._rng.shuffle(options)

        return QuizQuestion(
            mode=resolved_mode,
            target=target,
            options=tuple(options),
        )

    def submit_answer(
        self,
        question: QuizQuestion,
        selected_id: str,
    ) -> AnswerResult:
        """Evaluate a user selection and update session statistics."""
        valid_ids = {opt.class_id for opt in question.options}
        if selected_id not in valid_ids:
            raise ValueError(
                f"Selected ID {selected_id!r} is not among question options {sorted(valid_ids)}."
            )

        is_correct = selected_id == question.correct_id
        self._attempts += 1
        if is_correct:
            self._score += 1
            self._streak += 1
            if self._streak > self._best_streak:
                self._best_streak = self._streak
        else:
            self._streak = 0

        return AnswerResult(
            question=question,
            selected_id=selected_id,
            is_correct=is_correct,
            correct_id=question.correct_id,
            correct_label_ms=question.target.label_ms,
        )

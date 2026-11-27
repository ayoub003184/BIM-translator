"""Controlled multi-sign sentence construction for the live demo.

The classifier recognizes one isolated BIM gloss at a time. This module accepts
only stable predictions, canonicalizes alternate sign forms, suppresses a held
sign, and formats the accepted gloss sequence as a basic Malay sentence.

It does not claim unrestricted continuous sign-language translation. Repeating
the same word requires a visible hand gap, reported through ``mark_gap()``.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from src.utils import config


QUESTION_IDS = frozenset({"apa", "siapa", "mana", "bila", "bagaimana", "berapa"})
VARIANT_SUFFIX = re.compile(r"_2$")
VARIANT_LABEL = re.compile(r"\s*\(varian\s+2\)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class SentenceToken:
    """One accepted classifier output in the constructed sentence."""

    class_id: str
    label_ms: str
    confidence: float


def canonical_class_id(class_id: str) -> str:
    """Map alternate dataset forms such as ``baik_2`` to ``baik``."""

    return VARIANT_SUFFIX.sub("", class_id.strip())


def canonical_label(label_ms: str) -> str:
    """Remove the UI-only alternate-form suffix from sentence text."""

    return VARIANT_LABEL.sub("", label_ms.strip())


class SentenceBuilder:
    """Accumulate stable isolated-sign predictions into a short phrase."""

    def __init__(self, max_tokens: int = config.SENTENCE_MAX_TOKENS) -> None:
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive.")
        self.max_tokens = int(max_tokens)
        self._tokens: list[SentenceToken] = []
        self._gap_since_last = True

    @property
    def tokens(self) -> tuple[SentenceToken, ...]:
        return tuple(self._tokens)

    def add_prediction(self, prediction: Any) -> bool:
        """Append one stable prediction; return True only when accepted."""

        if not bool(getattr(prediction, "is_stable", False)):
            return False
        if len(self._tokens) >= self.max_tokens:
            return False

        class_id = canonical_class_id(str(prediction.class_id))
        label_ms = canonical_label(str(prediction.label_ms))
        if not class_id or not label_ms:
            return False

        if self._tokens and self._tokens[-1].class_id == class_id and not self._gap_since_last:
            return False

        self._tokens.append(
            SentenceToken(
                class_id=class_id,
                label_ms=label_ms,
                confidence=float(prediction.confidence),
            )
        )
        self._gap_since_last = False
        return True

    def mark_gap(self) -> None:
        """Allow the same sign again after both hands leave the frame."""

        self._gap_since_last = True

    def undo(self) -> SentenceToken | None:
        if not self._tokens:
            return None
        removed = self._tokens.pop()
        self._gap_since_last = True
        return removed

    def clear(self) -> None:
        self._tokens.clear()
        self._gap_since_last = True

    def gloss_text(self) -> str:
        return " | ".join(token.label_ms for token in self._tokens)

    def sentence_text(self) -> str:
        """Return minimally formatted Malay text for subtitle/TTS output."""

        if not self._tokens:
            return ""
        words = [token.label_ms for token in self._tokens]
        # Dictionary labels are title-cased for menus. In a sentence, only the
        # first word should keep sentence-initial capitalization.
        text = " ".join([words[0], *(word.lower() for word in words[1:])]).strip()
        text = text[:1].upper() + text[1:]
        punctuation = "?" if any(token.class_id in QUESTION_IDS for token in self._tokens) else "."
        return text.rstrip(".?!") + punctuation

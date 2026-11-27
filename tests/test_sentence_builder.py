"""Tests for controlled multi-sign sentence construction."""

from types import SimpleNamespace

from src.utils.sentence_builder import SentenceBuilder, canonical_class_id


def prediction(class_id: str, label: str, *, stable: bool = True, confidence: float = 0.95):
    return SimpleNamespace(
        class_id=class_id,
        label_ms=label,
        is_stable=stable,
        confidence=confidence,
    )


def test_unstable_prediction_is_ignored() -> None:
    builder = SentenceBuilder()
    assert not builder.add_prediction(prediction("saya", "Saya", stable=False))
    assert builder.sentence_text() == ""


def test_builds_basic_statement_and_question() -> None:
    builder = SentenceBuilder()
    for class_id, label in (("saya", "Saya"), ("suka", "Suka"), ("makan", "Makan")):
        assert builder.add_prediction(prediction(class_id, label))
    assert builder.sentence_text() == "Saya suka makan."

    builder.clear()
    for class_id, label in (("awak", "Awak"), ("pergi", "Pergi"), ("mana", "Mana")):
        assert builder.add_prediction(prediction(class_id, label))
    assert builder.sentence_text() == "Awak pergi mana?"


def test_held_sign_is_suppressed_until_hand_gap() -> None:
    builder = SentenceBuilder()
    sign = prediction("tolong", "Tolong")
    assert builder.add_prediction(sign)
    assert not builder.add_prediction(sign)
    builder.mark_gap()
    assert builder.add_prediction(sign)
    assert builder.sentence_text() == "Tolong tolong."


def test_alternate_forms_are_canonicalized() -> None:
    builder = SentenceBuilder()
    assert canonical_class_id("baik_2") == "baik"
    assert builder.add_prediction(prediction("baik_2", "Baik (varian 2)"))
    assert builder.sentence_text() == "Baik."


def test_undo_clear_and_token_limit() -> None:
    builder = SentenceBuilder(max_tokens=2)
    assert builder.add_prediction(prediction("saya", "Saya"))
    assert builder.add_prediction(prediction("makan", "Makan"))
    assert not builder.add_prediction(prediction("nasi", "Nasi"))
    assert builder.undo().class_id == "makan"
    assert builder.sentence_text() == "Saya."
    builder.clear()
    assert builder.tokens == ()

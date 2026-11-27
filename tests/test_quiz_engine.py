import pytest
from src.quiz.quiz_engine import QuizEngine


SAMPLE_VOCAB = [
    {"id": "hi", "label_ms": "Hai", "preview_asset": "assets/sign_previews/hi.gif"},
    {"id": "selamat_pagi", "label_ms": "Selamat pagi", "preview_asset": "assets/sign_previews/selamat_pagi.gif"},
    {"id": "apa_khabar", "label_ms": "Apa khabar", "preview_asset": "assets/sign_previews/apa_khabar.gif"},
    {"id": "terima_kasih", "label_ms": "Terima kasih", "preview_asset": "assets/sign_previews/terima_kasih.gif"},
    {"id": "tolong", "label_ms": "Tolong", "preview_asset": "assets/sign_previews/tolong.gif"},
]


def test_loads_real_dictionary_and_generates_valid_questions():
    engine = QuizEngine(seed=42)
    for mode in ("sign_to_word", "word_to_sign"):
        q = engine.next_question(mode)
        option_ids = [opt.vocab_id for opt in q.options]
        assert len(option_ids) == 4
        assert len(set(option_ids)) == 4
        assert option_ids.count(q.prompt_id) == 1


def test_score_accuracy_streak_and_reset():
    engine = QuizEngine(SAMPLE_VOCAB, seed=1)

    q1 = engine.next_question("sign_to_word")
    r1 = engine.submit_answer(q1.prompt_id)
    assert r1.is_correct is True
    assert engine.stats.score == 1
    assert engine.stats.attempts == 1
    assert engine.stats.streak == 1
    assert engine.stats.accuracy == 100.0

    q2 = engine.next_question("word_to_sign")
    wrong_id = next(opt.vocab_id for opt in q2.options if opt.vocab_id != q2.prompt_id)
    r2 = engine.submit_answer(wrong_id)
    assert r2.is_correct is False
    assert engine.stats.score == 1
    assert engine.stats.attempts == 2
    assert engine.stats.streak == 0
    assert engine.stats.accuracy == 50.0

    engine.reset_stats()
    assert engine.stats.score == 0
    assert engine.stats.attempts == 0
    assert engine.stats.streak == 0
    assert engine.stats.accuracy == 0.0


def test_invalid_answer_and_small_vocab():
    with pytest.raises(ValueError):
        QuizEngine([])

    small_engine = QuizEngine(SAMPLE_VOCAB[:3])
    with pytest.raises(ValueError):
        small_engine.next_question("sign_to_word")

    engine = QuizEngine(SAMPLE_VOCAB, seed=7)
    engine.next_question("sign_to_word")
    with pytest.raises(ValueError):
        engine.submit_answer("not_a_real_id")
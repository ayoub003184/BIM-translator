"""Unit tests for QuizEngine (Sign-to-Word and Word-to-Sign)."""

import pytest

from src.quiz.quiz_engine import QuizEngine, QuizMode

SAMPLE_VOCAB = [
    {"id": "hi", "label_ms": "Hai", "category": "greeting", "preview_asset": "assets/sign_previews/hi.gif"},
    {"id": "terima_kasih", "label_ms": "Terima kasih", "category": "courtesy", "preview_asset": "assets/sign_previews/terima_kasih.gif"},
    {"id": "tolong", "label_ms": "Tolong", "category": "assistance", "preview_asset": "assets/sign_previews/tolong.gif"},
    {"id": "makan", "label_ms": "Makan", "category": "verb", "preview_asset": "assets/sign_previews/makan.gif"},
    {"id": "minum", "label_ms": "Minum", "category": "verb", "preview_asset": "assets/sign_previews/minum.gif"},
    {"id": "baik", "label_ms": "Baik", "category": "adjective", "preview_asset": "assets/sign_previews/baik.gif"},
    {"id": "baik_2", "label_ms": "Baik (varian 2)", "category": "adjective", "preview_asset": "assets/sign_previews/baik_2.gif"},
]


def test_empty_vocabulary_rejected():
    with pytest.raises(ValueError):
        QuizEngine([])


def test_fewer_than_four_classes_adjusts_option_count():
    engine = QuizEngine(SAMPLE_VOCAB[:3], num_options=4, seed=42)
    assert engine.num_options == 3
    q = engine.next_question(QuizMode.SIGN_TO_WORD)
    assert len(q.options) == 3
    assert len({o.class_id for o in q.options}) == 3
    assert q.target.class_id in {o.class_id for o in q.options}


@pytest.mark.parametrize("mode", [QuizMode.SIGN_TO_WORD, QuizMode.WORD_TO_SIGN])
def test_question_has_four_unique_options_and_one_correct(mode):
    engine = QuizEngine(SAMPLE_VOCAB, num_options=4, seed=123)
    seen_positions = set()
    for _ in range(25):
        q = engine.next_question(mode)
        assert q.mode == mode
        assert len(q.options) == 4
        ids = [opt.class_id for opt in q.options]
        assert len(set(ids)) == 4
        assert ids.count(q.correct_id) == 1
        seen_positions.add(ids.index(q.correct_id))
    assert len(seen_positions) >= 2  # shuffled across positions


def test_scoring_streak_accuracy_and_reset():
    engine = QuizEngine(SAMPLE_VOCAB, seed=7)
    q1 = engine.next_question(QuizMode.SIGN_TO_WORD)
    r1 = engine.submit_answer(q1, q1.correct_id)
    assert r1.is_correct is True
    assert engine.stats.score == 1
    assert engine.stats.attempts == 1
    assert engine.stats.streak == 1
    assert engine.stats.best_streak == 1
    assert engine.stats.accuracy == pytest.approx(1.0)

    q2 = engine.next_question(QuizMode.WORD_TO_SIGN)
    wrong_id = next(o.class_id for o in q2.options if o.class_id != q2.correct_id)
    r2 = engine.submit_answer(q2, wrong_id)
    assert r2.is_correct is False
    assert engine.stats.score == 1
    assert engine.stats.attempts == 2
    assert engine.stats.streak == 0
    assert engine.stats.best_streak == 1
    assert engine.stats.accuracy == pytest.approx(0.5)

    engine.reset()
    assert engine.stats.score == 0
    assert engine.stats.attempts == 0
    assert engine.stats.streak == 0
    assert engine.stats.best_streak == 0
    assert engine.stats.accuracy == 0.0


def test_submit_invalid_option_raises():
    engine = QuizEngine(SAMPLE_VOCAB, seed=1)
    q = engine.next_question()
    with pytest.raises(ValueError):
        engine.submit_answer(q, "nonexistent_id")


def test_prefer_video_previews_falls_back_cleanly_when_fewer_than_four_videos(monkeypatch):
    from src.quiz import quiz_engine as qe

    monkeypatch.setattr(qe, "has_real_video_preview", lambda asset: "hi." in asset)
    engine = QuizEngine(SAMPLE_VOCAB, num_options=4, seed=5, prefer_video_previews=True)
    q = engine.next_question(QuizMode.SIGN_TO_WORD)
    assert len(q.options) == 4

    # When >= 4 real videos exist, all sampled targets and distractors come from the video pool
    video_ids = {"hi", "terima_kasih", "tolong", "makan"}
    monkeypatch.setattr(
        qe,
        "has_real_video_preview",
        lambda asset: any(f"/{vid}." in asset for vid in video_ids),
    )
    engine2 = QuizEngine(SAMPLE_VOCAB, num_options=4, seed=9, prefer_video_previews=True)
    for _ in range(10):
        q2 = engine2.next_question(QuizMode.WORD_TO_SIGN)
        assert {o.class_id for o in q2.options} == video_ids

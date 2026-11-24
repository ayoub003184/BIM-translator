"""Tests for the model adapter. Run from the project root: python -m pytest tests"""
import numpy as np
import pytest

from src.utils import config
from src.utils.model_adapter import (DummyModelAdapter, ModelAdapter, ModelLoadError,
                                     StabilityFilter)

VOCABULARY = [
    {"id": "hi", "label_ms": "Hai"},
    {"id": "terima_kasih", "label_ms": "Terima kasih"},
]


def make_sequence():
    return np.zeros((config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float32)


def test_wrong_shape_is_rejected():
    adapter = DummyModelAdapter(VOCABULARY)
    with pytest.raises(ValueError):
        adapter.predict(np.zeros((29, config.FEATURE_DIM), dtype=np.float32))


def test_prediction_fields_come_from_vocabulary():
    prediction = DummyModelAdapter(VOCABULARY).predict(make_sequence())
    entry = VOCABULARY[prediction.class_index]
    assert prediction.class_id == entry["id"]
    assert prediction.label_ms == entry["label_ms"]
    assert 0.0 <= prediction.confidence <= 1.0


def test_dummy_becomes_stable_after_repeated_class():
    adapter = DummyModelAdapter(VOCABULARY, calls_per_class=10)
    results = [adapter.predict(make_sequence()) for _ in range(10)]
    assert len({p.class_index for p in results}) == 1   # same class throughout
    assert not results[0].is_stable                      # needs history first
    assert any(p.is_stable for p in results)


def test_stability_needs_confidence_and_agreement():
    stability = StabilityFilter(threshold=0.8, window=5, min_agree=4)
    for _ in range(3):
        assert not stability.update(1, 0.95)   # only 1-3 agreeing so far
    assert stability.update(1, 0.95)           # 4 of the last 4
    assert not stability.update(1, 0.50)       # agreement OK, confidence too low
    stability.update(2, 0.95)
    stability.update(2, 0.95)
    assert not stability.update(1, 0.95)       # class 1 now only 3 of last 5


def test_missing_model_raises_load_error():
    if config.MODEL_PATH.exists():
        pytest.skip("A real model is present.")
    with pytest.raises(ModelLoadError):
        ModelAdapter()

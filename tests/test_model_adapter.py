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


# --- Real ModelAdapter: built with Team 1's network, saved to a temporary package ---

import hashlib
import json

from src.utils.vocabulary import get_class_ids


def make_package(tmp_path, *, classes=None, feature_dim=None, sha256=None):
    """Saves a small untrained model in Team 1's format plus label map and metadata."""
    tf = pytest.importorskip("tensorflow")
    from models.bim_bilstm import build_bim_bilstm

    classes = classes or get_class_ids()
    model = build_bim_bilstm(num_classes=len(classes), lstm_units=(8,), dense_units=(8,))
    model_path = tmp_path / "bim_bilstm.keras"
    model.save(model_path)
    label_map_path = tmp_path / "label_map.json"
    label_map_path.write_text(json.dumps({"classes": classes}), encoding="utf-8")
    preprocessing = {
        "model_version": "test",
        "sequence_length": config.SEQUENCE_LENGTH,
        "feature_dim": feature_dim or config.FEATURE_DIM,
        "sha256": sha256 or hashlib.sha256(model_path.read_bytes()).hexdigest(),
    }
    preprocessing_path = tmp_path / "preprocessing.json"
    preprocessing_path.write_text(json.dumps(preprocessing), encoding="utf-8")
    return model_path, label_map_path, preprocessing_path


def test_real_adapter_predicts_in_label_map_order(tmp_path):
    adapter = ModelAdapter(*make_package(tmp_path))
    prediction = adapter.predict(make_sequence())
    assert adapter.model_version == "test"
    assert prediction.class_id == get_class_ids()[prediction.class_index]
    assert 0.0 <= prediction.confidence <= 1.0


def test_real_adapter_accepts_canonical_export_label_map(tmp_path):
    model_path, label_map_path, preprocessing_path = make_package(tmp_path)
    classes = get_class_ids()
    label_map_path.write_text(
        json.dumps({"num_classes": len(classes), "index_to_id": classes}),
        encoding="utf-8",
    )
    adapter = ModelAdapter(model_path, label_map_path, preprocessing_path)
    assert adapter.class_ids == classes


def test_real_adapter_loads_tuned_stability_settings(tmp_path):
    model_path, label_map_path, preprocessing_path = make_package(tmp_path)
    payload = json.loads(preprocessing_path.read_text(encoding="utf-8"))
    payload.update(
        {"confidence_threshold": 0.73, "stability_window": 6, "stability_min_agree": 5}
    )
    preprocessing_path.write_text(json.dumps(payload), encoding="utf-8")
    adapter = ModelAdapter(model_path, label_map_path, preprocessing_path)
    assert adapter.stability.threshold == pytest.approx(0.73)
    assert adapter.stability.recent.maxlen == 6
    assert adapter.stability.min_agree == 5


def test_real_adapter_rejects_wrong_feature_dim(tmp_path):
    with pytest.raises(ModelLoadError):
        ModelAdapter(*make_package(tmp_path, feature_dim=258))


def test_real_adapter_rejects_unknown_class_id(tmp_path):
    classes = get_class_ids()[:-1] + ["not_in_dictionary"]
    with pytest.raises(ModelLoadError):
        ModelAdapter(*make_package(tmp_path, classes=classes))


def test_real_adapter_rejects_changed_model_file(tmp_path):
    with pytest.raises(ModelLoadError):
        ModelAdapter(*make_package(tmp_path, sha256="0" * 64))

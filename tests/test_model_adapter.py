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
    if (config.MODEL_DIR / "package_manifest.json").exists():
        pytest.skip("A real model is present.")
    with pytest.raises(ModelLoadError):
        ModelAdapter()


# --- Real ModelAdapter: uses Team 1's package format (models/export_package.py) ---

import json

import numpy as np

from src.utils.vocabulary import get_class_ids


def export_test_package(tmp_path, **kwargs):
    """Exports a small untrained model with Team 1's exporter into tmp_path."""
    pytest.importorskip("tensorflow")
    export = pytest.importorskip("models.export_package")
    from models.bim_bilstm import build_bim_bilstm

    model = build_bim_bilstm(lstm_units=(8,), dense_units=(8,))
    export.export_model_package(model, tmp_path, model_version="test", **kwargs)
    return tmp_path


def test_real_adapter_predicts_in_label_map_order(tmp_path):
    adapter = ModelAdapter(export_test_package(tmp_path))
    prediction = adapter.predict(make_sequence())
    assert adapter.model_version == "test"
    assert prediction.class_id == get_class_ids()[prediction.class_index]
    assert 0.0 <= prediction.confidence <= 1.0


def test_real_adapter_matches_team1_inference_demo(tmp_path):
    """Same input -> same label and confidence as Team 1's own inference example."""
    demo = pytest.importorskip("models.inference_demo")
    export = pytest.importorskip("models.export_package")
    package_dir = export_test_package(tmp_path)
    adapter = ModelAdapter(package_dir)
    model, label_map, preprocessing, _ = export.load_model_package(package_dir)

    sequence = np.random.default_rng(0).standard_normal(
        (config.SEQUENCE_LENGTH, config.FEATURE_DIM)).astype(np.float32)
    ours = adapter.predict(sequence)
    theirs = demo.predict_single_sequence(sequence, model, label_map, preprocessing)
    assert ours.class_id == theirs["class_id"]
    assert ours.confidence == pytest.approx(theirs["confidence"], abs=1e-5)


def test_real_adapter_applies_team1_normalization(tmp_path):
    export = pytest.importorskip("models.export_package")
    mean = np.full(config.FEATURE_DIM, 0.5, dtype=np.float32)
    std = np.full(config.FEATURE_DIM, 2.0, dtype=np.float32)
    preprocessing = export.build_preprocessing_payload(
        normalization="zscore", normalization_params={"mean": mean, "std": std})
    adapter = ModelAdapter(export_test_package(tmp_path, preprocessing_config=preprocessing))
    assert adapter.preprocessing["normalization"] == "zscore"
    adapter.predict(make_sequence())  # runs through Team 1's apply_preprocessing


def test_real_adapter_rejects_changed_model_file(tmp_path):
    package_dir = export_test_package(tmp_path)
    with (package_dir / "bim_bilstm.keras").open("ab") as file:
        file.write(b"tampered")
    with pytest.raises(ModelLoadError):
        ModelAdapter(package_dir)


def test_real_adapter_rejects_reordered_label_map(tmp_path):
    package_dir = export_test_package(tmp_path)
    manifest_path = package_dir / "package_manifest.json"
    label_map_path = package_dir / "label_map.json"
    label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
    label_map["index_to_id"].reverse()
    label_map_path.write_text(json.dumps(label_map), encoding="utf-8")
    export = pytest.importorskip("models.export_package")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["label_map"]["sha256"] = export.compute_file_sha256(label_map_path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ModelLoadError):
        ModelAdapter(package_dir)

"""Model adapter: the only place the app talks to the model.

Translation and practice both call predict(); neither loads the model itself.
Invalid packages disable recognition. DummyModelAdapter is for explicit tests only.
"""
import hashlib
import json
import random
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from models.export_package import apply_preprocessing, validate_preprocessing_contract
from src.utils import config


@dataclass(frozen=True)
class Prediction:
    """The prediction record every screen uses (see PROJECT_CONTEXT, Prediction contract)."""
    class_id: str        # vocabulary ID, e.g. "terima_kasih"
    class_index: int     # position in the label map
    label_ms: str        # Malay display label, e.g. "Terima kasih"
    confidence: float    # probability of the top class, 0.0-1.0
    timestamp: float     # time.time() when the prediction was made
    is_stable: bool      # passed the confidence and stability checks


class ModelLoadError(Exception):
    """Raised when the model, label map or metadata cannot be loaded."""


class StabilityFilter:
    """Accept a class only if it is confident and wins most recent predictions.

    Rule from config: confidence >= CONFIDENCE_THRESHOLD and the same class in at
    least STABILITY_MIN_AGREE of the last STABILITY_WINDOW predictions.
    """

    def __init__(self,
                 threshold: float = config.CONFIDENCE_THRESHOLD,
                 window: int = config.STABILITY_WINDOW,
                 min_agree: int = config.STABILITY_MIN_AGREE):
        self.threshold = threshold
        self.min_agree = min_agree
        self.recent = deque(maxlen=window)

    def update(self, class_index: int, confidence: float) -> bool:
        self.recent.append(class_index if confidence >= self.threshold else None)
        agree = sum(1 for index in self.recent if index == class_index)
        return confidence >= self.threshold and agree >= self.min_agree

    def reset(self) -> None:
        self.recent.clear()


def check_sequence_shape(sequence: np.ndarray) -> None:
    """The model only accepts (SEQUENCE_LENGTH, FEATURE_DIM); anything else is a bug upstream."""
    expected = (config.SEQUENCE_LENGTH, config.FEATURE_DIM)
    if sequence.shape != expected:
        raise ValueError(f"Expected sequence shape {expected}, got {sequence.shape}")


class DummyModelAdapter:
    """Same interface as ModelAdapter, but returns fake predictions.

    It stays on one random class for a few calls with high confidence, then
    switches, so stable subtitles and TTS can be seen while building the UI.
    """

    def __init__(self, vocabulary: list[dict], calls_per_class: int = 8,
                 seed: int = config.RANDOM_SEED):
        if not vocabulary:
            raise ModelLoadError("Vocabulary is empty.")
        self.vocabulary = vocabulary
        self.calls_per_class = calls_per_class
        self.random = random.Random(seed)
        self.stability = StabilityFilter()
        self._current_index = 0
        self._calls_left = 0

    def predict(self, sequence: np.ndarray) -> Prediction:
        check_sequence_shape(sequence)
        if self._calls_left == 0:
            self._current_index = self.random.randrange(len(self.vocabulary))
            self._calls_left = self.calls_per_class
        self._calls_left -= 1

        confidence = self.random.uniform(0.70, 0.99)
        entry = self.vocabulary[self._current_index]
        return Prediction(
            class_id=entry["id"],
            class_index=self._current_index,
            label_ms=entry["label_ms"],
            confidence=confidence,
            timestamp=time.time(),
            is_stable=self.stability.update(self._current_index, confidence),
        )

    def reset(self) -> None:
        """Call when the camera restarts, so old predictions don't count."""
        self.stability.reset()
        self._calls_left = 0


class UnavailableModelAdapter:
    """Fail closed: never turn a missing or invalid model into fake recognition."""
    model_version = "Unavailable"

    def __init__(self, reason: str):
        self.reason = reason

    def predict(self, sequence: np.ndarray) -> Prediction:
        raise ModelLoadError(self.reason)

    predict_completed = predict

    def reset(self) -> None:
        pass


class ModelAdapter:
    """Loads Team 1's model package and turns one sequence into a Prediction.

    Package (ALIGNMENT #18, in config.MODEL_DIR):
      - bim_bilstm.keras     the trained model
      - label_map.json       {"classes": [vocabulary IDs in model output order]}
      - preprocessing.json   model_version, sequence_length, feature_dim, ... , sha256
    Any mismatch raises ModelLoadError, so the app falls back with a visible message
    instead of predicting with the wrong settings.
    """

    def __init__(self, model_path=config.MODEL_PATH,
                 label_map_path=config.LABEL_MAP_PATH,
                 preprocessing_path=config.PREPROCESSING_PATH):
        paths = (Path(model_path), Path(label_map_path), Path(preprocessing_path))
        missing = [path.name for path in paths if not path.exists()]
        if missing:
            raise ModelLoadError(f"Model files not found: {', '.join(missing)}")
        model_path, label_map_path, preprocessing_path = paths

        self.metadata = _read_json(preprocessing_path)
        self._check_metadata(model_path)
        manifest_path = model_path.parent / "package_manifest.json"
        manifest_version = None
        if manifest_path.is_file():
            manifest = _read_json(manifest_path)
            manifest_version = manifest.get("package_version")
            for key, path in zip(("model", "label_map", "preprocessing"), paths):
                record = manifest.get("files", {}).get(key, {})
                if record.get("filename") != path.name or record.get("sha256") != _sha256(path):
                    raise ModelLoadError(f"Package checksum mismatch: {path.name}.")
        self.model_version = str(
            self.metadata.get("model_version") or manifest_version or "v1.0"
        )
        self.class_ids, self.labels_ms = _read_label_map(label_map_path)
        self.model = _load_keras_model(model_path)
        self._check_model_shape()
        self._fast_infer = _build_fast_infer(self.model)
        settings = dict(self.metadata.get("inference_defaults", {}))
        settings.update({key: self.metadata[key] for key in
                         ("confidence_threshold", "stability_window", "stability_min_agree")
                         if key in self.metadata})
        self.stability = StabilityFilter(
            threshold=float(
                settings.get("confidence_threshold", config.CONFIDENCE_THRESHOLD)
            ),
            window=int(settings.get("stability_window", config.STABILITY_WINDOW)),
            min_agree=int(
                settings.get("stability_min_agree", config.STABILITY_MIN_AGREE)
            ),
        )

    def _check_metadata(self, model_path: Path) -> None:
        try:
            validate_preprocessing_contract(self.metadata, require=True)
        except ValueError as exc:
            raise ModelLoadError(str(exc)) from exc
        for key, expected in (("sequence_length", config.SEQUENCE_LENGTH),
                              ("feature_dim", config.FEATURE_DIM)):
            if self.metadata.get(key) != expected:
                raise ModelLoadError(
                    f"Model expects {key}={self.metadata.get(key)}, but config has {expected}.")
        expected_sha = self.metadata.get("sha256")
        if expected_sha and _sha256(model_path) != expected_sha:
            raise ModelLoadError("Model file checksum does not match preprocessing.json.")

    def _check_model_shape(self) -> None:
        expected_in = (None, config.SEQUENCE_LENGTH, config.FEATURE_DIM)
        expected_out = (None, len(self.class_ids))
        if tuple(self.model.input_shape) != expected_in:
            raise ModelLoadError(f"Model input {self.model.input_shape}, expected {expected_in}.")
        if tuple(self.model.output_shape) != expected_out:
            raise ModelLoadError(
                f"Model output {self.model.output_shape}, expected {expected_out} "
                "(one per class in label_map.json).")

    def predict_completed(self, sequence: np.ndarray) -> Prediction:
        """One complete gesture: use calibrated clip confidence, not repeated votes."""
        prediction = self.predict(sequence)
        self.reset()
        return replace(prediction, is_stable=prediction.confidence >= self.stability.threshold)

    def predict(self, sequence: np.ndarray) -> Prediction:
        check_sequence_shape(sequence)
        batch = apply_preprocessing(
            sequence,
            self.metadata,
            allow_single_sample=True,
        )
        probabilities = np.asarray(self._fast_infer(batch))[0]
        class_index = int(np.argmax(probabilities))
        confidence = float(probabilities[class_index])
        return Prediction(
            class_id=self.class_ids[class_index],
            class_index=class_index,
            label_ms=self.labels_ms[class_index],
            confidence=confidence,
            timestamp=time.time(),
            is_stable=self.stability.update(class_index, confidence),
        )

    def reset(self) -> None:
        self.stability.reset()


def _read_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadError(f"Cannot read {path.name}: {exc}") from exc


def _read_label_map(path: Path) -> tuple[list[str], list[str]]:
    """Class IDs in model output order, plus their Malay labels from the dictionary."""
    payload = _read_json(path)
    # ``index_to_id`` is the canonical trainer/export format. ``classes`` is
    # retained for compatibility with early Team 1 model packages.
    classes = payload.get("index_to_id", payload.get("classes"))
    if not isinstance(classes, list) or not classes:
        raise ModelLoadError(
            "label_map.json needs a non-empty 'index_to_id' (or legacy 'classes') list."
        )
    if len(set(classes)) != len(classes):
        raise ModelLoadError("label_map.json contains duplicate class IDs.")
    try:
        from src.utils.vocabulary import load_vocabulary
        labels = {entry["id"]: entry["label_ms"] for entry in load_vocabulary()}
    except Exception as exc:
        raise ModelLoadError(f"Cannot load the vocabulary: {exc}") from exc
    unknown = [class_id for class_id in classes if class_id not in labels]
    if unknown:
        raise ModelLoadError(f"label_map.json has IDs not in the dictionary: {unknown}")
    return list(classes), [labels[class_id] for class_id in classes]


def _load_keras_model(path: Path):
    try:
        from tensorflow import keras
        return keras.models.load_model(path, compile=False)
    except Exception as exc:
        raise ModelLoadError(f"Cannot load {path.name}: {exc}") from exc


def _build_fast_infer(model):
    """Compile forward inference with tf.function (~4 ms vs ~300 ms eager on CPU)."""
    try:
        import tensorflow as tf

        @tf.function(reduce_retracing=True)
        def _infer(batch):
            return model(batch, training=False)

        return _infer
    except Exception:
        return lambda batch: model(batch, training=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

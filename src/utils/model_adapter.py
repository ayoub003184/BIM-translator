"""Model adapter: the only place the app talks to the model.

Translation and practice both call predict(); neither loads the model itself.
If Team 1's model package is missing or invalid, the app uses DummyModelAdapter,
which has the same interface and returns fake predictions.
"""
import random
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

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
        self.recent.append(class_index)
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


class ModelAdapter:
    """Loads Team 1's exported model package and turns one sequence into a Prediction.

    Uses Team 1's own loader and preprocessing (models/export_package.py), so the
    app checks the package and normalizes input exactly as in training.
    Any problem raises ModelLoadError, so the app falls back with a visible message.
    """

    def __init__(self, package_dir=config.MODEL_DIR):
        package_dir = Path(package_dir)
        manifest = package_dir / "package_manifest.json"
        if not manifest.exists():
            raise ModelLoadError(f"Model package not found in {package_dir.name}/")
        try:
            from models.export_package import apply_preprocessing, load_model_package
            model, label_map, preprocessing, manifest_data = load_model_package(
                package_dir, dictionary_path=config.DICTIONARY_PATH)
        except Exception as exc:
            raise ModelLoadError(f"Cannot load the model package: {exc}") from exc

        for key, expected in (("sequence_length", config.SEQUENCE_LENGTH),
                              ("feature_dim", config.FEATURE_DIM)):
            if int(preprocessing.get(key, -1)) != expected:
                raise ModelLoadError(
                    f"Model expects {key}={preprocessing.get(key)}, but config has {expected}.")

        self.model = model
        self.preprocessing = preprocessing
        self._apply_preprocessing = apply_preprocessing
        self.class_ids = list(label_map["index_to_id"])
        self.labels_ms = list(label_map["index_to_label_ms"])
        self.model_version = str(manifest_data.get("package_version", "unknown"))
        self.stability = StabilityFilter()

    def predict(self, sequence: np.ndarray) -> Prediction:
        check_sequence_shape(sequence)
        # Team 1's preprocessing: validates, adds the batch axis, applies normalization.
        batch = self._apply_preprocessing(sequence.astype(np.float32, copy=False),
                                          self.preprocessing, allow_single_sample=True)
        probabilities = np.asarray(self.model(batch, training=False))[0]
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

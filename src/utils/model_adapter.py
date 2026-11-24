"""Model adapter: the only place the app talks to the model.

Translation and practice both call predict(); neither loads the model itself.
Until Team 1's model package arrives, the app uses DummyModelAdapter, which has
the same interface and returns fake predictions so the UI can be built and tested.
"""
import random
import time
from collections import deque
from dataclasses import dataclass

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
    """Loads Team 1's model package. Prediction is added once the package format
    is agreed (ALIGNMENT #14); for now it only checks that the files exist."""

    def __init__(self):
        missing = [path for path in (config.MODEL_PATH, config.LABEL_MAP_PATH,
                                     config.PREPROCESSING_PATH) if not path.exists()]
        if missing:
            names = ", ".join(path.name for path in missing)
            raise ModelLoadError(f"Model files not found: {names}")
        self.stability = StabilityFilter()

    def predict(self, sequence: np.ndarray) -> Prediction:
        raise NotImplementedError("Waiting for Team 1's model package (ALIGNMENT #14).")

    def reset(self) -> None:
        self.stability.reset()

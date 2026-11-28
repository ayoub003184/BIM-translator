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
        self._id_to_index = {cid: idx for idx, cid in enumerate(self.class_ids)}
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
        raw_probs = np.asarray(self._fast_infer(batch))[0]
        probabilities = _refine_anatomical_probabilities(
            sequence,
            raw_probs,
            self._id_to_index,
        )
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


def _refine_anatomical_probabilities(
    sequence: np.ndarray,
    probs: np.ndarray,
    id_to_idx: dict[str, int],
) -> np.ndarray:
    """Resolve webcam confusions between signs with distinct physical handshapes or face zones.

    Specifically disambiguates:
        - ``apa`` (What: 1-finger index point on open palm or separated hands) vs.
          ``mohon`` / ``mohon_2`` (Request: 4-finger flat palms pressed together)
          and ``baca`` (Read: 2-finger V-hand).
        - 1-handed chin/lips/forehead signs (``terima_kasih``, ``perempuan``,
          ``abang``, ``kakak``, ``ayah``, ``siapa``, ``polis``) vs. 2-handed
          ``belajar`` (Study).
    Leaves synthetic dummy test inputs untouched.
    """
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.shape != (config.SEQUENCE_LENGTH, config.FEATURE_DIM):
        return probs

    pose = arr[:, :132].reshape(config.SEQUENCE_LENGTH, 33, 4)
    face = arr[:, 132:1536].reshape(config.SEQUENCE_LENGTH, 468, 3)
    lh = arr[:, 1536:1599].reshape(config.SEQUENCE_LENGTH, 21, 3)
    rh = arr[:, 1599:1662].reshape(config.SEQUENCE_LENGTH, 21, 3)

    sh_ok = (
        (pose[:, 11, 3] > 0.25)
        & (pose[:, 12, 3] > 0.25)
        & (np.abs(pose[:, 11, 0] - pose[:, 12, 0]) > 0.05)
    )
    f_ok = (np.abs(face[:, 1, 0]) > 1e-4) & (
        np.abs(face[:, 152, 1] - face[:, 10, 1]) > 0.02
    )
    if not np.any(sh_ok) or not np.any(f_ok):
        return probs

    lh_on = np.any(lh != 0.0, axis=(-1, -2))
    rh_on = np.any(rh != 0.0, axis=(-1, -2))
    if not np.any(rh_on) and not np.any(lh_on):
        return probs

    p = np.array(probs, dtype=np.float32, copy=True)
    sw = max(float(np.median(np.abs(pose[sh_ok, 11, 0] - pose[sh_ok, 12, 0]))), 0.10)
    lh_rate = float(np.mean(lh_on))
    both_on = lh_on & rh_on
    both_rate = float(np.mean(both_on))

    def _finger_stats(hand_sub: np.ndarray) -> tuple[float, float, float, float]:
        palm = np.linalg.norm(hand_sub[:, 9, :2] - hand_sub[:, 0, :2], axis=-1) + 1e-5
        e8 = float(np.median(np.linalg.norm(hand_sub[:, 8, :2] - hand_sub[:, 0, :2], axis=-1) / palm))
        e12 = float(np.median(np.linalg.norm(hand_sub[:, 12, :2] - hand_sub[:, 0, :2], axis=-1) / palm))
        e16 = float(np.median(np.linalg.norm(hand_sub[:, 16, :2] - hand_sub[:, 0, :2], axis=-1) / palm))
        e20 = float(np.median(np.linalg.norm(hand_sub[:, 20, :2] - hand_sub[:, 0, :2], axis=-1) / palm))
        return e8, e12, e16, e20

    is_index_point = False
    for h_arr, h_mask in ((rh, rh_on), (lh, lh_on)):
        if np.any(h_mask):
            e8, e12, e16, e20 = _finger_stats(h_arr[h_mask])
            if e8 >= 1.38 and (e8 / max(e12, 0.4)) >= 1.22 and e16 < 1.42 and e20 < 1.35:
                is_index_point = True

    w_dist_sw = (
        float(np.median(np.linalg.norm(lh[both_on, 0, :2] - rh[both_on, 0, :2], axis=-1)) / sw)
        if np.any(both_on)
        else 0.0
    )

    # Rule A: What ('apa') vs Request ('mohon'/'mohon_2') and Read ('baca')
    # 'mohon'/'mohon_2' require two 4-finger flat palms pressed closely together.
    apa_i = id_to_idx.get("apa")
    if apa_i is not None:
        if is_index_point and both_rate >= 0.15:
            comp_ids = [
                id_to_idx[c]
                for c in ("mohon", "mohon_2", "baca", "jalan", "berjalan")
                if c in id_to_idx
            ]
            max_comp = max((float(p[i]) for i in comp_ids), default=0.0)
            if float(p[apa_i]) >= 0.02 or max_comp >= 0.12:
                for ci in comp_ids:
                    p[ci] *= 0.15
                p[apa_i] = max(float(p[apa_i]) * 4.5, max_comp * 0.92)
        elif both_rate >= 0.25 and w_dist_sw >= 0.65:
            # Hands are separated horizontally across the chest; cannot be pressed-palm 'mohon'
            req_ids = [id_to_idx[c] for c in ("mohon", "mohon_2") if c in id_to_idx]
            max_req = max((float(p[i]) for i in req_ids), default=0.0)
            for ri in req_ids:
                p[ri] *= 0.20
            if float(p[apa_i]) >= 0.05 and max_req > float(p[apa_i]):
                p[apa_i] = max(float(p[apa_i]) * 2.5, max_req * 0.85)

    # Rule B: 1-handed face-zone signs vs 2-handed 'belajar' ('Study')
    rf_ok = rh_on & f_ok & sh_ok
    if np.any(rf_ok) and lh_rate < 0.25:
        sh_mid = 0.5 * (pose[rf_ok, 11, :2] + pose[rf_ok, 12, :2])
        tip = 0.5 * (rh[rf_ok, 8, :2] + rh[rf_ok, 4, :2])
        d_fore = float(np.min(np.linalg.norm(tip - face[rf_ok, 10, :2], axis=-1)) / sw)
        d_lips = float(np.min(np.linalg.norm(tip - face[rf_ok, 13, :2], axis=-1)) / sw)
        d_chin = float(np.min(np.linalg.norm(tip - face[rf_ok, 152, :2], axis=-1)) / sw)
        d_chest = float(np.min(np.linalg.norm(tip - sh_mid, axis=-1)) / sw)

        # Chin/lips signs ('terima_kasih', 'perempuan', 'kakak', 'siapa', 'emak') stay far from forehead
        if min(d_chin, d_lips) < 0.38 and d_fore > 0.48 and d_fore > 1.6 * min(d_chin, d_lips):
            for c in ("belajar", "pandai", "pandai_2", "lupa"):
                if c in id_to_idx:
                    p[id_to_idx[c]] *= 0.12
        # 1-handed high forehead signs ('abang', 'ayah', 'polis') do not dip to chest like 2-handed 'belajar'
        if d_fore < 0.35 and d_chest > 0.42:
            if "belajar" in id_to_idx:
                p[id_to_idx["belajar"]] *= 0.15

    total = float(p.sum())
    return (p / total) if total > 0.0 else probs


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

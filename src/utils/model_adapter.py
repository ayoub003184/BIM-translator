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
    margin: float = 1.0  # top-1 minus top-2 probability; low margins are ambiguous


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


_REMOVED_MODEL_CLASSES: frozenset[str] = frozenset({"panas_2"})
_GEOMETRIC_EXTRA_CLASSES: dict[str, str] = {
    "saya_sayang_awak": "Saya sayang awak",
}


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
        self._extra_labels = _load_extra_geometric_labels()
        self._extra_indices = {
            cid: self._id_to_index.get(cid, len(self.class_ids) + offset)
            for offset, cid in enumerate(self._extra_labels)
        }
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
        self.minimum_margin = float(self.metadata.get("minimum_class_margin", config.MINIMUM_CLASS_MARGIN))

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
        return replace(
            prediction,
            is_stable=(prediction.confidence >= self.stability.threshold
                       and prediction.margin >= self.minimum_margin),
        )

    def predict(self, sequence: np.ndarray) -> Prediction:
        check_sequence_shape(sequence)
        if "saya_sayang_awak" in self._extra_labels:
            ily_conf = _detect_i_love_you_confidence(sequence)
            if ily_conf >= 0.70:
                ily_idx = self._extra_indices["saya_sayang_awak"]
                return Prediction(
                    class_id="saya_sayang_awak",
                    class_index=ily_idx,
                    label_ms=self._extra_labels["saya_sayang_awak"],
                    confidence=ily_conf,
                    timestamp=time.time(),
                    is_stable=self.stability.update(ily_idx, ily_conf),
                )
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
        top_two = np.partition(probabilities, -2)[-2:]
        margin = float(top_two[-1] - top_two[-2])
        return Prediction(
            class_id=self.class_ids[class_index],
            class_index=class_index,
            label_ms=self.labels_ms[class_index],
            confidence=confidence,
            timestamp=time.time(),
            is_stable=self.stability.update(class_index, confidence),
            margin=margin,
        )

    def reset(self) -> None:
        self.stability.reset()


def _detect_i_love_you_confidence(sequence: np.ndarray) -> float:
    """Detect the BIM/ASL 'I Love You' (ILY / Spiderman) handshape from MediaPipe hands.

    Requires thumb, index, and pinky fingers extended with middle and ring fingers
    curled into the palm across sustained active frames of either (or both) hands.
    Returns a calibrated confidence in [0.80, 0.96] when detected, else 0.0.
    """
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.shape != (config.SEQUENCE_LENGTH, config.FEATURE_DIM):
        return 0.0

    pose = arr[:, :132].reshape(config.SEQUENCE_LENGTH, 33, 4)
    face = arr[:, 132:1536].reshape(config.SEQUENCE_LENGTH, 468, 3)
    lh = arr[:, 1536:1599].reshape(config.SEQUENCE_LENGTH, 21, 3)
    rh = arr[:, 1599:1662].reshape(config.SEQUENCE_LENGTH, 21, 3)

    sh_ok = (
        (pose[:, 11, 3] > 0.20)
        & (pose[:, 12, 3] > 0.20)
        & (np.abs(pose[:, 11, 0] - pose[:, 12, 0]) > 0.04)
    )
    f_ok = (np.abs(face[:, 1, 0]) > 1e-4) & (
        np.abs(face[:, 152, 1] - face[:, 10, 1]) > 0.02
    )
    if not np.any(sh_ok) and not np.any(f_ok):
        return 0.0

    best_rate = 0.0
    for hand in (rh, lh):
        h_on = np.any(hand != 0.0, axis=(-1, -2))
        n_active = int(np.sum(h_on))
        if n_active < 6:
            continue
        sub = hand[h_on]
        palm = np.linalg.norm(sub[:, 9, :2] - sub[:, 0, :2], axis=-1)
        valid_palm = palm > 0.015
        if int(np.sum(valid_palm)) < 6:
            continue
        sub = sub[valid_palm]
        palm = palm[valid_palm]

        e4 = np.linalg.norm(sub[:, 4, :2] - sub[:, 0, :2], axis=-1) / palm
        e8 = np.linalg.norm(sub[:, 8, :2] - sub[:, 0, :2], axis=-1) / palm
        e12 = np.linalg.norm(sub[:, 12, :2] - sub[:, 0, :2], axis=-1) / palm
        e16 = np.linalg.norm(sub[:, 16, :2] - sub[:, 0, :2], axis=-1) / palm
        e20 = np.linalg.norm(sub[:, 20, :2] - sub[:, 0, :2], axis=-1) / palm

        pip8 = np.linalg.norm(sub[:, 6, :2] - sub[:, 0, :2], axis=-1) / palm
        pip20 = np.linalg.norm(sub[:, 18, :2] - sub[:, 0, :2], axis=-1) / palm
        thumb_to_idx_mcp = np.linalg.norm(sub[:, 4, :2] - sub[:, 5, :2], axis=-1) / palm
        thumb_to_pinky_mcp = np.linalg.norm(sub[:, 4, :2] - sub[:, 17, :2], axis=-1) / palm

        ily_frames = (
            (e8 >= 1.48)
            & (e8 > pip8 * 1.12)
            & (e20 >= 1.32)
            & (e20 > pip20 * 1.08)
            & (e12 <= 1.32)
            & (e12 < e8 * 0.78)
            & (e16 <= 1.28)
            & (e16 < e20 * 0.85)
            & (e4 >= 1.02)
            & (thumb_to_pinky_mcp >= 0.78)
            & (thumb_to_idx_mcp >= 0.35)
        )
        ily_count = int(np.sum(ily_frames))
        ily_rate = ily_count / float(len(sub))
        if ily_count >= 6 and ily_rate >= 0.42:
            best_rate = max(best_rate, ily_rate)

    if best_rate > 0.0:
        return float(min(0.96, 0.78 + 0.20 * best_rate))
    return 0.0


def _mask_removed_classes(probs: np.ndarray, id_to_idx: dict[str, int]) -> np.ndarray:
    """Zero out deprecated/removed model classes (e.g. ``panas_2``) and renormalize."""
    removed_indices = [
        id_to_idx[cid] for cid in _REMOVED_MODEL_CLASSES if cid in id_to_idx
    ]
    if not removed_indices:
        return probs
    p = np.array(probs, dtype=np.float32, copy=True)
    for idx in removed_indices:
        p[idx] = 0.0
    total = float(p.sum())
    return (p / total) if total > 0.0 else p


def _refine_anatomical_probabilities(
    sequence: np.ndarray,
    probs: np.ndarray,
    id_to_idx: dict[str, int],
) -> np.ndarray:
    """Resolve webcam confusions between signs with distinct physical handshapes or face zones.

    Specifically disambiguates:
        - Removed classes (``panas_2``) are always masked out.
        - ``apa`` (What: 1-finger index point on open palm or separated hands) vs.
          ``mohon`` / ``mohon_2`` (Request: 4-finger flat palms pressed together)
          and ``baca`` (Read: 2-finger V-hand).
        - 1-handed chin/lips/forehead signs (``terima_kasih``, ``perempuan``,
          ``abang``, ``kakak``, ``ayah``, ``siapa``, ``polis``) vs. 2-handed
          ``belajar`` (Study).
        - ``waalaikumussalam`` (1-handed 3-finger "W" at forehead/temple with
          thumb tucked and pinky curled) vs. ``datuk`` / ``pandai_2`` / ``assalamualaikum``.
        - ``sejuk`` (Cold: two closed fists shivering symmetrically near
          shoulders/upper chest) vs. ``berlari`` / ``kereta`` / ``boleh``.
    Leaves synthetic dummy test inputs untouched (except masking removed classes).
    """
    base_probs = _mask_removed_classes(probs, id_to_idx)
    arr = np.asarray(sequence, dtype=np.float32)
    if arr.shape != (config.SEQUENCE_LENGTH, config.FEATURE_DIM):
        return base_probs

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
        return base_probs

    lh_on = np.any(lh != 0.0, axis=(-1, -2))
    rh_on = np.any(rh != 0.0, axis=(-1, -2))
    if not np.any(rh_on) and not np.any(lh_on):
        return base_probs

    p = np.array(base_probs, dtype=np.float32, copy=True)
    sw = max(float(np.median(np.abs(pose[sh_ok, 11, 0] - pose[sh_ok, 12, 0]))), 0.10)
    sh_y = float(np.median(0.5 * (pose[sh_ok, 11, 1] + pose[sh_ok, 12, 1])))
    lh_rate = float(np.mean(lh_on))
    rh_rate = float(np.mean(rh_on))
    both_on = lh_on & rh_on
    both_rate = float(np.mean(both_on))

    def _finger_stats(hand_sub: np.ndarray) -> tuple[float, float, float, float]:
        palm = np.linalg.norm(hand_sub[:, 9, :2] - hand_sub[:, 0, :2], axis=-1) + 1e-5
        e8 = float(np.median(np.linalg.norm(hand_sub[:, 8, :2] - hand_sub[:, 0, :2], axis=-1) / palm))
        e12 = float(np.median(np.linalg.norm(hand_sub[:, 12, :2] - hand_sub[:, 0, :2], axis=-1) / palm))
        e16 = float(np.median(np.linalg.norm(hand_sub[:, 16, :2] - hand_sub[:, 0, :2], axis=-1) / palm))
        e20 = float(np.median(np.linalg.norm(hand_sub[:, 20, :2] - hand_sub[:, 0, :2], axis=-1) / palm))
        return e8, e12, e16, e20

    def _is_index_point_hand(hand_sub: np.ndarray) -> bool:
        e8, e12, e16, e20 = _finger_stats(hand_sub)
        if e8 >= 1.38 and (e8 / max(e12, 0.4)) >= 1.22 and e16 < 1.42 and e20 < 1.35:
            return True
        # Also catch per-frame index points when entry/exit frames briefly open the hand
        if len(hand_sub) >= 4:
            palm = np.linalg.norm(hand_sub[:, 9, :2] - hand_sub[:, 0, :2], axis=-1) + 1e-5
            f8 = np.linalg.norm(hand_sub[:, 8, :2] - hand_sub[:, 0, :2], axis=-1) / palm
            f12 = np.linalg.norm(hand_sub[:, 12, :2] - hand_sub[:, 0, :2], axis=-1) / palm
            f16 = np.linalg.norm(hand_sub[:, 16, :2] - hand_sub[:, 0, :2], axis=-1) / palm
            f20 = np.linalg.norm(hand_sub[:, 20, :2] - hand_sub[:, 0, :2], axis=-1) / palm
            idx_frames = (
                (f8 >= 1.40)
                & ((f8 / np.maximum(f12, 0.4)) >= 1.22)
                & (f16 < 1.42)
                & (f20 < 1.35)
            )
            if int(np.sum(idx_frames)) >= 4 and float(np.mean(idx_frames)) >= 0.28:
                return True
        return False

    def _is_open_flat_palm(hand_sub: np.ndarray) -> bool:
        e8, e12, e16, e20 = _finger_stats(hand_sub)
        return e8 >= 1.50 and e12 >= 1.55 and e16 >= 1.48 and e20 >= 1.30

    rh_is_index = bool(np.any(rh_on)) and _is_index_point_hand(rh[rh_on])
    lh_is_index = bool(np.any(lh_on)) and _is_index_point_hand(lh[lh_on])
    rh_is_open = bool(np.any(rh_on)) and _is_open_flat_palm(rh[rh_on])
    lh_is_open = bool(np.any(lh_on)) and _is_open_flat_palm(lh[lh_on])
    is_index_point = rh_is_index or lh_is_index
    both_index_points = rh_is_index and lh_is_index
    index_on_open_palm = (rh_is_index and lh_is_open) or (lh_is_index and rh_is_open)

    # Pose-level two-hand evidence: catches overlapping hands (e.g. 'apa' index on palm)
    # even when MediaPipe's hand tracker drops the second hand or only flashes it briefly.
    pose_both_wrists_up = bool(
        np.mean(
            sh_ok
            & (pose[:, 15, 3] > 0.30)
            & (pose[:, 16, 3] > 0.30)
            & (pose[:, 15, 1] <= sh_y + 1.30 * sw)
            & (pose[:, 16, 1] <= sh_y + 1.30 * sw)
        )
        >= 0.25
    )
    has_two_hand_evidence = (
        (both_rate > 0.0)
        or (np.any(lh_on) and np.any(rh_on))
        or pose_both_wrists_up
    )

    # Check whether the index-pointing hand is in chest/signing space (not touching chin/forehead)
    index_hand_in_chest_zone = False
    for h_arr, h_mask, is_idx in ((rh, rh_on, rh_is_index), (lh, lh_on, lh_is_index)):
        if is_idx and np.any(h_mask & f_ok):
            sub_m = h_mask & f_ok
            d_fore_idx = float(np.min(np.linalg.norm(h_arr[sub_m, 8, :2] - face[sub_m, 10, :2], axis=-1)) / sw)
            d_chin_idx = float(np.min(np.linalg.norm(h_arr[sub_m, 8, :2] - face[sub_m, 152, :2], axis=-1)) / sw)
            if d_fore_idx > 0.40 and d_chin_idx > 0.32:
                index_hand_in_chest_zone = True

    w_dist_sw = (
        float(np.median(np.linalg.norm(lh[both_on, 0, :2] - rh[both_on, 0, :2], axis=-1)) / sw)
        if np.any(both_on)
        else 0.0
    )
    tip_to_palm_sw = 9.9
    if np.any(both_on):
        if rh_is_index:
            tip_to_palm_sw = min(
                tip_to_palm_sw,
                float(np.min(np.linalg.norm(rh[both_on, 8, :2] - lh[both_on, 9, :2], axis=-1)) / sw),
            )
        if lh_is_index:
            tip_to_palm_sw = min(
                tip_to_palm_sw,
                float(np.min(np.linalg.norm(lh[both_on, 8, :2] - rh[both_on, 9, :2], axis=-1)) / sw),
            )

    # Rule A: What ('apa') — 1-finger index point on open flat palm vs 'mohon'/'baca'/etc.
    # Excludes 2-index-point signs like 'bila' ('When'), face-zone points like 'siapa',
    # and high-arc unrelated signs like 'hari' (where index stays far from palm).
    # Tolerates MediaPipe dropping the overlapping second hand when Pose shows both wrists up
    # or the second hand flashes briefly.
    apa_i = id_to_idx.get("apa")
    if apa_i is not None:
        req_ids = [id_to_idx[c] for c in ("mohon", "mohon_2") if c in id_to_idx]
        comp_ids = [
            id_to_idx[c]
            for c in ("mohon", "mohon_2", "baca", "jalan", "berjalan", "berlari", "bawa", "kacau")
            if c in id_to_idx
        ]
        max_req = max((float(p[i]) for i in req_ids), default=0.0)
        max_comp = max((float(p[i]) for i in comp_ids), default=0.0)
        top_i = int(np.argmax(p))
        top_unrelated_certain = (
            float(p[top_i]) >= 0.88 and top_i != apa_i and top_i not in comp_ids
        )

        if (
            index_on_open_palm
            and not top_unrelated_certain
            and (
                (both_rate > 0.0 and tip_to_palm_sw <= 0.65)
                or (
                    both_rate == 0.0
                    and has_two_hand_evidence
                    and index_hand_in_chest_zone
                    and (max_comp >= 0.10 or float(p[apa_i]) >= 0.02)
                )
            )
        ):
            # Unmistakable BIM 'apa': 1-finger index point touching/sweeping an open 4-finger palm
            p *= 0.15
            p[apa_i] = max(float(p[apa_i]) * 6.0, 0.88)
        elif (
            is_index_point
            and not both_index_points
            and not top_unrelated_certain
            and has_two_hand_evidence
            and index_hand_in_chest_zone
        ):
            if (
                max_req >= 0.10
                or float(p[apa_i]) >= 0.02
                or (both_rate > 0.0 and (max_comp >= 0.12 or tip_to_palm_sw <= 0.55))
            ):
                for ci in comp_ids:
                    p[ci] *= 0.10
                p *= 0.20
                p[apa_i] = max(float(p[apa_i]) * 5.0, max_comp * 1.5, 0.85)
        elif both_rate >= 0.25 and w_dist_sw >= 0.65:
            # Hands are separated horizontally across the chest; cannot be pressed-palm 'mohon'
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

    # Rule E: Thank you ('terima_kasih') — 1-handed flat open 4-finger palm touching
    # chin/lips and sweeping cleanly forward and downward away from the chin.
    tk_i = id_to_idx.get("terima_kasih")
    sp_i = id_to_idx.get("selamat_pagi")
    if tk_i is not None and not (sp_i is not None and float(p[sp_i]) >= 0.45):
        is_tk = False
        for active_h, active_mask, _other_h, _other_mask, other_rate in (
            (rh, rh_on, lh, lh_on, lh_rate),
            (lh, lh_on, rh, rh_on, rh_rate),
        ):
            hf_ok = active_mask & f_ok & sh_ok
            if int(np.sum(hf_ok)) < 6:
                continue
            # Strictly 1-handed (passive resting hands are already stripped by SignCapture)
            if other_rate >= 0.35:
                continue

            sub = active_h[hf_ok]
            f_sub = face[hf_ok]
            tips = 0.5 * (sub[:, 8, :2] + sub[:, 12, :2])
            chin_d = np.linalg.norm(tips - f_sub[:, 152, :2], axis=-1) / sw
            lips_d = np.linalg.norm(tips - f_sub[:, 13, :2], axis=-1) / sw
            fore_d = np.linalg.norm(tips - f_sub[:, 10, :2], axis=-1) / sw

            d_chin = float(np.min(chin_d))
            d_lips = float(np.min(lips_d))
            d_fore = float(np.min(fore_d))
            d_mouth = min(d_chin, d_lips)
            if d_mouth > 0.32 or d_fore < 0.52 or d_fore < 1.8 * max(d_mouth, 0.05):
                continue

            # Check flat open 4-finger palm on chin-approach frames (or full active clip)
            touch_mask = np.minimum(chin_d, lips_d) <= 0.55
            hand_sample = sub[touch_mask] if int(np.sum(touch_mask)) >= 3 else sub
            e8_t, e12_t, e16_t, e20_t = _finger_stats(hand_sample)
            e8_a, e12_a, e16_a, e20_a = _finger_stats(sub)
            flat_palm = (
                (e8_t >= 1.65 and e12_t >= 1.68 and e16_t >= 1.55 and e20_t >= 1.32)
                or (e8_a >= 1.68 and e12_a >= 1.70 and e16_a >= 1.58 and e20_a >= 1.35)
            )
            if not flat_palm:
                continue

            # Must sweep cleanly downward/forward away from chin after contact
            t_min = int(np.argmin(np.minimum(chin_d, lips_d)))
            if t_min >= len(sub) - 2:
                continue
            end_d_chin = float(np.max(chin_d[t_min:]))
            dy_after = float(np.max(tips[t_min:, 1]) - tips[t_min, 1]) / sw
            dz_after = float(np.min(sub[t_min:, 8, 2]) - sub[t_min, 8, 2]) / sw
            dx_span = float(np.ptp(tips[:, 0])) / sw
            dy_span = float(np.ptp(tips[:, 1])) / sw

            swept_out = (end_d_chin >= 0.50 and dy_after >= 0.38) or (
                end_d_chin >= 0.40 and dy_after >= 0.25 and dz_after <= -0.05
            )
            if swept_out and dx_span <= 0.70 and dx_span <= 0.85 * max(dy_span, 0.25):
                is_tk = True
                break

        if is_tk:
            tk_confusers = [
                id_to_idx[c]
                for c in ("makan", "baik", "baik_2", "duit", "suka", "perlahan", "nenek", "belajar")
                if c in id_to_idx
            ]
            for ci in tk_confusers:
                p[ci] *= 0.15
            p *= 0.20
            p[tk_i] = max(float(p[tk_i]) * 5.0, 0.88)

    # Rule C: Waalaikumussalam ('waalaikumussalam') — 1-handed 3-finger "W" at forehead/temple
    # Thumb tucked toward curled pinky, index/middle/ring extended upward near forehead/temple.
    waal_i = id_to_idx.get("waalaikumussalam")
    if waal_i is not None:
        is_waal = False
        for active_h, active_mask, other_h, other_mask, other_rate in (
            (rh, rh_on, lh, lh_on, lh_rate),
            (lh, lh_on, rh, rh_on, rh_rate),
        ):
            hf_ok = active_mask & f_ok & sh_ok
            if int(np.sum(hf_ok)) < 5:
                continue
            # Must be 1-handed (other hand absent or staying well below shoulders)
            if other_rate >= 0.35:
                other_med_y = float(np.median(other_h[other_mask, 0, 1]))
                if (other_med_y - sh_y) / sw <= 0.55:
                    continue

            sub = active_h[hf_ok]
            palm = np.linalg.norm(sub[:, 9, :2] - sub[:, 0, :2], axis=-1) + 1e-5
            e4 = np.linalg.norm(sub[:, 4, :2] - sub[:, 0, :2], axis=-1) / palm
            e8 = np.linalg.norm(sub[:, 8, :2] - sub[:, 0, :2], axis=-1) / palm
            e12 = np.linalg.norm(sub[:, 12, :2] - sub[:, 0, :2], axis=-1) / palm
            e16 = np.linalg.norm(sub[:, 16, :2] - sub[:, 0, :2], axis=-1) / palm
            e20 = np.linalg.norm(sub[:, 20, :2] - sub[:, 0, :2], axis=-1) / palm
            pip8 = np.linalg.norm(sub[:, 6, :2] - sub[:, 0, :2], axis=-1) / palm
            pip12 = np.linalg.norm(sub[:, 10, :2] - sub[:, 0, :2], axis=-1) / palm
            pip16 = np.linalg.norm(sub[:, 14, :2] - sub[:, 0, :2], axis=-1) / palm
            d_t_pmcp = np.linalg.norm(sub[:, 4, :2] - sub[:, 17, :2], axis=-1) / palm
            d_t_ptip = np.linalg.norm(sub[:, 4, :2] - sub[:, 20, :2], axis=-1) / palm

            w_frames = (
                (e8 >= 1.48)
                & (e12 >= 1.55)
                & (e16 >= 1.48)
                & (e8 > pip8 * 1.12)
                & (e12 > pip12 * 1.12)
                & (e16 > pip16 * 1.10)
                & (e16 / np.maximum(e8, 0.35) >= 0.84)
                & (e20 <= 1.38)
                & (e16 / np.maximum(e20, 0.35) >= 1.25)
                & (e4 <= 1.28)
                & ((d_t_pmcp <= 0.62) | (d_t_ptip <= 0.78))
            )
            w_count = int(np.sum(w_frames))
            if w_count < 4 or (w_count / float(len(sub))) < 0.30:
                continue

            # Verify upper-face / forehead / temple placement (never chin or chest)
            w_sub = sub[w_frames]
            f_sub = face[hf_ok][w_frames]
            tip_mid = 0.5 * (w_sub[:, 8, :2] + w_sub[:, 12, :2])
            d_fore = float(np.min(np.linalg.norm(tip_mid - f_sub[:, 10, :2], axis=-1)) / sw)
            d_lbrow = float(np.min(np.linalg.norm(tip_mid - f_sub[:, 70, :2], axis=-1)) / sw)
            d_rbrow = float(np.min(np.linalg.norm(tip_mid - f_sub[:, 300, :2], axis=-1)) / sw)
            d_ltemp = float(np.min(np.linalg.norm(tip_mid - f_sub[:, 234, :2], axis=-1)) / sw)
            d_rtemp = float(np.min(np.linalg.norm(tip_mid - f_sub[:, 454, :2], axis=-1)) / sw)
            d_upper = min(d_fore, d_lbrow, d_rbrow, d_ltemp, d_rtemp)
            min_wrist_rel = float(np.min(w_sub[:, 0, 1]) - sh_y) / sw
            min_tip_rel = float(np.min(tip_mid[:, 1]) - sh_y) / sw

            if d_upper <= 0.68 and min_tip_rel <= -0.20 and min_wrist_rel <= 0.15:
                is_waal = True
                break

        if is_waal:
            p *= 0.15
            p[waal_i] = max(float(p[waal_i]) * 8.0, 0.88)

    # Rule D: Cold ('sejuk') — two closed fists shivering symmetrically near shoulders/upper chest
    sejuk_i = id_to_idx.get("sejuk")
    if sejuk_i is not None and both_rate >= 0.45 and int(np.sum(both_on)) >= 8:
        lh_b = lh[both_on]
        rh_b = rh[both_on]

        def _fist_rate(h_sub: np.ndarray) -> float:
            palm = np.linalg.norm(h_sub[:, 9, :2] - h_sub[:, 0, :2], axis=-1) + 1e-5
            e8 = np.linalg.norm(h_sub[:, 8, :2] - h_sub[:, 0, :2], axis=-1) / palm
            e12 = np.linalg.norm(h_sub[:, 12, :2] - h_sub[:, 0, :2], axis=-1) / palm
            e16 = np.linalg.norm(h_sub[:, 16, :2] - h_sub[:, 0, :2], axis=-1) / palm
            e20 = np.linalg.norm(h_sub[:, 20, :2] - h_sub[:, 0, :2], axis=-1) / palm
            fists = (e8 <= 1.32) & (e12 <= 1.28) & (e16 <= 1.25) & (e20 <= 1.25)
            return float(np.mean(fists))

        if _fist_rate(lh_b) >= 0.50 and _fist_rate(rh_b) >= 0.50:
            lh_y_rel = (float(np.median(lh_b[:, 0, 1])) - sh_y) / sw
            rh_y_rel = (float(np.median(rh_b[:, 0, 1])) - sh_y) / sw
            y_asym = float(np.median(np.abs(lh_b[:, 0, 1] - rh_b[:, 0, 1]))) / sw
            # Core 70% frames (skip initial raise / final drop) to measure shivering compactness
            n_b = len(lh_b)
            c0 = n_b // 6
            c1 = max(c0 + 2, n_b - (n_b // 6))
            lh_y_span = float(np.ptp(lh_b[c0:c1, 0, 1])) / sw
            rh_y_span = float(np.ptp(rh_b[c0:c1, 0, 1])) / sw

            if (
                -0.30 <= lh_y_rel <= 0.90
                and -0.30 <= rh_y_rel <= 0.90
                and y_asym <= 0.38
                and lh_y_span <= 0.55
                and rh_y_span <= 0.55
                and w_dist_sw <= 1.45
            ):
                sejuk_confusers = [
                    id_to_idx[c]
                    for c in (
                        "berlari", "kereta", "boleh", "marah", "marah_2",
                        "arah", "bawa", "kacau", "pukul", "tolong",
                        "tolong_2", "buat", "suka",
                    )
                    if c in id_to_idx
                ]
                for ci in sejuk_confusers:
                    p[ci] *= 0.15
                p *= 0.25
                p[sejuk_i] = max(float(p[sejuk_i]) * 4.5, 0.86)

    p = _mask_removed_classes(p, id_to_idx)
    total = float(p.sum())
    return (p / total) if total > 0.0 else base_probs


def _read_json(path: Path) -> dict:
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelLoadError(f"Cannot read {path.name}: {exc}") from exc


def _load_extra_geometric_labels() -> dict[str, str]:
    """Return enabled anatomical-only vocabulary signs present in bim_dictionary.json."""
    try:
        from src.utils.vocabulary import load_vocabulary
        vocab = {entry["id"]: entry["label_ms"] for entry in load_vocabulary()}
    except Exception:
        return dict(_GEOMETRIC_EXTRA_CLASSES)
    return {
        cid: vocab[cid]
        for cid in _GEOMETRIC_EXTRA_CLASSES
        if cid in vocab
    }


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
    unknown = [
        class_id
        for class_id in classes
        if class_id not in labels and class_id not in _REMOVED_MODEL_CLASSES
    ]
    if unknown:
        raise ModelLoadError(f"label_map.json has IDs not in the dictionary: {unknown}")
    fallback_labels = payload.get("index_to_label_ms")
    resolved_labels: list[str] = []
    for idx, class_id in enumerate(classes):
        if class_id in labels:
            resolved_labels.append(labels[class_id])
        elif isinstance(fallback_labels, list) and idx < len(fallback_labels):
            resolved_labels.append(str(fallback_labels[idx]))
        else:
            resolved_labels.append(class_id)
    return list(classes), resolved_labels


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

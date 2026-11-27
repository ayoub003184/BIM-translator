"""Compact model package export, metadata serialization, and reload verification.

Produces and validates the deployable Team 1 handoff bundle under
``models/weights/``:
    - ``bim_bilstm.keras``     (Keras 3 model file, compact for 20 MB Moodle cap)
    - ``label_map.json``       (exact class index -> ID / Malay label mapping)
    - ``preprocessing.json``   (locked landmark schema + normalization metadata)
    - ``package_manifest.json``(version, SHA-256 checksums, file sizes, metrics)

Uses ``src/utils/vocabulary.py`` as the single source of truth so class order
cannot drift from ``data/bim_dictionary.json``.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import inspect
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from models.bim_bilstm import (
    estimate_model_size_mb,
    run_shape_self_check,
    validate_sequence_batch,
)
from src.utils import config
from src.utils.vocabulary import load_vocabulary

PACKAGE_MANIFEST_FILENAME = "package_manifest.json"
SUPPORTED_NORMALIZATIONS: tuple[str, ...] = ("none", "zscore", "signer_zscore")
DEFAULT_MAX_PACKAGE_MB = 20.0


def normalize_signer_centered(sequence_batch: np.ndarray) -> np.ndarray:
    """Convert raw MediaPipe (B, T, 1662) landmarks to camera-invariant coordinates.

    Makes training and live laptop webcam inference invariant to:
        - Camera distance / zoom (normalizes by shoulder width & palm/face size).
        - Signer horizontal/vertical position in frame (centers on shoulder midpoint).
        - Desk cropping of hips/legs (zeros noisy lower-body pose landmarks 23..32).
        - 468-point face mesh overwhelming hand features (balances face scale to 0.18).
    """
    arr = np.asarray(sequence_batch, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[-1] != 1662:
        return arr.astype(np.float32, copy=True)

    bsz, seq_len, _ = arr.shape
    out = np.zeros_like(arr, dtype=np.float32)

    pose = arr[:, :, :132].reshape(bsz, seq_len, 33, 4)
    face = arr[:, :, 132:1536].reshape(bsz, seq_len, 468, 3)
    lh = arr[:, :, 1536:1599].reshape(bsz, seq_len, 21, 3)
    rh = arr[:, :, 1599:1662].reshape(bsz, seq_len, 21, 3)

    # 1. Sequence-level body anchor & shoulder-width scale across valid frames
    ls = pose[:, :, 11, :2]
    rs = pose[:, :, 12, :2]
    ls_ok = (np.abs(ls).sum(axis=-1) > 1e-4) & (pose[:, :, 11, 3] > 0.1)
    rs_ok = (np.abs(rs).sum(axis=-1) > 1e-4) & (pose[:, :, 12, 3] > 0.1)
    sh_ok = ls_ok & rs_ok

    frame_mid = 0.5 * (ls + rs)
    frame_sw = np.linalg.norm(ls - rs, axis=-1)

    seq_anchor = np.zeros((bsz, 1, 2), dtype=np.float32)
    seq_scale = np.full((bsz, 1, 1), 0.26, dtype=np.float32)
    nose_xy = face[:, :, 1, :2]
    nose_ok = np.abs(nose_xy).sum(axis=-1) > 1e-4

    for b in range(bsz):
        valid_t = sh_ok[b]
        if np.any(valid_t):
            seq_anchor[b, 0] = np.median(frame_mid[b, valid_t], axis=0)
            sw_med = float(np.median(frame_sw[b, valid_t]))
            seq_scale[b, 0, 0] = float(np.clip(sw_med, 0.10, 1.20))
        elif np.any(nose_ok[b]):
            n_med = np.median(nose_xy[b, nose_ok[b]], axis=0)
            seq_anchor[b, 0] = np.array([n_med[0], n_med[1] + 0.18], dtype=np.float32)
            seq_scale[b, 0, 0] = 0.26
        else:
            seq_anchor[b, 0] = np.array([0.5, 0.5], dtype=np.float32)

    # 2. Upper-body pose (0..22 only; lower-body 23..32 stays zeroed)
    pose_out = np.zeros_like(pose)
    p_up = pose[:, :, :23, :]
    p_present = (np.abs(p_up[:, :, :, :2]).sum(axis=-1, keepdims=True) > 1e-5).astype(
        np.float32
    )
    pose_out[:, :, :23, :2] = (
        (p_up[:, :, :, :2] - seq_anchor[:, :, None, :]) / seq_scale[:, :, None, :]
    ) * p_present
    pose_out[:, :, :23, 2:3] = (p_up[:, :, :, 2:3] / seq_scale[:, :, None, :]) * p_present
    pose_out[:, :, :23, 3:4] = np.clip(p_up[:, :, :, 3:4], 0.0, 1.0) * p_present
    out[:, :, :132] = np.clip(pose_out.reshape(bsz, seq_len, 132), -10.0, 10.0)

    # 3. Face centered on nose tip, scaled by cheek width, balanced at 0.18x weight
    f_present = (np.abs(face[:, :, 1, :2]).sum(axis=-1) > 1e-5)
    nose_3d = face[:, :, 1:2, :]
    cheek_w = np.linalg.norm(face[:, :, 234, :2] - face[:, :, 454, :2], axis=-1)
    f_scale = np.clip(np.where(f_present, cheek_w, 0.10), 0.04, 0.60)[:, :, None, None]
    face_rel = ((face - nose_3d) / f_scale) * 0.18
    # Keep nose-to-shoulder head offset in landmark 0 (x, y)
    face_rel[:, :, 0, :2] = (face[:, :, 1, :2] - seq_anchor) / seq_scale
    face_rel *= f_present[:, :, None, None].astype(np.float32)
    out[:, :, 132:1536] = np.clip(face_rel.reshape(bsz, seq_len, 1404), -10.0, 10.0)

    # 4. Left & right hands: wrist relative to shoulders + fingers relative to wrist/palm
    for hand_arr, start_col in ((lh, 1536), (rh, 1599)):
        h_present = (np.abs(hand_arr).sum(axis=(-2, -1)) > 1e-4)
        hand_out = np.zeros_like(hand_arr)
        # Wrist (0): global body-relative trajectory
        hand_out[:, :, 0, :2] = (hand_arr[:, :, 0, :2] - seq_anchor) / seq_scale
        hand_out[:, :, 0, 2:3] = hand_arr[:, :, 0, 2:3] / seq_scale
        # Fingers (1..20): palm-normalized local 3D handshape
        palm_len = np.linalg.norm(
            hand_arr[:, :, 9, :2] - hand_arr[:, :, 0, :2], axis=-1
        )
        p_scale = np.clip(np.where(h_present, palm_len, 0.08), 0.03, 0.50)[
            :, :, None, None
        ]
        hand_out[:, :, 1:, :] = (hand_arr[:, :, 1:, :] - hand_arr[:, :, 0:1, :]) / p_scale
        hand_out *= h_present[:, :, None, None].astype(np.float32)
        out[:, :, start_col : start_col + 63] = np.clip(
            hand_out.reshape(bsz, seq_len, 63), -10.0, 10.0
        )

    return out


def _import_keras():
    """Import TensorFlow Keras lazily so metadata helpers work without TF."""
    from tensorflow import keras  # pylint: disable=import-outside-toplevel

    return keras


def compute_file_sha256(file_path: Path | str) -> str:
    """Return the hex SHA-256 digest for a file on disk."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_label_map_payload(
    dictionary_path: Path | str = config.DICTIONARY_PATH,
    *,
    version: str = "1.0",
) -> dict[str, Any]:
    """Build the canonical ``label_map.json`` payload from ``bim_dictionary.json``."""
    entries = load_vocabulary(dictionary_path)
    index_to_id = [entry["id"] for entry in entries]
    index_to_label_ms = [entry["label_ms"] for entry in entries]
    id_to_index = {class_id: idx for idx, class_id in enumerate(index_to_id)}

    return {
        "version": version,
        "num_classes": len(entries),
        "index_to_id": index_to_id,
        "id_to_index": id_to_index,
        "index_to_label_ms": index_to_label_ms,
        "entries": entries,
    }


def build_preprocessing_payload(
    *,
    sequence_length: int = config.SEQUENCE_LENGTH,
    feature_dim: int = config.FEATURE_DIM,
    landmark_order: tuple[str, ...] | list[str] = config.LANDMARK_ORDER,
    normalization: str = "none",
    normalization_params: dict[str, Any] | None = None,
    missing_landmark_policy: str = "zero_fill",
    dtype: str = "float32",
    dataset_name: str = "BIM-SIGN Pose v1",
    confidence_threshold: float = config.CONFIDENCE_THRESHOLD,
    stability_window: int = config.STABILITY_WINDOW,
    stability_min_agree: int = config.STABILITY_MIN_AGREE,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ``preprocessing.json`` contract shared between training and app."""
    norm_key = normalization.strip().lower()
    if norm_key not in SUPPORTED_NORMALIZATIONS:
        raise ValueError(
            f"Unsupported normalization {normalization!r}. "
            f"Expected one of {SUPPORTED_NORMALIZATIONS}."
        )
    if sequence_length <= 0 or feature_dim <= 0:
        raise ValueError(
            f"sequence_length ({sequence_length}) and feature_dim ({feature_dim}) "
            "must be positive integers."
        )

    validated_params: dict[str, Any] = {}
    if norm_key in ("zscore", "signer_zscore"):
        if not normalization_params or "mean" not in normalization_params or "std" not in normalization_params:
            raise ValueError(
                f"normalization={norm_key!r} requires normalization_params with 'mean' and 'std'."
            )
        mean_arr = np.asarray(normalization_params["mean"], dtype=np.float32)
        std_arr = np.asarray(normalization_params["std"], dtype=np.float32)
        if mean_arr.shape != (feature_dim,) or std_arr.shape != (feature_dim,):
            raise ValueError(
                f"zscore 'mean' and 'std' must both have shape ({feature_dim},), "
                f"got {mean_arr.shape} and {std_arr.shape}."
            )
        if not np.all(np.isfinite(mean_arr)) or not np.all(np.isfinite(std_arr)):
            raise ValueError("zscore 'mean' and 'std' must contain finite values.")
        eps = float(normalization_params.get("eps", 1e-6))
        if eps <= 0.0:
            raise ValueError(f"zscore 'eps' must be > 0, got {eps}.")
        validated_params = {
            "mean": mean_arr.tolist(),
            "std": std_arr.tolist(),
            "eps": eps,
        }
    elif normalization_params:
        validated_params = dict(normalization_params)

    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "dataset_name": dataset_name,
        "sequence_length": int(sequence_length),
        "feature_dim": int(feature_dim),
        "dtype": dtype,
        "landmark_order": list(landmark_order),
        "landmark_layout": {
            "pose": [config.POSE_LANDMARKS, config.POSE_VALUES],
            "face": [config.FACE_LANDMARKS, config.FACE_VALUES],
            "left_hand": [config.HAND_LANDMARKS, config.HAND_VALUES],
            "right_hand": [config.HAND_LANDMARKS, config.HAND_VALUES],
        },
        "missing_landmark_policy": missing_landmark_policy,
        "normalization": norm_key,
        "normalization_params": validated_params,
        "inference_defaults": {
            "confidence_threshold": float(confidence_threshold),
            "stability_window": int(stability_window),
            "stability_min_agree": int(stability_min_agree),
        },
    }
    if extra_metadata:
        payload["extra"] = dict(extra_metadata)
    return payload


def apply_preprocessing(
    sequence_batch: Any,
    preprocessing_config: dict[str, Any],
    *,
    allow_single_sample: bool = False,
) -> np.ndarray:
    """Apply the exact preprocessing recorded in ``preprocessing.json``.

    Guarantees training and live webcam inference use identical normalization
    and tensor validation.
    """
    seq_len = int(preprocessing_config["sequence_length"])
    feat_dim = int(preprocessing_config["feature_dim"])
    validated = validate_sequence_batch(
        sequence_batch,
        sequence_length=seq_len,
        feature_dim=feat_dim,
        allow_single_sample=allow_single_sample,
    )

    norm_key = str(preprocessing_config.get("normalization", "none")).strip().lower()
    if norm_key == "none":
        return validated.astype(np.float32, copy=False)

    if norm_key in ("zscore", "signer_zscore"):
        base = (
            normalize_signer_centered(validated)
            if norm_key == "signer_zscore"
            else validated
        )
        params = preprocessing_config.get("normalization_params", {})
        mean = np.asarray(params["mean"], dtype=np.float32)
        std = np.asarray(params["std"], dtype=np.float32)
        eps = np.float32(params.get("eps", 1e-6))
        safe_std = np.where(std < eps, np.float32(1.0), std)
        normalized = ((base - mean) / safe_std).astype(np.float32, copy=False)
        if not np.all(np.isfinite(normalized)):
            raise ValueError("Preprocessed sequence batch contains NaN or infinite values.")
        return normalized

    raise ValueError(
        f"Unsupported normalization {norm_key!r} in preprocessing config."
    )


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _save_compact_keras_model(model: Any, model_path: Path, include_optimizer: bool) -> None:
    """Save a Keras model cleanly across Keras 3 and legacy tf.keras APIs."""
    save_sig = inspect.signature(model.save)
    if "include_optimizer" in save_sig.parameters:
        model.save(model_path, include_optimizer=include_optimizer)
    else:
        # In Keras 3, uncompiled models trained via custom GradientTape already
        # omit optimizer state. Save directly in canonical `.keras` format.
        model.save(model_path)


def export_model_package(
    model: Any,
    output_dir: Path | str = config.MODEL_DIR,
    *,
    model_filename: str = config.MODEL_PATH.name,
    dictionary_path: Path | str = config.DICTIONARY_PATH,
    preprocessing_config: dict[str, Any] | None = None,
    model_version: str = "v1.0",
    validation_metrics: dict[str, Any] | None = None,
    training_config: dict[str, Any] | None = None,
    code_revision: str | None = None,
    include_optimizer: bool = False,
    max_size_mb: float = DEFAULT_MAX_PACKAGE_MB,
    enforce_size_budget: bool = True,
) -> dict[str, Any]:
    """Export the model checkpoint, label map, preprocessing config, and manifest.

    Validates interface consistency before saving:
        - ``model.output_shape[-1]`` matches ``bim_dictionary.json`` class count.
        - ``model.input_shape[1:]`` matches ``preprocessing_config``.
        - Total package size respects the Moodle archive size limit.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, seq_len, feat_dim = model.input_shape
    _, num_classes = model.output_shape

    label_map = build_label_map_payload(dictionary_path=dictionary_path)
    if label_map["num_classes"] != num_classes:
        raise ValueError(
            f"Model output dimension ({num_classes}) does not match vocabulary "
            f"size ({label_map['num_classes']}) in '{dictionary_path}'."
        )

    preproc = (
        dict(preprocessing_config)
        if preprocessing_config is not None
        else build_preprocessing_payload(
            sequence_length=int(seq_len),
            feature_dim=int(feat_dim),
        )
    )
    if (
        int(preproc["sequence_length"]) != int(seq_len)
        or int(preproc["feature_dim"]) != int(feat_dim)
    ):
        raise ValueError(
            f"Model input shape {(seq_len, feat_dim)} does not match "
            f"preprocessing config {(preproc['sequence_length'], preproc['feature_dim'])}."
        )

    model_path = out_dir / model_filename
    label_map_path = out_dir / config.LABEL_MAP_PATH.name
    preprocessing_path = out_dir / config.PREPROCESSING_PATH.name
    manifest_path = out_dir / PACKAGE_MANIFEST_FILENAME

    _save_compact_keras_model(model, model_path, include_optimizer=include_optimizer)
    _write_json(label_map_path, label_map)
    _write_json(preprocessing_path, preproc)

    tracked_files = {
        "model": model_path,
        "label_map": label_map_path,
        "preprocessing": preprocessing_path,
    }
    file_records: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for key, file_path in tracked_files.items():
        size_bytes = file_path.stat().st_size
        total_bytes += size_bytes
        file_records[key] = {
            "filename": file_path.name,
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024 * 1024), 4),
            "sha256": compute_file_sha256(file_path),
        }

    total_size_mb = round(total_bytes / (1024 * 1024), 4)
    within_budget = total_size_mb <= max_size_mb

    manifest: dict[str, Any] = {
        "package_version": model_version,
        "model_name": getattr(model, "name", "bim_bilstm_classifier"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "code_revision": code_revision or "unspecified",
        "input_shape": [None, int(seq_len), int(feat_dim)],
        "output_shape": [None, int(num_classes)],
        "model_stats": estimate_model_size_mb(model),
        "files": file_records,
        "total_size_bytes": total_bytes,
        "total_size_mb": total_size_mb,
        "max_size_mb": float(max_size_mb),
        "within_size_budget": within_budget,
        "training_config": training_config or {},
        "validation_metrics": validation_metrics or {},
    }
    _write_json(manifest_path, manifest)

    if enforce_size_budget and not within_budget:
        raise ValueError(
            f"Exported model package ({total_size_mb:.3f} MB) exceeds "
            f"max_size_mb={max_size_mb:.2f} MB."
        )

    return manifest


def load_model_package(
    package_dir: Path | str = config.MODEL_DIR,
    *,
    verify_checksums: bool = True,
    dictionary_path: Path | str | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Load and validate an exported BIM model package in a fresh process.

    Returns:
        ``(model, label_map, preprocessing, manifest)``
    """
    pkg_dir = Path(package_dir)
    manifest_path = pkg_dir / PACKAGE_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Package manifest not found at '{manifest_path}'."
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files", {})
    for key in ("model", "label_map", "preprocessing"):
        if key not in files:
            raise ValueError(f"Package manifest missing '{key}' entry.")

    model_path = pkg_dir / files["model"]["filename"]
    label_map_path = pkg_dir / files["label_map"]["filename"]
    preprocessing_path = pkg_dir / files["preprocessing"]["filename"]

    for key, path in (
        ("model", model_path),
        ("label_map", label_map_path),
        ("preprocessing", preprocessing_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing package artifact '{key}': {path}")
        if verify_checksums:
            expected_hash = files[key].get("sha256")
            actual_hash = compute_file_sha256(path)
            if actual_hash != expected_hash:
                raise ValueError(
                    f"SHA-256 checksum mismatch for '{path.name}': "
                    f"expected {expected_hash}, got {actual_hash}."
                )

    label_map = json.loads(label_map_path.read_text(encoding="utf-8"))
    preprocessing = json.loads(preprocessing_path.read_text(encoding="utf-8"))

    if dictionary_path is not None:
        expected_ids = [entry["id"] for entry in load_vocabulary(dictionary_path)]
        if label_map.get("index_to_id") != expected_ids:
            raise ValueError(
                "Saved label_map.json class order does not match bim_dictionary.json."
            )

    keras = _import_keras()
    model = keras.models.load_model(model_path, compile=False)

    expected_input = (
        None,
        int(preprocessing["sequence_length"]),
        int(preprocessing["feature_dim"]),
    )
    expected_output = (None, int(label_map["num_classes"]))
    if tuple(model.input_shape) != expected_input:
        raise ValueError(
            f"Reloaded model input_shape {model.input_shape} does not match "
            f"preprocessing.json {expected_input}."
        )
    if tuple(model.output_shape) != expected_output:
        raise ValueError(
            f"Reloaded model output_shape {model.output_shape} does not match "
            f"label_map.json {expected_output}."
        )

    return model, label_map, preprocessing, manifest


def verify_model_package(
    package_dir: Path | str = config.MODEL_DIR,
    *,
    dictionary_path: Path | str | None = config.DICTIONARY_PATH,
    load_model: bool = True,
    batch_size: int = 2,
    max_size_mb: float = DEFAULT_MAX_PACKAGE_MB,
) -> dict[str, Any]:
    """Verify package files, checksums, size budget, and optional fresh reload."""
    pkg_dir = Path(package_dir)
    manifest_path = pkg_dir / PACKAGE_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Package manifest not found at '{manifest_path}'.")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest["files"]

    total_bytes = 0
    for key in ("model", "label_map", "preprocessing"):
        file_path = pkg_dir / files[key]["filename"]
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing package file: {file_path}")
        actual_hash = compute_file_sha256(file_path)
        if actual_hash != files[key]["sha256"]:
            raise ValueError(
                f"Checksum mismatch for '{file_path.name}': "
                f"expected {files[key]['sha256']}, got {actual_hash}."
            )
        total_bytes += file_path.stat().st_size

    total_size_mb = round(total_bytes / (1024 * 1024), 4)
    if total_size_mb > max_size_mb:
        raise ValueError(
            f"Package size {total_size_mb:.3f} MB exceeds budget {max_size_mb:.2f} MB."
        )

    label_map = json.loads((pkg_dir / files["label_map"]["filename"]).read_text(encoding="utf-8"))
    if dictionary_path is not None:
        expected_ids = [entry["id"] for entry in load_vocabulary(dictionary_path)]
        if label_map.get("index_to_id") != expected_ids:
            raise ValueError(
                "Saved label_map.json class order does not match bim_dictionary.json."
            )

    report: dict[str, Any] = {
        "package_dir": str(pkg_dir),
        "package_version": manifest.get("package_version"),
        "checksums_valid": True,
        "total_size_mb": total_size_mb,
        "within_size_budget": total_size_mb <= max_size_mb,
        "num_classes": int(label_map["num_classes"]),
    }

    if load_model:
        model, _, _, _ = load_model_package(
            pkg_dir,
            verify_checksums=False,
            dictionary_path=dictionary_path,
        )
        self_check = run_shape_self_check(model, batch_size=batch_size)
        report["reload_check"] = self_check

    return report

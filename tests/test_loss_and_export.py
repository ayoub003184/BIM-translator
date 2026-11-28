"""Unit tests for Member 1 loss/gradients, export package, and inference demo."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from models.bim_bilstm import build_bim_bilstm
from models.export_package import (
    PACKAGE_MANIFEST_FILENAME,
    apply_preprocessing,
    build_label_map_payload,
    build_preprocessing_payload,
    compute_file_sha256,
    export_model_package,
    load_model_package,
    normalize_signer_centered,
    normalize_signer_face_aware_experimental,
    verify_model_package,
)
from models.inference_demo import predict_single_sequence
from models.loss_and_gradients import (
    TrainingConfig,
    compute_balanced_class_weights,
    compute_categorical_crossentropy,
    compute_focal_loss,
    create_optimizer,
    encode_one_hot_targets,
    eval_step,
    run_dummy_training_check,
    train_step,
)
from src.utils import config
from src.utils.vocabulary import get_class_ids


def _tf_keras_available() -> bool:
    try:
        import tensorflow as tf  # noqa: F401
        from tensorflow import keras  # noqa: F401
        _ = keras.layers
        return True
    except Exception:
        return False


REQUIRES_TF_KERAS = pytest.mark.skipif(
    not _tf_keras_available(),
    reason="Compatible TensorFlow + Keras 3 installation is required.",
)


# -------------------------------------------- Pure-NumPy loss & config tests


def test_training_config_validation_and_serialization() -> None:
    cfg = TrainingConfig(optimizer_name="SGD", learning_rate=1e-4, momentum=0.9)
    assert cfg.optimizer_name == "sgd"
    assert cfg.to_dict()["learning_rate"] == 1e-4

    with pytest.raises(ValueError, match="optimizer_name"):
        TrainingConfig(optimizer_name="rmsprop")
    with pytest.raises(ValueError, match="loss_name"):
        TrainingConfig(loss_name="mse")
    with pytest.raises(ValueError, match="learning_rate"):
        TrainingConfig(learning_rate=0.0)
    with pytest.raises(ValueError, match="momentum"):
        TrainingConfig(momentum=1.0)
    with pytest.raises(ValueError, match="label_smoothing"):
        TrainingConfig(label_smoothing=1.0)
    with pytest.raises(ValueError, match="clip_norm"):
        TrainingConfig(clip_norm=-0.5)


def test_encode_one_hot_targets_from_indices_and_matrix() -> None:
    indices = np.array([0, 2, 4], dtype=np.int32)
    encoded = encode_one_hot_targets(indices, num_classes=5)
    assert encoded.shape == (3, 5)
    assert encoded.dtype == np.float32
    assert encoded[0, 0] == 1.0 and encoded[1, 2] == 1.0 and encoded[2, 4] == 1.0

    roundtrip = encode_one_hot_targets(encoded, num_classes=5)
    np.testing.assert_allclose(roundtrip, encoded)

    with pytest.raises(ValueError, match="out of bounds"):
        encode_one_hot_targets(np.array([0, 5], dtype=np.int32), num_classes=5)
    with pytest.raises(TypeError, match="integer dtype"):
        encode_one_hot_targets(np.array([0.0, 1.0], dtype=np.float32), num_classes=5)
    with pytest.raises(ValueError, match="sum to 1.0"):
        encode_one_hot_targets(np.ones((2, 5), dtype=np.float32), num_classes=5)


def test_compute_balanced_class_weights_handles_imbalance() -> None:
    # Mirrors the dataset's ~4.3x imbalance (e.g., hi=404 vs tolong=93)
    labels = np.array([0] * 404 + [1] * 93, dtype=np.int32)
    weights = compute_balanced_class_weights(labels, num_classes=2)
    assert weights.shape == (2,)
    assert weights.dtype == np.float32
    np.testing.assert_allclose(weights[0], 497 / (2 * 404), rtol=1e-5)
    np.testing.assert_allclose(weights[1], 497 / (2 * 93), rtol=1e-5)
    assert weights[1] > weights[0]

    capped = compute_balanced_class_weights(labels, num_classes=2, max_weight=2.0)
    assert capped[1] == pytest.approx(2.0)

    with pytest.raises(ValueError, match="have 0 samples"):
        compute_balanced_class_weights(np.array([0, 0, 0], dtype=np.int32), num_classes=2)


# ------------------------------------ Pure-NumPy metadata & preprocessing tests


def test_label_map_and_preprocessing_payloads_match_dictionary() -> None:
    label_map = build_label_map_payload(config.DICTIONARY_PATH)
    expected_ids = get_class_ids(config.DICTIONARY_PATH)
    assert label_map["num_classes"] == len(expected_ids) == 117
    assert label_map["index_to_id"] == expected_ids
    assert label_map["id_to_index"]["abang"] == 0
    assert label_map["index_to_label_ms"][0] == "Abang"

    preproc_none = build_preprocessing_payload()
    assert preproc_none["sequence_length"] == config.SEQUENCE_LENGTH
    assert preproc_none["feature_dim"] == config.FEATURE_DIM
    assert preproc_none["normalization"] == "none"

    sample = np.ones((config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float32)
    out = apply_preprocessing(sample, preproc_none, allow_single_sample=True)
    assert out.shape == (1, config.SEQUENCE_LENGTH, config.FEATURE_DIM)
    np.testing.assert_allclose(out, 1.0)


def test_zscore_preprocessing_scales_consistently() -> None:
    mean = np.full(8, 2.0, dtype=np.float32)
    std = np.full(8, 4.0, dtype=np.float32)
    preproc = build_preprocessing_payload(
        sequence_length=5,
        feature_dim=8,
        normalization="zscore",
        normalization_params={"mean": mean.tolist(), "std": std.tolist()},
    )
    batch = np.full((2, 5, 8), 6.0, dtype=np.float32)
    scaled = apply_preprocessing(batch, preproc)
    np.testing.assert_allclose(scaled, 1.0, atol=1e-6)


def test_experimental_face_aware_normalization_is_zoom_and_shift_invariant() -> None:
    rng = np.random.default_rng(7)
    studio = np.zeros((1, 30, 1662), dtype=np.float32)
    pose = studio[:, :, :132].reshape(1, 30, 33, 4)
    face = studio[:, :, 132:1536].reshape(1, 30, 468, 3)
    lh = studio[:, :, 1536:1599].reshape(1, 30, 21, 3)

    # Realistic studio upper body (shoulder width ~0.25)
    pose[:, :, :23, :3] = rng.uniform(0.35, 0.65, size=(1, 30, 23, 3)).astype(np.float32)
    pose[:, :, 11, :2] = [0.625, 0.42]
    pose[:, :, 12, :2] = [0.375, 0.42]
    pose[:, :, :23, 3] = 0.95
    pose[:, :, 23:, :3] = 0.85  # hips/legs visible in studio
    pose[:, :, 23:, 3] = 0.90

    face[:, :, :, :3] = rng.uniform(0.44, 0.56, size=(1, 30, 468, 3)).astype(np.float32)
    face[:, :, 10, :2] = [0.50, 0.18]   # forehead
    face[:, :, 1, :2] = [0.50, 0.26]    # nose
    face[:, :, 13, :2] = [0.50, 0.30]   # lips
    face[:, :, 152, :2] = [0.50, 0.34]  # chin
    face[:, :, 234, :2] = [0.45, 0.26]  # left cheek
    face[:, :, 454, :2] = [0.55, 0.26]  # right cheek
    lh[:, :, :, :3] = rng.uniform(0.40, 0.55, size=(1, 30, 21, 3)).astype(np.float32)
    lh[:, :, 8, :2] = [0.50, 0.30]      # index finger touching lips!

    # Simulate laptop webcam + aspect-ratio change (e.g. 16:9 -> 4:3/1:1):
    # different zoom_x (1.7x) vs zoom_y (2.3x), shifted (+0.12, +0.15), noisy hips
    laptop = studio.copy()
    lp = laptop[:, :, :132].reshape(1, 30, 33, 4)
    lf = laptop[:, :, 132:1536].reshape(1, 30, 468, 3)
    llh = laptop[:, :, 1536:1599].reshape(1, 30, 21, 3)

    zoom_xy = np.array([1.7, 2.3], dtype=np.float32)
    shift = np.array([0.12, 0.15], dtype=np.float32)
    lp[:, :, :23, :2] = (lp[:, :, :23, :2] - 0.5) * zoom_xy + 0.5 + shift
    lp[:, :, :23, 2] *= zoom_xy[0]
    lp[:, :, 23:, :] = 2.5  # desk-occluded garbage lower body
    lf[:, :, :, :2] = (lf[:, :, :, :2] - 0.5) * zoom_xy + 0.5 + shift
    lf[:, :, :, 2] *= zoom_xy[0]
    llh[:, :, :, :2] = (llh[:, :, :, :2] - 0.5) * zoom_xy + 0.5 + shift
    llh[:, :, :, 2] *= zoom_xy[0]

    norm_studio = normalize_signer_face_aware_experimental(studio)
    norm_laptop = normalize_signer_face_aware_experimental(laptop)
    np.testing.assert_allclose(norm_studio, norm_laptop, atol=1e-4)
    # Verify explicit hand-to-face proximity fires strongly (>1.9) on the lips slot
    face_slots = norm_studio.reshape(1, 30, -1)[:, :, 132:1536].reshape(1, 30, 468, 3)
    # Left hand index finger (joint idx 2 in _HAND_KEY_JOINTS) vs lips (anchor idx 4) -> slot 380 + 2*8 + 4 = 400
    assert float(face_slots[0, 0, 400, 2]) > 1.95


def test_predict_single_sequence_with_stub_callable() -> None:
    label_map = build_label_map_payload(config.DICTIONARY_PATH)
    num_classes = label_map["num_classes"]
    target_index = label_map["id_to_index"]["terima_kasih"]

    class _StubModel:
        input_shape = (None, config.SEQUENCE_LENGTH, config.FEATURE_DIM)

        def __call__(self, batch: np.ndarray, training: bool = False) -> np.ndarray:
            probs = np.full(
                (batch.shape[0], num_classes),
                0.01 / (num_classes - 1),
                dtype=np.float32,
            )
            probs[:, target_index] = 0.99
            return probs

    preproc = build_preprocessing_payload()
    dummy_seq = np.zeros((config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float32)

    result = predict_single_sequence(
        dummy_seq,
        _StubModel(),
        label_map,
        preproc,
        top_k=3,
    )
    assert result["class_index"] == target_index
    assert result["class_id"] == "terima_kasih"
    assert result["label_ms"] == "Terima kasih"
    assert result["confidence"] == pytest.approx(0.99, abs=1e-5)
    assert result["passes_threshold"] is True
    assert result["latency_ms"] >= 0.0
    assert len(result["top_k"]) == 3


def test_compute_file_sha256_is_deterministic(tmp_path: Path) -> None:
    sample_file = tmp_path / "sample.bin"
    sample_file.write_bytes(b"bim-translator")
    digest_1 = compute_file_sha256(sample_file)
    digest_2 = compute_file_sha256(sample_file)
    assert len(digest_1) == 64
    assert digest_1 == digest_2


# ------------------------------------ TensorFlow / Keras 3 integration tests


@REQUIRES_TF_KERAS
def test_explicit_losses_and_optimizers() -> None:
    y_true = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    y_pred = np.array([[0.8, 0.1, 0.1], [0.2, 0.7, 0.1]], dtype=np.float32)

    cce = float(compute_categorical_crossentropy(y_true, y_pred).numpy())
    expected_cce = float(-0.5 * (np.log(0.8) + np.log(0.7)))
    assert cce == pytest.approx(expected_cce, rel=1e-5)

    focal = float(compute_focal_loss(y_true, y_pred, gamma=2.0).numpy())
    assert 0.0 < focal < cce

    adam = create_optimizer("adam", learning_rate=1e-3)
    sgd = create_optimizer("sgd", learning_rate=1e-4, momentum=0.9)
    assert adam is not None and sgd is not None


@REQUIRES_TF_KERAS
def test_train_step_updates_weights_and_reduces_loss() -> None:
    model = build_bim_bilstm(
        sequence_length=10,
        feature_dim=32,
        num_classes=5,
        lstm_units=(16,),
        dense_units=(16,),
        dropout_rate=0.0,
    )
    report = run_dummy_training_check(
        model,
        optimizer_name="adam",
        learning_rate=1e-2,
        num_steps=4,
        batch_size=4,
    )
    assert report["weights_updated"] is True
    assert report["final_loss"] < report["initial_loss"]
    assert report["last_grad_norm"] > 0.0


@REQUIRES_TF_KERAS
def test_export_verify_reload_and_tamper_detection(tmp_path: Path) -> None:
    num_classes = len(get_class_ids(config.DICTIONARY_PATH))
    model = build_bim_bilstm(
        sequence_length=config.SEQUENCE_LENGTH,
        feature_dim=config.FEATURE_DIM,
        num_classes=num_classes,
        lstm_units=(32,),
        dense_units=(32,),
        projection_dim=64,
    )
    manifest = export_model_package(
        model,
        output_dir=tmp_path,
        model_version="v0.1-test",
        validation_metrics={"val_accuracy": 0.85},
        training_config=TrainingConfig().to_dict(),
    )
    assert manifest["within_size_budget"] is True
    assert (tmp_path / PACKAGE_MANIFEST_FILENAME).is_file()

    verify_report = verify_model_package(tmp_path, load_model=True, batch_size=2)
    assert verify_report["checksums_valid"] is True
    assert verify_report["within_size_budget"] is True

    reloaded_model, label_map, preproc, _ = load_model_package(
        tmp_path,
        dictionary_path=config.DICTIONARY_PATH,
    )
    seq = np.zeros((config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float32)
    pred = predict_single_sequence(seq, reloaded_model, label_map, preproc)
    assert pred["class_id"] in label_map["id_to_index"]
    assert 0.0 <= pred["confidence"] <= 1.0

    # Tampering with label_map.json must fail checksum verification
    label_map_path = tmp_path / config.LABEL_MAP_PATH.name
    tampered = json.loads(label_map_path.read_text(encoding="utf-8"))
    tampered["version"] = "tampered"
    label_map_path.write_text(json.dumps(tampered), encoding="utf-8")

    with pytest.raises(ValueError, match="Checksum mismatch"):
        verify_model_package(tmp_path, load_model=False)

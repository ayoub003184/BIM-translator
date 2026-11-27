"""Unit tests for models/bim_bilstm.py network definition and shape checks."""

from __future__ import annotations

import numpy as np
import pytest

from models.bim_bilstm import (
    BiLSTMConfig,
    build_bim_bilstm,
    estimate_model_size_mb,
    load_num_classes_from_dictionary,
    run_shape_self_check,
    validate_probability_output,
    validate_sequence_batch,
)
from src.utils import config
from src.utils.vocabulary import get_class_ids


def _tf_keras_available() -> bool:
    try:
        from tensorflow import keras  # noqa: F401
        return True
    except Exception:
        return False


REQUIRES_TF_KERAS = pytest.mark.skipif(
    not _tf_keras_available(),
    reason="Compatible TensorFlow + Keras 3 installation is required.",
)


# ------------------------------------------------ Configuration & dictionary


def test_dictionary_class_count_matches_expected_vocabulary() -> None:
    num_classes = load_num_classes_from_dictionary(config.DICTIONARY_PATH)
    assert num_classes == 117


def test_bilstm_config_rejects_invalid_hyperparameters() -> None:
    with pytest.raises(ValueError, match="sequence_length"):
        BiLSTMConfig(sequence_length=0)
    with pytest.raises(ValueError, match="feature_dim"):
        BiLSTMConfig(feature_dim=-1)
    with pytest.raises(ValueError, match="num_classes"):
        BiLSTMConfig(num_classes=1)
    with pytest.raises(ValueError, match="lstm_units"):
        BiLSTMConfig(lstm_units=())
    with pytest.raises(ValueError, match="dropout_rate"):
        BiLSTMConfig(dropout_rate=1.0)
    with pytest.raises(ValueError, match="projection_dim"):
        BiLSTMConfig(projection_dim=0)
    with pytest.raises(ValueError, match="l2_reg"):
        BiLSTMConfig(l2_reg=-0.1)


# ------------------------------------------------------ Runtime shape checks


def test_validate_sequence_batch_accepts_valid_batch_and_zero_filled_frames() -> None:
    batch = np.zeros((3, config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float32)
    validated = validate_sequence_batch(batch)
    assert validated.shape == (3, config.SEQUENCE_LENGTH, config.FEATURE_DIM)
    assert validated.dtype == np.float32


def test_validate_sequence_batch_expands_single_sample_when_allowed() -> None:
    single = np.zeros((config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected input tensor"):
        validate_sequence_batch(single, allow_single_sample=False)

    expanded = validate_sequence_batch(single, allow_single_sample=True)
    assert expanded.shape == (1, config.SEQUENCE_LENGTH, config.FEATURE_DIM)


def test_validate_sequence_batch_rejects_bad_dtype_shape_or_nan() -> None:
    wrong_dtype = np.zeros((2, config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float64)
    with pytest.raises(TypeError, match="float32"):
        validate_sequence_batch(wrong_dtype)

    wrong_seq = np.zeros((2, config.SEQUENCE_LENGTH - 1, config.FEATURE_DIM), dtype=np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_sequence_batch(wrong_seq)

    wrong_feat = np.zeros((2, config.SEQUENCE_LENGTH, 258), dtype=np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_sequence_batch(wrong_feat)

    has_nan = np.zeros((2, config.SEQUENCE_LENGTH, config.FEATURE_DIM), dtype=np.float32)
    has_nan[0, 5, 10] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_sequence_batch(has_nan)


def test_validate_probability_output_checks_shape_and_sum_to_one() -> None:
    valid = np.full((2, 25), 1.0 / 25.0, dtype=np.float32)
    out = validate_probability_output(valid, expected_batch_size=2, num_classes=25)
    assert out.shape == (2, 25)

    bad_sum = np.ones((2, 25), dtype=np.float32)
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_probability_output(bad_sum, expected_batch_size=2, num_classes=25)

    bad_shape = np.full((2, 10), 0.1, dtype=np.float32)
    with pytest.raises(ValueError, match="shape mismatch"):
        validate_probability_output(bad_shape, expected_batch_size=2, num_classes=25)


# ---------------------------------------------- Model build, forward, reload


@REQUIRES_TF_KERAS
def test_build_default_bim_bilstm_shapes_names_and_budget() -> None:
    model = build_bim_bilstm()
    num_classes = len(get_class_ids(config.DICTIONARY_PATH))

    assert model.name == "bim_bilstm_classifier"
    assert tuple(model.input_shape) == (None, config.SEQUENCE_LENGTH, config.FEATURE_DIM)
    assert tuple(model.output_shape) == (None, num_classes)

    layer_names = [layer.name for layer in model.layers]
    assert layer_names[0] == "landmark_sequence_input"
    assert "bilstm_block_1" in layer_names
    assert "bilstm_block_2" in layer_names
    assert layer_names[-1] == "class_probabilities"

    report = run_shape_self_check(model, batch_size=4)
    assert report["input_shape"] == (4, config.SEQUENCE_LENGTH, config.FEATURE_DIM)
    assert report["output_shape"] == (4, num_classes)
    assert report["all_zero_sample_finite"] is True
    assert report["estimated_weights_mb"] < 15.0  # Comfortable margin under 20 MB Moodle cap


@REQUIRES_TF_KERAS
def test_build_bilstm_supports_projection_and_alternate_sequence_length() -> None:
    model = build_bim_bilstm(
        sequence_length=20,
        feature_dim=config.FEATURE_DIM,
        num_classes=10,
        lstm_units=(64,),
        dense_units=(32,),
        projection_dim=128,
    )
    assert tuple(model.input_shape) == (None, 20, config.FEATURE_DIM)
    assert tuple(model.output_shape) == (None, 10)
    assert "frame_feature_projection" in [layer.name for layer in model.layers]

    report = run_shape_self_check(model, batch_size=2)
    assert report["output_shape"] == (2, 10)
    assert estimate_model_size_mb(model)["estimated_weights_mb"] < 5.0


@REQUIRES_TF_KERAS
def test_model_save_and_reload_keras_format_preserves_predictions(tmp_path) -> None:
    from tensorflow import keras

    model = build_bim_bilstm(
        sequence_length=15,
        feature_dim=64,
        num_classes=5,
        lstm_units=(16,),
        dense_units=(16,),
    )
    rng = np.random.default_rng(config.RANDOM_SEED)
    sample = rng.standard_normal((2, 15, 64)).astype(np.float32)
    before = model(sample, training=False).numpy()

    save_path = tmp_path / "bim_bilstm.keras"
    model.save(save_path)

    reloaded = keras.models.load_model(save_path)
    after = reloaded(sample, training=False).numpy()

    assert tuple(reloaded.input_shape) == (None, 15, 64)
    assert tuple(reloaded.output_shape) == (None, 5)
    np.testing.assert_allclose(before, after, atol=1e-6)

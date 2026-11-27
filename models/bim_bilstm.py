"""Bidirectional LSTM sequence classifier for Bahasa Isyarat Malaysia (BIM).

Defines the canonical TensorFlow/Keras BiLSTM architecture, explicit build-time
and runtime tensor shape checks, and size/self-check utilities for Team 1.

Shared contract (from ``src/utils/config.py`` and ``data/bim_dictionary.json``):
    - Input tensor:  ``float32`` with shape ``(batch_size, sequence_length, feature_dim)``
                     (default ``(batch_size, 30, 1662)``).
    - Output tensor: ``float32`` class probabilities with shape ``(batch_size, num_classes)``
                     ordered identically to ``data/bim_dictionary.json``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

# Allow running this file directly (`python models/bim_bilstm.py`) as well as
# importing it as a package (`from models.bim_bilstm import build_bim_bilstm`).
if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from src.utils import config


def _import_keras():
    """Import TensorFlow Keras lazily so config/shape helpers stay testable."""
    from tensorflow import keras  # pylint: disable=import-outside-toplevel

    return keras


def load_num_classes_from_dictionary(
    dictionary_path: Path | str = config.DICTIONARY_PATH,
) -> int:
    """Return the number of BIM classes defined in ``bim_dictionary.json``.

    Validates that entries are present and have unique ``id`` values so the
    output layer size can never silently drift from the shared vocabulary.
    """
    path = Path(dictionary_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"BIM dictionary not found at '{path}'. Pass num_classes explicitly "
            "or ensure data/bim_dictionary.json exists."
        )

    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    entries = payload.get("entries")
    if not isinstance(entries, list) or len(entries) < 2:
        raise ValueError(
            f"Expected at least 2 vocabulary entries in '{path}', "
            f"got {0 if not isinstance(entries, list) else len(entries)}."
        )

    ids = [entry.get("id") for entry in entries if isinstance(entry, dict)]
    if len(ids) != len(entries) or any(not isinstance(item, str) or not item for item in ids):
        raise ValueError(f"Every entry in '{path}' must have a non-empty string 'id'.")
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate class IDs found in '{path}'.")

    return len(entries)


@dataclass(frozen=True)
class BiLSTMConfig:
    """Validated hyperparameter configuration for the BIM BiLSTM classifier."""

    sequence_length: int = config.SEQUENCE_LENGTH
    feature_dim: int = config.FEATURE_DIM
    num_classes: int = 25
    lstm_units: tuple[int, ...] = (64, 64)
    dense_units: tuple[int, ...] = (64,)
    projection_dim: int | None = None
    dropout_rate: float = 0.3
    recurrent_dropout: float = 0.0
    l2_reg: float = 1e-4
    model_name: str = "bim_bilstm_classifier"

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_length, int) or self.sequence_length <= 0:
            raise ValueError(
                f"sequence_length must be a positive integer, got {self.sequence_length!r}."
            )
        if not isinstance(self.feature_dim, int) or self.feature_dim <= 0:
            raise ValueError(
                f"feature_dim must be a positive integer, got {self.feature_dim!r}."
            )
        if not isinstance(self.num_classes, int) or self.num_classes < 2:
            raise ValueError(
                f"num_classes must be an integer >= 2, got {self.num_classes!r}."
            )
        if not self.lstm_units or any(
            not isinstance(units, int) or units <= 0 for units in self.lstm_units
        ):
            raise ValueError(
                f"lstm_units must be a non-empty tuple of positive integers, "
                f"got {self.lstm_units!r}."
            )
        if any(not isinstance(units, int) or units <= 0 for units in self.dense_units):
            raise ValueError(
                f"dense_units must contain only positive integers, got {self.dense_units!r}."
            )
        if self.projection_dim is not None and (
            not isinstance(self.projection_dim, int) or self.projection_dim <= 0
        ):
            raise ValueError(
                f"projection_dim must be None or a positive integer, "
                f"got {self.projection_dim!r}."
            )
        if not (0.0 <= self.dropout_rate < 1.0):
            raise ValueError(
                f"dropout_rate must be in [0.0, 1.0), got {self.dropout_rate!r}."
            )
        if not (0.0 <= self.recurrent_dropout < 1.0):
            raise ValueError(
                f"recurrent_dropout must be in [0.0, 1.0), got {self.recurrent_dropout!r}."
            )
        if self.l2_reg < 0.0:
            raise ValueError(f"l2_reg must be >= 0.0, got {self.l2_reg!r}.")
        if not isinstance(self.model_name, str) or not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration for training logs and model metadata."""
        data = asdict(self)
        data["lstm_units"] = list(self.lstm_units)
        data["dense_units"] = list(self.dense_units)
        return data


def _assert_symbolic_shape(
    tensor: Any,
    expected_shape: tuple[int | None, ...],
    stage_name: str,
) -> None:
    """Assert that a Keras symbolic tensor matches ``expected_shape``."""
    actual_shape = tuple(tensor.shape)
    if actual_shape != expected_shape:
        raise ValueError(
            f"Shape check failed at '{stage_name}': "
            f"expected {expected_shape}, got {actual_shape}."
        )


def build_bim_bilstm(
    sequence_length: int = config.SEQUENCE_LENGTH,
    feature_dim: int = config.FEATURE_DIM,
    num_classes: int | None = None,
    *,
    lstm_units: tuple[int, ...] = (64, 64),
    dense_units: tuple[int, ...] = (64,),
    projection_dim: int | None = None,
    dropout_rate: float = 0.3,
    recurrent_dropout: float = 0.0,
    l2_reg: float = 1e-4,
    model_name: str = "bim_bilstm_classifier",
    model_config: BiLSTMConfig | None = None,
):
    """Build and shape-verify the BIM Bidirectional LSTM classifier.

    Uses only standard Keras layers (no ``Lambda`` layers) so checkpoints saved
    in ``.keras`` format reload reliably in a fresh process without custom
    deserialization objects.

    Args:
        sequence_length: Number of frames per input window (default 30).
        feature_dim: Landmark vector size per frame (default 1662).
        num_classes: Output class count. Defaults to the entry count in
            ``data/bim_dictionary.json``.
        lstm_units: Hidden units per direction for each stacked BiLSTM block.
        dense_units: Hidden units for each dense layer in the classifier head.
        projection_dim: Optional per-frame dense projection size before the
            first BiLSTM block (useful for ablations or reducing weight size).
        dropout_rate: Dropout probability applied after Batch Normalization.
        recurrent_dropout: Recurrent state dropout inside each LSTM cell.
        l2_reg: L2 kernel regularization strength (0.0 disables L2).
        model_name: Descriptive name assigned to the ``keras.Model``.
        model_config: Optional pre-built ``BiLSTMConfig``; when supplied, its
            values take precedence over individual keyword arguments.

    Returns:
        An uncompiled ``keras.Model`` mapping
        ``(batch_size, sequence_length, feature_dim)`` -> ``(batch_size, num_classes)``.
    """
    if model_config is None:
        resolved_classes = (
            load_num_classes_from_dictionary() if num_classes is None else num_classes
        )
        cfg = BiLSTMConfig(
            sequence_length=sequence_length,
            feature_dim=feature_dim,
            num_classes=resolved_classes,
            lstm_units=tuple(lstm_units),
            dense_units=tuple(dense_units),
            projection_dim=projection_dim,
            dropout_rate=dropout_rate,
            recurrent_dropout=recurrent_dropout,
            l2_reg=l2_reg,
            model_name=model_name,
        )
    else:
        cfg = model_config

    keras = _import_keras()
    layers = keras.layers
    kernel_reg = keras.regularizers.L2(cfg.l2_reg) if cfg.l2_reg > 0.0 else None

    # 1. Input layer: (batch_size, sequence_length, feature_dim), float32
    inputs = keras.Input(
        shape=(cfg.sequence_length, cfg.feature_dim),
        dtype="float32",
        name="landmark_sequence_input",
    )
    _assert_symbolic_shape(
        inputs,
        (None, cfg.sequence_length, cfg.feature_dim),
        "landmark_sequence_input",
    )
    input_dtype = getattr(inputs.dtype, "name", str(inputs.dtype))
    if input_dtype != "float32":
        raise TypeError(
            f"Input tensor must have dtype float32, got {input_dtype!r}."
        )

    x = inputs

    # 2. Optional per-frame feature projection before temporal recurrence
    if cfg.projection_dim is not None:
        x = layers.Dense(
            units=cfg.projection_dim,
            activation="relu",
            kernel_regularizer=kernel_reg,
            name="frame_feature_projection",
        )(x)
        x = layers.BatchNormalization(momentum=0.9, name="frame_projection_bn")(x)
        x = layers.Dropout(rate=cfg.dropout_rate, name="frame_projection_dropout")(x)
        _assert_symbolic_shape(
            x,
            (None, cfg.sequence_length, cfg.projection_dim),
            "frame_projection_block",
        )

    # 3. Stacked Bidirectional LSTM blocks with BatchNorm and Dropout
    num_bilstm_blocks = len(cfg.lstm_units)
    for block_idx, units in enumerate(cfg.lstm_units, start=1):
        is_final_bilstm = block_idx == num_bilstm_blocks
        return_sequences = not is_final_bilstm

        lstm_layer = layers.LSTM(
            units=units,
            return_sequences=return_sequences,
            recurrent_dropout=cfg.recurrent_dropout,
            kernel_regularizer=kernel_reg,
            name=f"lstm_cell_{block_idx}",
        )
        x = layers.Bidirectional(
            lstm_layer,
            merge_mode="concat",
            name=f"bilstm_block_{block_idx}",
        )(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"bilstm_bn_{block_idx}")(x)
        x = layers.Dropout(rate=cfg.dropout_rate, name=f"bilstm_dropout_{block_idx}")(x)

        expected_bilstm_shape = (
            (None, cfg.sequence_length, 2 * units)
            if return_sequences
            else (None, 2 * units)
        )
        _assert_symbolic_shape(
            x,
            expected_bilstm_shape,
            f"bilstm_block_{block_idx}",
        )

    # 4. Dense classification head
    for head_idx, units in enumerate(cfg.dense_units, start=1):
        x = layers.Dense(
            units=units,
            activation="relu",
            kernel_regularizer=kernel_reg,
            name=f"classifier_dense_{head_idx}",
        )(x)
        x = layers.BatchNormalization(momentum=0.9, name=f"classifier_bn_{head_idx}")(x)
        x = layers.Dropout(
            rate=cfg.dropout_rate,
            name=f"classifier_dropout_{head_idx}",
        )(x)
        _assert_symbolic_shape(
            x,
            (None, units),
            f"classifier_dense_{head_idx}",
        )

    # 5. Softmax class-probability output (explicit float32 for numeric safety)
    probabilities = layers.Dense(
        units=cfg.num_classes,
        activation="softmax",
        dtype="float32",
        name="class_probabilities",
    )(x)
    _assert_symbolic_shape(
        probabilities,
        (None, cfg.num_classes),
        "class_probabilities",
    )

    model = keras.Model(
        inputs=inputs,
        outputs=probabilities,
        name=cfg.model_name,
    )

    # Final end-to-end model interface check
    if tuple(model.input_shape) != (None, cfg.sequence_length, cfg.feature_dim):
        raise ValueError(
            f"Built model input_shape {model.input_shape} does not match "
            f"expected {(None, cfg.sequence_length, cfg.feature_dim)}."
        )
    if tuple(model.output_shape) != (None, cfg.num_classes):
        raise ValueError(
            f"Built model output_shape {model.output_shape} does not match "
            f"expected {(None, cfg.num_classes)}."
        )

    return model


def validate_sequence_batch(
    inputs: Any,
    sequence_length: int = config.SEQUENCE_LENGTH,
    feature_dim: int = config.FEATURE_DIM,
    *,
    allow_single_sample: bool = False,
) -> np.ndarray:
    """Validate an input tensor/array against the BIM sequence contract.

    Checks rank, exact ``(batch_size, sequence_length, feature_dim)`` shape,
    ``float32`` dtype, and absence of NaN/Inf values. Zero-filled frames or
    missing landmark groups are valid and preserved unchanged.

    Args:
        inputs: NumPy array or TensorFlow tensor of landmark sequences.
        sequence_length: Expected number of frames per sequence.
        feature_dim: Expected feature dimension per frame.
        allow_single_sample: If True, accepts a single 2D sequence shaped
            ``(sequence_length, feature_dim)`` and adds a leading batch axis.

    Returns:
        Validated ``np.ndarray`` of dtype ``float32`` and shape
        ``(batch_size, sequence_length, feature_dim)``.
    """
    array = np.asarray(inputs)

    if array.dtype != np.float32:
        raise TypeError(
            f"Input sequences must have dtype float32, got {array.dtype}."
        )

    if allow_single_sample and array.ndim == 2:
        array = np.expand_dims(array, axis=0)

    if array.ndim != 3:
        expected_desc = (
            "(batch_size, sequence_length, feature_dim) or (sequence_length, feature_dim)"
            if allow_single_sample
            else "(batch_size, sequence_length, feature_dim)"
        )
        raise ValueError(
            f"Expected input tensor with shape {expected_desc}, got ndim={array.ndim} "
            f"with shape {array.shape}."
        )

    batch_size, seq_len, feat_dim = array.shape
    if batch_size < 1:
        raise ValueError(f"Batch size must be >= 1, got {batch_size}.")
    if seq_len != sequence_length or feat_dim != feature_dim:
        raise ValueError(
            f"Input tensor shape mismatch: expected (batch_size, {sequence_length}, "
            f"{feature_dim}), got {array.shape}."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError("Input sequence batch contains NaN or infinite values.")

    return array


def validate_probability_output(
    probabilities: Any,
    expected_batch_size: int,
    num_classes: int,
    *,
    atol: float = 1e-4,
) -> np.ndarray:
    """Validate model output probabilities against the prediction contract."""
    probs = np.asarray(probabilities)

    if probs.ndim != 2:
        raise ValueError(
            f"Expected 2D probability output (batch_size, num_classes), "
            f"got ndim={probs.ndim} with shape {probs.shape}."
        )
    if probs.shape != (expected_batch_size, num_classes):
        raise ValueError(
            f"Output probability shape mismatch: expected "
            f"{(expected_batch_size, num_classes)}, got {probs.shape}."
        )
    if not np.all(np.isfinite(probs)):
        raise ValueError("Model output probabilities contain NaN or infinite values.")
    if np.any(probs < -atol) or np.any(probs > 1.0 + atol):
        raise ValueError(
            f"Model output probabilities out of [0, 1] range: "
            f"min={probs.min():.6f}, max={probs.max():.6f}."
        )

    row_sums = probs.sum(axis=-1)
    if not np.allclose(row_sums, 1.0, atol=atol):
        max_err = float(np.max(np.abs(row_sums - 1.0)))
        raise ValueError(
            f"Probability rows do not sum to 1.0 within atol={atol} "
            f"(max error={max_err:.6f})."
        )

    return probs


def estimate_model_size_mb(model: Any) -> dict[str, float | int]:
    """Return parameter counts and approximate float32 weight size in MB."""
    total_params = int(model.count_params())
    trainable_params = int(
        sum(int(np.prod(weight.shape)) for weight in model.trainable_weights)
    )
    non_trainable_params = total_params - trainable_params
    weights_mb = (total_params * 4) / (1024 * 1024)
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
        "estimated_weights_mb": round(weights_mb, 3),
    }


def run_shape_self_check(
    model: Any,
    batch_size: int = 4,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Run an end-to-end dummy forward pass verifying shapes and invariants.

    Sample 0 is intentionally all zeros to confirm that completely missing
    landmarks / zero-padded sequences never produce NaN probabilities.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    _, seq_len, feat_dim = model.input_shape
    _, num_classes = model.output_shape

    rng = np.random.default_rng(seed)
    dummy_batch = rng.standard_normal(
        size=(batch_size, seq_len, feat_dim)
    ).astype(np.float32)
    dummy_batch[0] = 0.0  # Verify zero-filled missing-landmark resilience

    validated_inputs = validate_sequence_batch(
        dummy_batch,
        sequence_length=seq_len,
        feature_dim=feat_dim,
    )
    raw_outputs = model(validated_inputs, training=False)
    probs = validate_probability_output(
        raw_outputs.numpy() if hasattr(raw_outputs, "numpy") else raw_outputs,
        expected_batch_size=batch_size,
        num_classes=num_classes,
    )

    size_info = estimate_model_size_mb(model)
    max_row_sum_error = float(np.max(np.abs(probs.sum(axis=-1) - 1.0)))

    return {
        "model_name": model.name,
        "input_shape": tuple(validated_inputs.shape),
        "output_shape": tuple(probs.shape),
        "all_zero_sample_finite": bool(np.all(np.isfinite(probs[0]))),
        "max_row_sum_error": max_row_sum_error,
        **size_info,
    }


def _main() -> None:
    """Build the default model, print its summary, and run a shape self-check."""
    model = build_bim_bilstm()
    model.summary()
    report = run_shape_self_check(model)
    print("\nBIM BiLSTM shape self-check passed:")
    for key, value in report.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    _main()

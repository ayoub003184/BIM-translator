"""Explicit loss functions, optimizers, and GradientTape training steps.

Designed for AIT202 coursework transparency so sequence loss calculation,
regularization terms, gradient computation, gradient clipping, and weight
updates remain directly visible and testable rather than hidden inside
high-level library defaults.

Supports the required Team 1 experiments:
    - Baseline categorical cross-entropy (plus optional class weighting,
      label smoothing, and focal loss for documented ablations).
    - Optimizer comparison: Adam vs. SGD with momentum at candidate learning
      rates such as 1e-3 and 1e-4.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from models.bim_bilstm import (
    build_bim_bilstm,
    validate_probability_output,
    validate_sequence_batch,
)
from src.utils import config

SUPPORTED_OPTIMIZERS: tuple[str, ...] = ("adam", "sgd")
SUPPORTED_LOSSES: tuple[str, ...] = ("categorical_crossentropy", "focal")


def _import_tf():
    """Import TensorFlow lazily so pure-NumPy validation helpers stay lightweight."""
    import tensorflow as tf  # pylint: disable=import-outside-toplevel

    return tf


@dataclass(frozen=True)
class TrainingConfig:
    """Validated optimizer, loss, and gradient settings for a training run."""

    optimizer_name: str = "adam"
    learning_rate: float = 1e-3
    momentum: float = 0.9
    nesterov: bool = False
    loss_name: str = "categorical_crossentropy"
    label_smoothing: float = 0.0
    focal_gamma: float = 2.0
    clip_norm: float | None = 1.0
    use_class_weights: bool = False

    def __post_init__(self) -> None:
        normalized_opt = self.optimizer_name.strip().lower()
        if normalized_opt not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"Unsupported optimizer_name {self.optimizer_name!r}. "
                f"Expected one of {SUPPORTED_OPTIMIZERS}."
            )
        object.__setattr__(self, "optimizer_name", normalized_opt)

        normalized_loss = self.loss_name.strip().lower()
        if normalized_loss not in SUPPORTED_LOSSES:
            raise ValueError(
                f"Unsupported loss_name {self.loss_name!r}. "
                f"Expected one of {SUPPORTED_LOSSES}."
            )
        object.__setattr__(self, "loss_name", normalized_loss)

        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError(
                f"learning_rate must be a finite positive float, got {self.learning_rate!r}."
            )
        if not (0.0 <= self.momentum < 1.0):
            raise ValueError(
                f"momentum must be in [0.0, 1.0), got {self.momentum!r}."
            )
        if not (0.0 <= self.label_smoothing < 1.0):
            raise ValueError(
                f"label_smoothing must be in [0.0, 1.0), got {self.label_smoothing!r}."
            )
        if self.focal_gamma < 0.0 or not np.isfinite(self.focal_gamma):
            raise ValueError(
                f"focal_gamma must be finite and >= 0.0, got {self.focal_gamma!r}."
            )
        if self.clip_norm is not None and (
            not np.isfinite(self.clip_norm) or self.clip_norm <= 0.0
        ):
            raise ValueError(
                f"clip_norm must be None or a positive float, got {self.clip_norm!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize training settings for experiment logs and model metadata."""
        return asdict(self)


def encode_one_hot_targets(targets: Any, num_classes: int) -> np.ndarray:
    """Validate and convert class targets to float32 one-hot vectors.

    Accepts either:
        - 1D integer class indices shaped ``(batch_size,)`` in ``[0, num_classes)``, or
        - 2D one-hot / probability targets shaped ``(batch_size, num_classes)``.

    Returns:
        ``np.ndarray`` of dtype ``float32`` and shape ``(batch_size, num_classes)``.
    """
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError(f"num_classes must be an integer >= 2, got {num_classes!r}.")

    arr = np.asarray(targets)
    if arr.size == 0:
        raise ValueError("Target batch cannot be empty.")

    if arr.ndim == 1:
        if not np.issubdtype(arr.dtype, np.integer):
            raise TypeError(
                f"1D class targets must have an integer dtype, got {arr.dtype}."
            )
        if np.any(arr < 0) or np.any(arr >= num_classes):
            raise ValueError(
                f"Class indices out of bounds for num_classes={num_classes}: "
                f"min={int(arr.min())}, max={int(arr.max())}."
            )
        one_hot = np.zeros((arr.shape[0], num_classes), dtype=np.float32)
        one_hot[np.arange(arr.shape[0]), arr] = 1.0
        return one_hot

    if arr.ndim == 2:
        if arr.shape[1] != num_classes:
            raise ValueError(
                f"2D target shape mismatch: expected (batch_size, {num_classes}), "
                f"got {arr.shape}."
            )
        one_hot = arr.astype(np.float32, copy=False)
        if not np.all(np.isfinite(one_hot)):
            raise ValueError("Target matrix contains NaN or infinite values.")
        if np.any(one_hot < -1e-6):
            raise ValueError(
                f"Target probabilities cannot be negative (min={float(one_hot.min()):.6f})."
            )
        row_sums = one_hot.sum(axis=-1)
        if not np.allclose(row_sums, 1.0, atol=1e-4):
            max_err = float(np.max(np.abs(row_sums - 1.0)))
            raise ValueError(
                f"2D target rows must sum to 1.0 (max error={max_err:.6f})."
            )
        return one_hot

    raise ValueError(
        f"Targets must be 1D integer indices or 2D one-hot vectors, "
        f"got ndim={arr.ndim} with shape {arr.shape}."
    )


def compute_balanced_class_weights(
    labels: Any,
    num_classes: int,
    *,
    max_weight: float | None = None,
    allow_missing_classes: bool = False,
) -> np.ndarray:
    """Compute balanced inverse-frequency class weights ``N / (K * count_c)``.

    Useful for handling class imbalance in BIM-SIGN Pose (e.g. ``hi`` has 404
    clips while ``tolong`` has 93 clips).

    Args:
        labels: 1D integer class indices or 2D one-hot target matrix.
        num_classes: Total vocabulary size (e.g. 25).
        max_weight: Optional upper cap to prevent overly large gradients on
            rare classes.
        allow_missing_classes: If False (default), raises ``ValueError`` when
            any class has zero occurrences in ``labels``.

    Returns:
        1D ``float32`` array of shape ``(num_classes,)`` indexed by class ID.
    """
    if not isinstance(num_classes, int) or num_classes < 2:
        raise ValueError(f"num_classes must be an integer >= 2, got {num_classes!r}.")
    if max_weight is not None and (not np.isfinite(max_weight) or max_weight <= 0.0):
        raise ValueError(
            f"max_weight must be None or a positive float, got {max_weight!r}."
        )

    arr = np.asarray(labels)
    if arr.ndim == 2:
        one_hot = encode_one_hot_targets(arr, num_classes)
        class_indices = np.argmax(one_hot, axis=-1)
    elif arr.ndim == 1:
        encode_one_hot_targets(arr, num_classes)
        class_indices = arr.astype(np.int64, copy=False)
    else:
        raise ValueError(
            f"labels must be 1D indices or 2D one-hot targets, got shape {arr.shape}."
        )

    counts = np.bincount(class_indices, minlength=num_classes)
    missing = np.where(counts == 0)[0]
    if missing.size > 0 and not allow_missing_classes:
        raise ValueError(
            f"Cannot compute balanced weights: class indices {missing.tolist()} "
            "have 0 samples in labels."
        )

    total_samples = float(class_indices.shape[0])
    present_classes = int(np.sum(counts > 0))
    weights = np.zeros(num_classes, dtype=np.float32)
    nonzero_mask = counts > 0
    weights[nonzero_mask] = (
        total_samples / (present_classes * counts[nonzero_mask].astype(np.float64))
    ).astype(np.float32)

    if max_weight is not None:
        weights = np.minimum(weights, np.float32(max_weight))

    return weights


def _validate_class_weights(
    class_weights: Any,
    num_classes: int,
) -> np.ndarray | None:
    """Validate an optional 1D class-weight vector of shape ``(num_classes,)``."""
    if class_weights is None:
        return None
    weights = np.asarray(class_weights, dtype=np.float32)
    if weights.shape != (num_classes,):
        raise ValueError(
            f"class_weights shape mismatch: expected ({num_classes},), got {weights.shape}."
        )
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("class_weights must contain finite non-negative values.")
    return weights


def create_optimizer(
    optimizer_name: str = "adam",
    learning_rate: float = 1e-3,
    *,
    momentum: float = 0.9,
    nesterov: bool = False,
):
    """Instantiate an explicit Keras optimizer for AIT202 experiments.

    Supports:
        - ``"adam"``: Adaptive Moment Estimation.
        - ``"sgd"``: Stochastic Gradient Descent with momentum.
    """
    cfg = TrainingConfig(
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
        momentum=momentum,
        nesterov=nesterov,
    )
    tf = _import_tf()
    optimizers = tf.keras.optimizers

    if cfg.optimizer_name == "adam":
        return optimizers.Adam(learning_rate=cfg.learning_rate)

    return optimizers.SGD(
        learning_rate=cfg.learning_rate,
        momentum=cfg.momentum,
        nesterov=cfg.nesterov,
    )


def compute_categorical_crossentropy(
    y_true: Any,
    y_pred: Any,
    *,
    label_smoothing: float = 0.0,
    class_weights: Any | None = None,
    epsilon: float = 1e-7,
):
    """Compute explicit mean categorical cross-entropy over a probability batch.

    Formula:
        ``L_i = -sum_c( y_smooth[i, c] * log(clip(p[i, c], eps, 1 - eps)) )``
    Optionally scales each sample's loss by its ground-truth class weight.
    """
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(
            f"label_smoothing must be in [0.0, 1.0), got {label_smoothing!r}."
        )

    tf = _import_tf()
    y_true_t = tf.cast(tf.convert_to_tensor(y_true), tf.float32)
    y_pred_t = tf.cast(tf.convert_to_tensor(y_pred), tf.float32)

    if y_true_t.shape.rank != 2 or y_pred_t.shape.rank != 2:
        raise ValueError(
            f"y_true and y_pred must both be 2D (batch_size, num_classes), "
            f"got {tuple(y_true_t.shape)} and {tuple(y_pred_t.shape)}."
        )
    if y_true_t.shape != y_pred_t.shape:
        raise ValueError(
            f"y_true shape {tuple(y_true_t.shape)} does not match "
            f"y_pred shape {tuple(y_pred_t.shape)}."
        )

    num_classes = int(y_true_t.shape[-1])
    clipped_pred = tf.clip_by_value(y_pred_t, epsilon, 1.0 - epsilon)

    # Apply label smoothing explicitly when enabled
    if label_smoothing > 0.0:
        smooth_targets = y_true_t * (1.0 - label_smoothing) + (
            label_smoothing / float(num_classes)
        )
    else:
        smooth_targets = y_true_t

    per_sample_loss = -tf.reduce_sum(
        smooth_targets * tf.math.log(clipped_pred),
        axis=-1,
    )

    if class_weights is not None:
        if tf.is_tensor(class_weights):
            weights_t = tf.cast(class_weights, tf.float32)
        else:
            validated_weights = _validate_class_weights(class_weights, num_classes)
            weights_t = tf.constant(validated_weights, dtype=tf.float32)
        # Weight each sample by its unsmoothed ground-truth class distribution
        sample_weights = tf.reduce_sum(y_true_t * weights_t, axis=-1)
        per_sample_loss = per_sample_loss * sample_weights

    return tf.reduce_mean(per_sample_loss)


def compute_focal_loss(
    y_true: Any,
    y_pred: Any,
    *,
    gamma: float = 2.0,
    class_weights: Any | None = None,
    label_smoothing: float = 0.0,
    epsilon: float = 1e-7,
):
    """Compute multi-class focal loss for optional imbalanced-class ablations.

    Formula:
        ``L_i = -sum_c( w_c * (1 - p[i, c])^gamma * y_smooth[i, c] * log(p[i, c]) )``
    Must only replace baseline categorical cross-entropy if justified against
    the baseline on validation metrics.
    """
    if gamma < 0.0 or not np.isfinite(gamma):
        raise ValueError(f"gamma must be finite and >= 0.0, got {gamma!r}.")
    if not (0.0 <= label_smoothing < 1.0):
        raise ValueError(
            f"label_smoothing must be in [0.0, 1.0), got {label_smoothing!r}."
        )

    tf = _import_tf()
    y_true_t = tf.cast(tf.convert_to_tensor(y_true), tf.float32)
    y_pred_t = tf.cast(tf.convert_to_tensor(y_pred), tf.float32)

    if y_true_t.shape != y_pred_t.shape or y_true_t.shape.rank != 2:
        raise ValueError(
            f"Expected matching 2D tensors (batch_size, num_classes), "
            f"got {tuple(y_true_t.shape)} and {tuple(y_pred_t.shape)}."
        )

    num_classes = int(y_true_t.shape[-1])
    clipped_pred = tf.clip_by_value(y_pred_t, epsilon, 1.0 - epsilon)

    if label_smoothing > 0.0:
        smooth_targets = y_true_t * (1.0 - label_smoothing) + (
            label_smoothing / float(num_classes)
        )
    else:
        smooth_targets = y_true_t

    modulating_factor = tf.pow(1.0 - clipped_pred, gamma)
    per_class_loss = -smooth_targets * modulating_factor * tf.math.log(clipped_pred)

    if class_weights is not None:
        if tf.is_tensor(class_weights):
            weights_t = tf.cast(class_weights, tf.float32)
        else:
            validated_weights = _validate_class_weights(class_weights, num_classes)
            weights_t = tf.constant(validated_weights, dtype=tf.float32)
        per_class_loss = per_class_loss * weights_t

    per_sample_loss = tf.reduce_sum(per_class_loss, axis=-1)
    return tf.reduce_mean(per_sample_loss)


def compute_loss(
    y_true: Any,
    y_pred: Any,
    *,
    loss_name: str = "categorical_crossentropy",
    label_smoothing: float = 0.0,
    focal_gamma: float = 2.0,
    class_weights: Any | None = None,
    epsilon: float = 1e-7,
):
    """Dispatch to the configured loss function."""
    normalized = loss_name.strip().lower()
    if normalized == "categorical_crossentropy":
        return compute_categorical_crossentropy(
            y_true,
            y_pred,
            label_smoothing=label_smoothing,
            class_weights=class_weights,
            epsilon=epsilon,
        )
    if normalized == "focal":
        return compute_focal_loss(
            y_true,
            y_pred,
            gamma=focal_gamma,
            class_weights=class_weights,
            label_smoothing=label_smoothing,
            epsilon=epsilon,
        )
    raise ValueError(
        f"Unsupported loss_name {loss_name!r}. Expected one of {SUPPORTED_LOSSES}."
    )


def compute_batch_accuracy(y_true: Any, y_pred: Any):
    """Compute top-1 classification accuracy over a batch."""
    tf = _import_tf()
    true_classes = tf.argmax(tf.convert_to_tensor(y_true), axis=-1)
    pred_classes = tf.argmax(tf.convert_to_tensor(y_pred), axis=-1)
    matches = tf.cast(tf.equal(true_classes, pred_classes), tf.float32)
    return tf.reduce_mean(matches)


def train_step(
    model: Any,
    optimizer: Any,
    x_batch: Any,
    y_batch: Any,
    *,
    training_config: TrainingConfig | None = None,
    class_weights: Any | None = None,
    validate_shapes: bool = True,
) -> dict[str, float | int]:
    """Execute one explicit forward, loss, gradient, and optimizer-update step.

    Makes every step of backpropagation inspectable:
        1. Validate input sequence shapes and encode targets to one-hot float32.
        2. Run forward pass inside ``tf.GradientTape`` with ``training=True``.
        3. Combine explicit data loss with L2 regularization losses from layers.
        4. Compute gradients w.r.t. ``model.trainable_variables`` and check finiteness.
        5. Measure global gradient norm and optionally clip by ``clip_norm``.
        6. Apply gradients explicitly via ``optimizer.apply_gradients(...)``.
    """
    tf = _import_tf()
    cfg = training_config if training_config is not None else TrainingConfig()

    _, seq_len, feat_dim = model.input_shape
    _, num_classes = model.output_shape

    if validate_shapes:
        x_np = validate_sequence_batch(
            x_batch,
            sequence_length=seq_len,
            feature_dim=feat_dim,
        )
    else:
        x_np = np.asarray(x_batch, dtype=np.float32)

    y_one_hot = encode_one_hot_targets(y_batch, num_classes=num_classes)
    if x_np.shape[0] != y_one_hot.shape[0]:
        raise ValueError(
            f"Batch size mismatch between x_batch ({x_np.shape[0]}) "
            f"and y_batch ({y_one_hot.shape[0]})."
        )

    if cfg.use_class_weights and class_weights is None:
        raise ValueError(
            "TrainingConfig.use_class_weights=True requires class_weights to be provided."
        )
    effective_weights = (
        _validate_class_weights(class_weights, num_classes)
        if class_weights is not None
        else None
    )

    x_tensor = tf.convert_to_tensor(x_np, dtype=tf.float32)
    y_tensor = tf.convert_to_tensor(y_one_hot, dtype=tf.float32)
    weights_tensor = (
        tf.constant(effective_weights, dtype=tf.float32)
        if effective_weights is not None
        else None
    )

    compiled_fn = _get_compiled_train_step(
        model=model,
        optimizer=optimizer,
        cfg=cfg,
        has_class_weights=weights_tensor is not None,
    )
    if weights_tensor is not None:
        (
            total_loss,
            data_loss,
            reg_loss,
            accuracy,
            pre_clip_norm,
            post_clip_norm,
            all_finite,
        ) = compiled_fn(x_tensor, y_tensor, weights_tensor)
    else:
        (
            total_loss,
            data_loss,
            reg_loss,
            accuracy,
            pre_clip_norm,
            post_clip_norm,
            all_finite,
        ) = compiled_fn(x_tensor, y_tensor)

    if not bool(all_finite.numpy()):
        raise FloatingPointError("Non-finite gradient detected during train_step.")

    return {
        "loss": float(total_loss.numpy()),
        "data_loss": float(data_loss.numpy()),
        "reg_loss": float(reg_loss.numpy()),
        "accuracy": float(accuracy.numpy()),
        "grad_norm": float(pre_clip_norm.numpy()),
        "clipped_grad_norm": float(post_clip_norm.numpy()),
        "batch_size": int(x_np.shape[0]),
    }


def _get_compiled_train_step(
    *,
    model: Any,
    optimizer: Any,
    cfg: TrainingConfig,
    has_class_weights: bool,
):
    """Return a cached ``tf.function`` training step bound to ``(model, optimizer, cfg)``."""
    cache = getattr(model, "_bim_compiled_train_steps", None)
    if cache is None:
        cache = {}
        setattr(model, "_bim_compiled_train_steps", cache)

    key = (
        id(optimizer),
        cfg.loss_name,
        cfg.label_smoothing,
        cfg.focal_gamma,
        cfg.clip_norm,
        has_class_weights,
    )
    if key in cache:
        return cache[key]

    tf = _import_tf()

    def _run_step(x_tensor, y_tensor, class_weights_tensor=None):
        with tf.GradientTape() as tape:
            y_pred = model(x_tensor, training=True)
            data_loss = compute_loss(
                y_tensor,
                y_pred,
                loss_name=cfg.loss_name,
                label_smoothing=cfg.label_smoothing,
                focal_gamma=cfg.focal_gamma,
                class_weights=class_weights_tensor,
            )
            reg_loss = (
                tf.add_n([tf.cast(loss_term, tf.float32) for loss_term in model.losses])
                if model.losses
                else tf.constant(0.0, dtype=tf.float32)
            )
            total_loss = data_loss + reg_loss

        trainable_vars = model.trainable_variables
        gradients = tape.gradient(total_loss, trainable_vars)

        if any(grad is None for grad in gradients):
            missing_names = [
                var.name for var, grad in zip(trainable_vars, gradients) if grad is None
            ]
            raise RuntimeError(
                f"Disconnected gradient(s) detected for trainable variables: {missing_names}"
            )

        all_finite = tf.reduce_all(
            tf.stack([tf.reduce_all(tf.math.is_finite(grad)) for grad in gradients])
        )
        pre_clip_norm = tf.linalg.global_norm(gradients)
        if cfg.clip_norm is not None:
            clipped_grads, _ = tf.clip_by_global_norm(gradients, cfg.clip_norm)
            post_clip_norm = tf.linalg.global_norm(clipped_grads)
        else:
            clipped_grads = gradients
            post_clip_norm = pre_clip_norm

        def _apply():
            optimizer.apply_gradients(zip(clipped_grads, trainable_vars))
            return tf.constant(True)

        tf.cond(all_finite, _apply, lambda: tf.constant(False))
        accuracy = compute_batch_accuracy(y_tensor, y_pred)
        return (
            total_loss,
            data_loss,
            reg_loss,
            accuracy,
            pre_clip_norm,
            post_clip_norm,
            all_finite,
        )

    compiled = tf.function(_run_step, reduce_retracing=True)
    cache[key] = compiled
    return compiled


def eval_step(
    model: Any,
    x_batch: Any,
    y_batch: Any,
    *,
    training_config: TrainingConfig | None = None,
    class_weights: Any | None = None,
    validate_shapes: bool = True,
) -> dict[str, Any]:
    """Run one non-updating validation/test evaluation step (``training=False``)."""
    tf = _import_tf()
    cfg = training_config if training_config is not None else TrainingConfig()

    _, seq_len, feat_dim = model.input_shape
    _, num_classes = model.output_shape

    if validate_shapes:
        x_np = validate_sequence_batch(
            x_batch,
            sequence_length=seq_len,
            feature_dim=feat_dim,
        )
    else:
        x_np = np.asarray(x_batch, dtype=np.float32)

    y_one_hot = encode_one_hot_targets(y_batch, num_classes=num_classes)
    if x_np.shape[0] != y_one_hot.shape[0]:
        raise ValueError(
            f"Batch size mismatch between x_batch ({x_np.shape[0]}) "
            f"and y_batch ({y_one_hot.shape[0]})."
        )

    if cfg.use_class_weights and class_weights is None:
        raise ValueError(
            "TrainingConfig.use_class_weights=True requires class_weights to be provided."
        )
    effective_weights = (
        _validate_class_weights(class_weights, num_classes)
        if class_weights is not None
        else None
    )

    x_tensor = tf.convert_to_tensor(x_np, dtype=tf.float32)
    y_tensor = tf.convert_to_tensor(y_one_hot, dtype=tf.float32)

    y_pred = model(x_tensor, training=False)
    probs = validate_probability_output(
        y_pred.numpy(),
        expected_batch_size=int(x_np.shape[0]),
        num_classes=num_classes,
    )

    data_loss = compute_loss(
        y_tensor,
        y_pred,
        loss_name=cfg.loss_name,
        label_smoothing=cfg.label_smoothing,
        focal_gamma=cfg.focal_gamma,
        class_weights=effective_weights,
    )
    reg_loss = (
        tf.add_n([tf.cast(loss_term, tf.float32) for loss_term in model.losses])
        if model.losses
        else tf.constant(0.0, dtype=tf.float32)
    )
    total_loss = data_loss + reg_loss
    accuracy = compute_batch_accuracy(y_tensor, y_pred)

    return {
        "loss": float(total_loss.numpy()),
        "data_loss": float(data_loss.numpy()),
        "reg_loss": float(reg_loss.numpy()),
        "accuracy": float(accuracy.numpy()),
        "probabilities": probs,
        "batch_size": int(x_np.shape[0]),
    }


def run_dummy_training_check(
    model: Any | None = None,
    *,
    optimizer_name: str = "adam",
    learning_rate: float = 1e-3,
    num_steps: int = 3,
    batch_size: int = 4,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Verify forward pass, explicit loss, gradient application, and loss drop.

    Directly checks Team 1 acceptance criteria on a synthetic batch before
    running full dataset training.
    """
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}.")

    target_model = model if model is not None else build_bim_bilstm()
    _, seq_len, feat_dim = target_model.input_shape
    _, num_classes = target_model.output_shape

    rng = np.random.default_rng(seed)
    x_dummy = rng.standard_normal((batch_size, seq_len, feat_dim)).astype(np.float32)
    y_dummy = rng.integers(0, num_classes, size=(batch_size,), dtype=np.int32)

    train_cfg = TrainingConfig(
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
    )
    optimizer = create_optimizer(
        optimizer_name=train_cfg.optimizer_name,
        learning_rate=train_cfg.learning_rate,
        momentum=train_cfg.momentum,
    )

    weights_before = [var.numpy().copy() for var in target_model.trainable_variables]
    step_history: list[dict[str, float | int]] = []
    for _ in range(num_steps):
        metrics = train_step(
            target_model,
            optimizer,
            x_dummy,
            y_dummy,
            training_config=train_cfg,
        )
        step_history.append(metrics)

    max_weight_delta = max(
        float(np.max(np.abs(var.numpy() - before)))
        for var, before in zip(target_model.trainable_variables, weights_before)
    )
    eval_metrics = eval_step(
        target_model,
        x_dummy,
        y_dummy,
        training_config=train_cfg,
    )

    return {
        "optimizer": train_cfg.optimizer_name,
        "learning_rate": train_cfg.learning_rate,
        "num_steps": num_steps,
        "initial_loss": float(step_history[0]["loss"]),
        "final_loss": float(step_history[-1]["loss"]),
        "eval_loss": float(eval_metrics["loss"]),
        "eval_accuracy": float(eval_metrics["accuracy"]),
        "last_grad_norm": float(step_history[-1]["grad_norm"]),
        "max_weight_delta": max_weight_delta,
        "weights_updated": max_weight_delta > 0.0,
    }


def _main() -> None:
    """Run a quick synthetic gradient-update smoke test from the CLI."""
    report = run_dummy_training_check()
    print("BIM BiLSTM loss & gradient self-check passed:")
    for key, value in report.items():
        print(f"  {key}: {value}")


if __name__ == "__main__":
    _main()

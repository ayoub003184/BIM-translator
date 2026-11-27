"""Evaluation metrics, confusion matrix, plots, latency, and error analysis.

Produces the reproducible experimental evidence required by AIT202 and
``Team_1_Description.pdf`` under ``models/training_logs/``:
    - Overall accuracy, macro/weighted precision, recall, and F1
    - Per-class precision, recall, F1, and support
    - Confusion matrix (JSON, CSV, and optional PNG heatmap)
    - Training/validation loss and accuracy curves (PNG)
    - Honest failure analysis: weakest classes and top confused sign pairs
    - Single-sequence real-time inference latency benchmark (ms & FPS)
    - Multi-run experiment comparison table (Markdown + JSON)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[1]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from models.loss_and_gradients import TrainingConfig, eval_step
from src.utils import config
from src.utils.dataset_loader import iter_minibatches


def _build_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute a ``(num_classes, num_classes)`` integer confusion matrix."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for true_idx, pred_idx in zip(y_true, y_pred):
        cm[int(true_idx), int(pred_idx)] += 1
    return cm


def compute_classification_metrics(
    y_true: Any,
    y_pred_probs: Any,
    class_ids: list[str],
    *,
    top_confused_k: int = 10,
    weakest_k: int = 5,
) -> dict[str, Any]:
    """Compute overall, macro, weighted, per-class metrics, and error analysis."""
    true_arr = np.asarray(y_true, dtype=np.int64).reshape(-1)
    probs = np.asarray(y_pred_probs, dtype=np.float32)

    num_classes = len(class_ids)
    if num_classes < 2:
        raise ValueError(f"Expected at least 2 class_ids, got {num_classes}.")
    if probs.ndim != 2 or probs.shape != (true_arr.shape[0], num_classes):
        raise ValueError(
            f"y_pred_probs shape mismatch: expected ({true_arr.shape[0]}, {num_classes}), "
            f"got {probs.shape}."
        )
    if true_arr.size == 0:
        raise ValueError("Cannot compute metrics on an empty evaluation set.")
    if np.any(true_arr < 0) or np.any(true_arr >= num_classes):
        raise ValueError(
            f"y_true contains out-of-range class indices for num_classes={num_classes}."
        )

    pred_arr = np.argmax(probs, axis=-1)
    cm = _build_confusion_matrix(true_arr, pred_arr, num_classes)

    total_samples = int(true_arr.shape[0])
    overall_accuracy = float(np.mean(pred_arr == true_arr))

    per_class: list[dict[str, Any]] = []
    precisions: list[float] = []
    recalls: list[float] = []
    f1s: list[float] = []
    supports: list[int] = []

    for idx, cid in enumerate(class_ids):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (
            float(2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0.0
            else 0.0
        )

        per_class.append(
            {
                "class_index": idx,
                "class_id": cid,
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "f1": round(f1, 6),
                "support": support,
                "correct": tp,
            }
        )
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    support_arr = np.asarray(supports, dtype=np.float64)
    present_mask = support_arr > 0
    macro_precision = float(np.mean(np.asarray(precisions)[present_mask])) if np.any(present_mask) else 0.0
    macro_recall = float(np.mean(np.asarray(recalls)[present_mask])) if np.any(present_mask) else 0.0
    macro_f1 = float(np.mean(np.asarray(f1s)[present_mask])) if np.any(present_mask) else 0.0

    weights = support_arr / float(total_samples)
    weighted_precision = float(np.sum(np.asarray(precisions) * weights))
    weighted_recall = float(np.sum(np.asarray(recalls) * weights))
    weighted_f1 = float(np.sum(np.asarray(f1s) * weights))

    # Identify weakest classes (only among classes present in y_true)
    present_classes = [row for row in per_class if row["support"] > 0]
    weakest_classes = sorted(
        present_classes,
        key=lambda row: (row["f1"], row["recall"], row["class_id"]),
    )[:weakest_k]

    # Identify top off-diagonal confused pairs
    confused_pairs: list[dict[str, Any]] = []
    for true_idx in range(num_classes):
        row_total = int(cm[true_idx, :].sum())
        if row_total == 0:
            continue
        for pred_idx in range(num_classes):
            if true_idx == pred_idx:
                continue
            count = int(cm[true_idx, pred_idx])
            if count > 0:
                confused_pairs.append(
                    {
                        "true_class": class_ids[true_idx],
                        "predicted_class": class_ids[pred_idx],
                        "count": count,
                        "confusion_rate": round(float(count / row_total), 6),
                    }
                )
    confused_pairs.sort(
        key=lambda item: (-item["count"], -item["confusion_rate"], item["true_class"])
    )

    confidences = np.max(probs, axis=-1)
    correct_mask = pred_arr == true_arr
    mean_conf_correct = float(np.mean(confidences[correct_mask])) if np.any(correct_mask) else 0.0
    mean_conf_incorrect = float(np.mean(confidences[~correct_mask])) if np.any(~correct_mask) else 0.0

    return {
        "num_samples": total_samples,
        "num_classes": num_classes,
        "accuracy": round(overall_accuracy, 6),
        "macro_precision": round(macro_precision, 6),
        "macro_recall": round(macro_recall, 6),
        "macro_f1": round(macro_f1, 6),
        "weighted_precision": round(weighted_precision, 6),
        "weighted_recall": round(weighted_recall, 6),
        "weighted_f1": round(weighted_f1, 6),
        "mean_confidence_correct": round(mean_conf_correct, 6),
        "mean_confidence_incorrect": round(mean_conf_incorrect, 6),
        "per_class": per_class,
        "weakest_classes": weakest_classes,
        "top_confused_pairs": confused_pairs[:top_confused_k],
        "confusion_matrix": cm.tolist(),
    }


def evaluate_model_on_split(
    model: Any,
    X: np.ndarray,
    y: np.ndarray,
    class_ids: list[str],
    *,
    batch_size: int = 32,
    training_config: TrainingConfig | None = None,
    class_weights: Any | None = None,
) -> dict[str, Any]:
    """Evaluate a model across a dataset split using explicit ``eval_step`` batches."""
    if X.shape[0] == 0:
        raise ValueError("Cannot evaluate model on an empty split.")

    total_loss = 0.0
    total_data_loss = 0.0
    total_samples = 0
    prob_batches: list[np.ndarray] = []

    for x_batch, y_batch in iter_minibatches(X, y, batch_size=batch_size, shuffle=False):
        step_res = eval_step(
            model,
            x_batch,
            y_batch,
            training_config=training_config,
            class_weights=class_weights,
        )
        n = int(step_res["batch_size"])
        total_loss += float(step_res["loss"]) * n
        total_data_loss += float(step_res["data_loss"]) * n
        total_samples += n
        prob_batches.append(step_res["probabilities"])

    all_probs = np.concatenate(prob_batches, axis=0)
    metrics = compute_classification_metrics(y, all_probs, class_ids)
    metrics["loss"] = round(total_loss / total_samples, 6)
    metrics["data_loss"] = round(total_data_loss / total_samples, 6)
    return metrics


def benchmark_inference_latency(
    model: Any,
    *,
    sequence_length: int | None = None,
    feature_dim: int | None = None,
    num_warmup: int = 5,
    num_runs: int = 30,
    seed: int = config.RANDOM_SEED,
) -> dict[str, float | int]:
    """Measure real-time single-window ``(1, T, F)`` inference latency."""
    if num_runs < 1:
        raise ValueError(f"num_runs must be >= 1, got {num_runs}.")

    _, model_seq_len, model_feat_dim = model.input_shape
    seq_len = int(sequence_length if sequence_length is not None else model_seq_len)
    feat_dim = int(feature_dim if feature_dim is not None else model_feat_dim)

    rng = np.random.default_rng(seed)
    sample = rng.standard_normal((1, seq_len, feat_dim)).astype(np.float32)

    infer_fn = lambda s: model(s, training=False)
    try:
        import tensorflow as tf

        if isinstance(model, tf.Module):

            @tf.function(reduce_retracing=True)
            def _compiled_infer(s):
                return model(s, training=False)

            infer_fn = _compiled_infer
    except Exception:
        pass

    for _ in range(max(0, num_warmup)):
        out = infer_fn(sample)
        if hasattr(out, "numpy"):
            _ = out.numpy()

    timings_ms: list[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        out = infer_fn(sample)
        if hasattr(out, "numpy"):
            _ = out.numpy()
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "num_warmup": int(num_warmup),
        "num_runs": int(num_runs),
        "mean_ms": round(mean_ms, 3),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "min_ms": round(float(np.min(arr)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "approx_fps": round(1000.0 / mean_ms, 2) if mean_ms > 0.0 else 0.0,
    }


def save_confusion_matrix_csv(
    confusion_matrix: list[list[int]] | np.ndarray,
    class_ids: list[str],
    output_path: Path | str,
) -> Path:
    """Save a labeled confusion matrix CSV for spreadsheets and report tables."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cm = np.asarray(confusion_matrix, dtype=np.int64)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\predicted", *class_ids])
        for cid, row in zip(class_ids, cm):
            writer.writerow([cid, *[int(v) for v in row]])
    return path


def save_training_curves_plot(
    history: list[dict[str, Any]],
    output_path: Path | str,
    *,
    title_prefix: str = "BIM BiLSTM",
) -> Path | None:
    """Save loss and accuracy curves PNG (returns None if matplotlib is unavailable)."""
    if not history:
        return None
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    epochs = [int(item["epoch"]) for item in history]
    train_loss = [float(item["train_loss"]) for item in history]
    val_loss = [float(item["val_loss"]) for item in history]
    train_acc = [float(item["train_accuracy"]) for item in history]
    val_acc = [float(item["val_accuracy"]) for item in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Validation Loss")
    axes[0].set_title(f"{title_prefix} - Loss Curve")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_acc, marker="o", label="Train Accuracy")
    axes[1].plot(epochs, val_acc, marker="s", label="Validation Accuracy")
    axes[1].set_title(f"{title_prefix} - Accuracy Curve")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def save_confusion_matrix_plot(
    confusion_matrix: list[list[int]] | np.ndarray,
    class_ids: list[str],
    output_path: Path | str,
    *,
    title: str = "BIM BiLSTM Confusion Matrix",
) -> Path | None:
    """Save a confusion matrix heatmap PNG (returns None if matplotlib is unavailable)."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    cm = np.asarray(confusion_matrix, dtype=np.int64)
    size = max(8.0, len(class_ids) * 0.42)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_ids))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_ids, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_ids, fontsize=8)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)

    threshold = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j] > 0:
                ax.text(
                    j,
                    i,
                    str(int(cm[i, j])),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if cm[i, j] > threshold else "black",
                )

    fig.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def build_error_analysis_markdown(
    run_name: str,
    test_metrics: dict[str, Any],
    latency_report: dict[str, Any] | None = None,
) -> str:
    """Format an honest error-analysis summary highlighting weak and confused signs."""
    lines = [
        f"# Evaluation & Error Analysis — {run_name}",
        "",
        "## Overall Test Metrics",
        f"- **Samples:** {test_metrics['num_samples']}",
        f"- **Accuracy:** {test_metrics['accuracy']:.4f}",
        f"- **Macro F1:** {test_metrics['macro_f1']:.4f}",
        f"- **Weighted F1:** {test_metrics['weighted_f1']:.4f}",
        f"- **Mean Confidence (Correct):** {test_metrics['mean_confidence_correct']:.4f}",
        f"- **Mean Confidence (Incorrect):** {test_metrics['mean_confidence_incorrect']:.4f}",
    ]
    if "loss" in test_metrics:
        lines.append(f"- **Test Loss:** {test_metrics['loss']:.4f}")

    if latency_report:
        lines.extend(
            [
                "",
                "## Single-Sequence Inference Latency",
                f"- **Mean:** {latency_report['mean_ms']:.3f} ms ({latency_report['approx_fps']:.2f} FPS)",
                f"- **Median / P95:** {latency_report['median_ms']:.3f} ms / {latency_report['p95_ms']:.3f} ms",
            ]
        )

    lines.extend(
        [
            "",
            "## Weakest Classes (Lowest F1)",
            "| Class ID | Precision | Recall | F1 | Support |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in test_metrics.get("weakest_classes", []):
        lines.append(
            f"| `{row['class_id']}` | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {row['support']} |"
        )

    lines.extend(
        [
            "",
            "## Most Confused Sign Pairs",
        ]
    )
    confused = test_metrics.get("top_confused_pairs", [])
    if confused:
        lines.extend(
            [
                "| True Sign | Predicted Sign | Count | Confusion Rate |",
                "| :--- | :--- | :---: | :---: |",
            ]
        )
        for pair in confused:
            lines.append(
                f"| `{pair['true_class']}` | `{pair['predicted_class']}` | "
                f"{pair['count']} | {pair['confusion_rate']:.3f} |"
            )
    else:
        lines.append("No off-diagonal misclassifications recorded on this split.")

    return "\n".join(lines) + "\n"


def build_experiment_comparison_markdown(
    experiment_summaries: list[dict[str, Any]],
) -> str:
    """Create a Markdown comparison table across optimizer/LR/tuning runs."""
    lines = [
        "# Experiment Comparison Summary",
        "",
        "| Run Name | Optimizer | LR | Seq Len | Best Epoch | Val Loss | Val Acc | Val Macro F1 | Test Acc | Test Macro F1 | Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for exp in experiment_summaries:
        lines.append(
            f"| `{exp['run_name']}` | {exp['optimizer']} | {exp['learning_rate']:.0e} | "
            f"{exp['sequence_length']} | {exp['best_epoch']} | "
            f"{exp['best_val_loss']:.4f} | {exp['best_val_accuracy']:.4f} | "
            f"{exp['best_val_macro_f1']:.4f} | {exp['test_accuracy']:.4f} | "
            f"{exp['test_macro_f1']:.4f} | {exp.get('latency_mean_ms', 0.0):.2f} |"
        )
    return "\n".join(lines) + "\n"


def save_evaluation_artifacts(
    output_dir: Path | str,
    *,
    run_name: str,
    history: list[dict[str, Any]],
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    class_ids: list[str],
    split_report: dict[str, Any] | None = None,
    latency_report: dict[str, Any] | None = None,
    run_config: dict[str, Any] | None = None,
) -> dict[str, str | None]:
    """Persist logs, metrics, confusion matrix, plots, and error analysis."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    history_path = out_dir / "training_history.json"
    history_path.write_text(
        json.dumps(history, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    metrics_payload = {
        "run_name": run_name,
        "run_config": run_config or {},
        "validation": val_metrics,
        "test": test_metrics,
        "latency": latency_report or {},
        "split_report": split_report or {},
    }
    metrics_path = out_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    cm_csv_path = save_confusion_matrix_csv(
        test_metrics["confusion_matrix"],
        class_ids,
        out_dir / "confusion_matrix.csv",
    )

    error_md_path = out_dir / "error_analysis.md"
    error_md_path.write_text(
        build_error_analysis_markdown(run_name, test_metrics, latency_report),
        encoding="utf-8",
    )

    curves_plot = save_training_curves_plot(
        history,
        out_dir / "training_curves.png",
        title_prefix=run_name,
    )
    cm_plot = save_confusion_matrix_plot(
        test_metrics["confusion_matrix"],
        class_ids,
        out_dir / "confusion_matrix.png",
        title=f"{run_name} - Test Confusion Matrix",
    )

    return {
        "history_json": str(history_path),
        "metrics_json": str(metrics_path),
        "confusion_matrix_csv": str(cm_csv_path),
        "error_analysis_md": str(error_md_path),
        "training_curves_png": str(curves_plot) if curves_plot else None,
        "confusion_matrix_png": str(cm_plot) if cm_plot else None,
    }

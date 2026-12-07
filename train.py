"""Repeatable experiment runner and final training entry point for BIM BiLSTM.

Integrates Team 1 Member 1's network/gradient/export modules with Team 1
Member 2's sequence slicer, stratified group dataset loader, and evaluator.

Modes:
    - ``--mode single``:  Train one configured BiLSTM run, evaluate on
                          validation/test splits, and optionally export the
                          deployable model package to ``models/weights/``.
    - ``--mode compare``: Run the required AIT202 optimizer/LR comparison
                          (Adam vs. SGD with momentum at 1e-3 and 1e-4),
                          select the winning model by validation evidence,
                          export the best bundle, and write comparison logs
                          under ``models/training_logs/``.

Quick verification without the full dataset archive:
    python train.py --dry-run --mode single --epochs 2
    python train.py --dry-run --mode compare --epochs 2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.bim_bilstm import BiLSTMConfig, build_bim_bilstm
from models.evaluate import (
    benchmark_inference_latency,
    build_experiment_comparison_markdown,
    evaluate_model_on_split,
    save_evaluation_artifacts,
)
from models.export_package import export_model_package, verify_model_package
from models.loss_and_gradients import TrainingConfig, create_optimizer, train_step
from src.utils import config
from src.utils.dataset_loader import (
    DatasetSplit,
    generate_synthetic_dataset,
    iter_minibatches,
    load_dataset_splits,
)

DEFAULT_LOGS_DIR = config.PROJECT_ROOT / "models" / "training_logs"

REQUIRED_COMPARISON_SPECS: tuple[dict[str, Any], ...] = (
    {"run_name": "adam_lr1e-3", "optimizer_name": "adam", "learning_rate": 1e-3, "momentum": 0.9},
    {"run_name": "adam_lr1e-4", "optimizer_name": "adam", "learning_rate": 1e-4, "momentum": 0.9},
    {"run_name": "sgd_lr1e-3", "optimizer_name": "sgd", "learning_rate": 1e-3, "momentum": 0.9},
    {"run_name": "sgd_lr1e-4", "optimizer_name": "sgd", "learning_rate": 1e-4, "momentum": 0.9},
)


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and TensorFlow RNGs for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # pylint: disable=import-outside-toplevel

        tf.keras.utils.set_random_seed(seed)
    except Exception:
        pass


def get_git_revision() -> str:
    """Return short git commit hash when running inside a git repository."""
    try:
        output = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return output.strip() or "unspecified"
    except Exception:
        return "unspecified"


def _parse_int_tuple(raw: str) -> tuple[int, ...]:
    cleaned = raw.strip()
    if not cleaned:
        return ()
    return tuple(int(part.strip()) for part in cleaned.split(",") if part.strip())


def _augment_minibatch(x_batch: np.ndarray, rng: np.random.Generator,
                       preprocessing_config: dict | None = None) -> np.ndarray:
    """Apply scale, noise, transient dropout, and temporal-hold augmentation for live webcam parity."""
    bsz, seq_len, _ = x_batch.shape
    aug = x_batch.copy()
    # Missing hands are raw zeros BEFORE standardization, not standardized zeros.
    missing_hand = np.zeros(max(0, x_batch.shape[-1] - 1536), dtype=np.float32)
    metadata = preprocessing_config or {}
    if metadata.get("normalization") in ("zscore", "signer_zscore"):
        params = metadata["normalization_params"]
        mean = np.asarray(params["mean"], dtype=np.float32)
        std = np.asarray(params["std"], dtype=np.float32)
        safe_std = np.where(std < params.get("eps", 1e-6), 1.0, std)
        missing_hand = (-mean / safe_std)[1536:]
    nonzero_mask = (np.abs(aug) > 1e-6).astype(np.float32)

    # Random feature-amplitude scaling + sensor jitter
    scales = rng.uniform(0.92, 1.08, size=(bsz, 1, 1)).astype(np.float32)
    noise = rng.normal(0.0, 0.025, size=aug.shape).astype(np.float32) * nonzero_mask
    aug = aug * scales + noise

    for i in range(bsz):
        r = rng.random()
        if r < 0.35 and seq_len >= 8:
            # Speed/sub-window warp
            crop_len = int(rng.integers(max(6, int(seq_len * 0.78)), seq_len + 1))
            start = int(rng.integers(0, seq_len - crop_len + 1))
            idx = np.rint(np.linspace(start, start + crop_len - 1, seq_len)).astype(np.int64)
            aug[i] = aug[i, idx]
        elif r < 0.60 and seq_len >= 12:
            # Simulate live user holding the final pose for 4-8 extra frames at the end
            hold = int(rng.integers(4, 9))
            active_idx = np.rint(np.linspace(0, seq_len - 1, seq_len - hold)).astype(np.int64)
            tail_idx = np.full((hold,), seq_len - 1, dtype=np.int64)
            aug[i] = aug[i, np.concatenate([active_idx, tail_idx])]

        # Simulate 1-2 frame motion-blur hand dropout on 15% of sequences
        if rng.random() < 0.15 and seq_len >= 10:
            drop_t = int(rng.integers(2, seq_len - 2))
            aug[i, drop_t : drop_t + 2, 1536:] = missing_hand
    return aug.astype(np.float32, copy=False)


def run_single_experiment(
    *,
    run_name: str,
    train_split: DatasetSplit,
    val_split: DatasetSplit,
    test_split: DatasetSplit,
    dataset_metadata: dict[str, Any],
    model_config: BiLSTMConfig,
    training_config: TrainingConfig,
    epochs: int = 30,
    batch_size: int = 32,
    patience: int = 7,
    balanced_sampling: bool = False,
    augment: bool = False,
    seed: int = config.RANDOM_SEED,
    logs_dir: Path = DEFAULT_LOGS_DIR,
    latency_runs: int = 20,
) -> dict[str, Any]:
    """Train one BiLSTM model, select best weights by validation F1/loss, and log artifacts."""
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}.")

    set_global_seed(seed)
    class_ids = dataset_metadata["class_ids"]
    class_weights = (
        dataset_metadata["class_weights"] if training_config.use_class_weights else None
    )

    model = build_bim_bilstm(model_config=model_config)
    optimizer = create_optimizer(
        optimizer_name=training_config.optimizer_name,
        learning_rate=training_config.learning_rate,
        momentum=training_config.momentum,
        nesterov=training_config.nesterov,
    )

    history: list[dict[str, Any]] = []
    best_weights: list[np.ndarray] | None = None
    best_val_metrics: dict[str, Any] | None = None
    best_epoch = 0
    best_score: tuple[float, float, float] = (-1.0, -1.0, float("-inf"))
    epochs_without_improvement = 0
    # Keep an on-disk best checkpoint as well as the in-memory copy. Full
    # 117-class CPU training can be lengthy, so a terminal interruption should
    # not destroy every useful weight update completed so far.
    run_log_dir = Path(logs_dir) / run_name
    run_log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_log_dir / "best_checkpoint.weights.h5"

    for epoch in range(1, epochs + 1):
        epoch_loss_sum = 0.0
        epoch_acc_sum = 0.0
        epoch_grad_norms: list[float] = []
        seen_samples = 0

        aug_rng = np.random.default_rng(seed + epoch * 997)
        for x_batch, y_batch in iter_minibatches(
            train_split.X,
            train_split.y,
            batch_size=batch_size,
            shuffle=True,
            seed=seed + epoch,
            balanced_sampling=balanced_sampling,
        ):
            if augment:
                x_batch = _augment_minibatch(x_batch, aug_rng, dataset_metadata["preprocessing_config"])
            step_metrics = train_step(
                model,
                optimizer,
                x_batch,
                y_batch,
                training_config=training_config,
                class_weights=class_weights,
                validate_shapes=False,
            )
            n = int(step_metrics["batch_size"])
            epoch_loss_sum += float(step_metrics["loss"]) * n
            epoch_acc_sum += float(step_metrics["accuracy"]) * n
            epoch_grad_norms.append(float(step_metrics["grad_norm"]))
            seen_samples += n

        train_loss = epoch_loss_sum / max(seen_samples, 1)
        train_acc = epoch_acc_sum / max(seen_samples, 1)
        mean_grad_norm = float(np.mean(epoch_grad_norms)) if epoch_grad_norms else 0.0

        val_metrics = evaluate_model_on_split(
            model,
            val_split.X,
            val_split.y,
            class_ids,
            batch_size=batch_size,
            training_config=training_config,
            class_weights=class_weights,
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "train_accuracy": round(train_acc, 6),
                "mean_grad_norm": round(mean_grad_norm, 6),
                "val_loss": float(val_metrics["loss"]),
                "val_accuracy": float(val_metrics["accuracy"]),
                "val_macro_f1": float(val_metrics["macro_f1"]),
            }
        )

        # Checkpoint selection strictly by validation evidence (macro F1, accuracy, -loss)
        current_score = (
            float(val_metrics["macro_f1"]),
            float(val_metrics["accuracy"]),
            -float(val_metrics["loss"]),
        )
        if current_score > best_score:
            best_score = current_score
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_weights = [w.copy() for w in model.get_weights()]
            model.save_weights(checkpoint_path)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        print(
            f"[{run_name}] Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['accuracy']:.4f} "
            f"val_f1={val_metrics['macro_f1']:.4f} | grad_norm={mean_grad_norm:.3f}",
            flush=True,
        )

        if patience > 0 and epochs_without_improvement >= patience:
            print(
                f"[{run_name}] Early stopping triggered at epoch {epoch} "
                f"(best epoch: {best_epoch}).",
                flush=True,
            )
            break

    if best_weights is not None:
        model.set_weights(best_weights)

    final_val_metrics = best_val_metrics or evaluate_model_on_split(
        model,
        val_split.X,
        val_split.y,
        class_ids,
        batch_size=batch_size,
        training_config=training_config,
        class_weights=class_weights,
    )
    test_metrics = evaluate_model_on_split(
        model,
        test_split.X,
        test_split.y,
        class_ids,
        batch_size=batch_size,
        training_config=training_config,
        class_weights=class_weights,
    )
    latency_report = benchmark_inference_latency(
        model,
        sequence_length=model_config.sequence_length,
        feature_dim=model_config.feature_dim,
        num_warmup=min(3, latency_runs),
        num_runs=latency_runs,
        seed=seed,
    )

    run_cfg_payload = {
        "run_name": run_name,
        "seed": seed,
        "epochs_requested": epochs,
        "best_epoch": best_epoch,
        "batch_size": batch_size,
        "patience": patience,
        "balanced_sampling": balanced_sampling,
        "model_config": model_config.to_dict(),
        "training_config": training_config.to_dict(),
    }
    artifacts = save_evaluation_artifacts(
        run_log_dir,
        run_name=run_name,
        history=history,
        val_metrics=final_val_metrics,
        test_metrics=test_metrics,
        class_ids=class_ids,
        split_report=dataset_metadata["split_report"],
        latency_report=latency_report,
        run_config=run_cfg_payload,
    )

    summary = {
        "run_name": run_name,
        "optimizer": training_config.optimizer_name,
        "learning_rate": training_config.learning_rate,
        "sequence_length": model_config.sequence_length,
        "best_epoch": best_epoch,
        "best_val_loss": float(final_val_metrics["loss"]),
        "best_val_accuracy": float(final_val_metrics["accuracy"]),
        "best_val_macro_f1": float(final_val_metrics["macro_f1"]),
        "test_loss": float(test_metrics["loss"]),
        "test_accuracy": float(test_metrics["accuracy"]),
        "test_macro_f1": float(test_metrics["macro_f1"]),
        "latency_mean_ms": float(latency_report["mean_ms"]),
        "artifacts": artifacts,
        "best_checkpoint": str(checkpoint_path),
    }
    return {
        "model": model,
        "summary": summary,
        "val_metrics": final_val_metrics,
        "test_metrics": test_metrics,
        "latency_report": latency_report,
        "training_config": training_config,
        "model_config": model_config,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train, compare, evaluate, and export the BIM BiLSTM classifier."
    )
    parser.add_argument(
        "--mode",
        choices=("single", "compare"),
        default="single",
        help="'single' runs one configuration; 'compare' runs Adam & SGD at 1e-3 and 1e-4.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use a deterministic synthetic dataset to verify the full pipeline without raw keypoints.",
    )
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_KEYPOINTS_DIR)
    parser.add_argument("--use-presplit-dirs", action="store_true")
    parser.add_argument("--dictionary-path", type=Path, default=config.DICTIONARY_PATH)
    parser.add_argument("--output-model-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--logs-dir", type=Path, default=DEFAULT_LOGS_DIR)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--model-version", type=str, default="v1.0")
    parser.add_argument("--no-export", action="store_true")

    # Sequence & dataset parameters
    parser.add_argument("--sequence-length", type=int, default=config.SEQUENCE_LENGTH)
    parser.add_argument("--feature-dim", type=int, default=config.FEATURE_DIM)
    parser.add_argument("--pad-mode", choices=("zero", "edge"), default="zero")
    parser.add_argument("--trim-mode", choices=("uniform", "center", "tail"), default="uniform")
    parser.add_argument("--sliding-windows", action="store_true")
    parser.add_argument("--window-stride", type=int, default=15)
    parser.add_argument("--max-windows-per-clip", type=int, default=None)
    parser.add_argument("--max-samples-per-class", type=int, default=None)
    parser.add_argument("--holdout-self-signers", nargs="*", default=[],
                        help="Anonymous self-recorded signer IDs reserved entirely for test.")
    parser.add_argument(
        "--normalization",
        choices=("none", "zscore", "signer_zscore", "interaction_zscore"),
        default="none",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Apply lightweight spatial/noise augmentation to training minibatches.",
    )
    parser.add_argument("--balanced-sampling", action="store_true")

    # Model hyperparameters
    parser.add_argument("--lstm-units", type=str, default="64,64")
    parser.add_argument("--dense-units", type=str, default="64")
    parser.add_argument("--projection-dim", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--l2-reg", type=float, default=1e-4)

    # Optimizer & loss hyperparameters (single mode + shared defaults)
    parser.add_argument("--optimizer", choices=("adam", "sgd"), default="adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--loss", choices=("categorical_crossentropy", "focal"), default="categorical_crossentropy")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--clip-norm", type=float, default=1.0)
    parser.add_argument("--use-class-weights", action="store_true")

    # Loop settings
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--dry-run-samples-per-class", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = _parse_args(argv)
    set_global_seed(args.seed)

    if args.dry_run:
        train_split, val_split, test_split, metadata = generate_synthetic_dataset(
            samples_per_class=args.dry_run_samples_per_class,
            sequence_length=args.sequence_length,
            feature_dim=args.feature_dim,
            seed=args.seed,
            dictionary_path=args.dictionary_path,
        )
    else:
        train_split, val_split, test_split, metadata = load_dataset_splits(
            raw_dir=args.raw_dir,
            dictionary_path=args.dictionary_path,
            seed=args.seed,
            sequence_length=args.sequence_length,
            feature_dim=args.feature_dim,
            pad_mode=args.pad_mode,
            trim_mode=args.trim_mode,
            use_sliding_windows=args.sliding_windows,
            window_stride=args.window_stride,
            max_windows_per_clip=args.max_windows_per_clip,
            max_samples_per_class=args.max_samples_per_class,
            holdout_self_signers=set(args.holdout_self_signers),
            normalization=args.normalization,
            use_presplit_dirs=args.use_presplit_dirs,
        )

    print(
        f"Loaded splits: train={len(train_split)}, "
        f"validation={len(val_split)}, test={len(test_split)}, "
        f"classes={metadata['num_classes']}, "
        f"leakage_free={metadata['split_report']['leakage_check']['leakage_free']}",
        flush=True,
    )

    model_cfg = BiLSTMConfig(
        sequence_length=args.sequence_length,
        feature_dim=args.feature_dim,
        num_classes=metadata["num_classes"],
        lstm_units=_parse_int_tuple(args.lstm_units),
        dense_units=_parse_int_tuple(args.dense_units),
        projection_dim=args.projection_dim,
        dropout_rate=args.dropout,
        l2_reg=args.l2_reg,
    )

    if args.mode == "compare":
        specs = REQUIRED_COMPARISON_SPECS
    else:
        default_name = f"{args.optimizer}_lr{args.lr:.0e}_seq{args.sequence_length}"
        specs = (
            {
                "run_name": args.run_name or default_name,
                "optimizer_name": args.optimizer,
                "learning_rate": args.lr,
                "momentum": args.momentum,
            },
        )

    results: list[dict[str, Any]] = []
    for spec in specs:
        train_cfg = TrainingConfig(
            optimizer_name=spec["optimizer_name"],
            learning_rate=spec["learning_rate"],
            momentum=spec["momentum"],
            loss_name=args.loss,
            label_smoothing=args.label_smoothing,
            focal_gamma=args.focal_gamma,
            clip_norm=args.clip_norm if args.clip_norm > 0 else None,
            use_class_weights=args.use_class_weights,
        )
        run_res = run_single_experiment(
            run_name=spec["run_name"],
            train_split=train_split,
            val_split=val_split,
            test_split=test_split,
            dataset_metadata=metadata,
            model_config=model_cfg,
            training_config=train_cfg,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            balanced_sampling=args.balanced_sampling,
            augment=args.augment,
            seed=args.seed,
            logs_dir=args.logs_dir,
            latency_runs=5 if args.dry_run else 30,
        )
        results.append(run_res)

    # Select overall best candidate strictly by validation evidence
    best_result = max(
        results,
        key=lambda r: (
            r["summary"]["best_val_macro_f1"],
            r["summary"]["best_val_accuracy"],
            -r["summary"]["best_val_loss"],
        ),
    )

    summaries = [r["summary"] for r in results]
    args.logs_dir.mkdir(parents=True, exist_ok=True)
    comparison_md = build_experiment_comparison_markdown(summaries)
    (args.logs_dir / "experiment_comparison.md").write_text(
        comparison_md,
        encoding="utf-8",
    )
    (args.logs_dir / "experiment_comparison.json").write_text(
        json.dumps(
            {
                "best_run": best_result["summary"]["run_name"],
                "runs": summaries,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    export_manifest: dict[str, Any] | None = None
    verify_report: dict[str, Any] | None = None
    if not args.no_export:
        export_manifest = export_model_package(
            best_result["model"],
            output_dir=args.output_model_dir,
            dictionary_path=args.dictionary_path,
            preprocessing_config=metadata["preprocessing_config"],
            model_version=args.model_version,
            validation_metrics={
                "selected_run": best_result["summary"]["run_name"],
                "best_epoch": best_result["summary"]["best_epoch"],
                "val_loss": best_result["summary"]["best_val_loss"],
                "val_accuracy": best_result["summary"]["best_val_accuracy"],
                "val_macro_f1": best_result["summary"]["best_val_macro_f1"],
                "test_accuracy": best_result["summary"]["test_accuracy"],
                "test_macro_f1": best_result["summary"]["test_macro_f1"],
            },
            training_config={
                "model_config": best_result["model_config"].to_dict(),
                "training_config": best_result["training_config"].to_dict(),
                "seed": args.seed,
                "max_samples_per_class": args.max_samples_per_class,
                "holdout_self_signers": args.holdout_self_signers,
                "augment": args.augment,
            },
            code_revision=get_git_revision(),
        )
        verify_report = verify_model_package(
            args.output_model_dir,
            dictionary_path=args.dictionary_path,
            load_model=True,
            batch_size=2,
        )
        print(
            f"Exported best model '{best_result['summary']['run_name']}' to "
            f"{args.output_model_dir} ({export_manifest['total_size_mb']:.3f} MB, "
            f"checksums_valid={verify_report['checksums_valid']})."
        )

    return {
        "best_run": best_result["summary"],
        "all_runs": summaries,
        "export_manifest": export_manifest,
        "verify_report": verify_report,
    }


if __name__ == "__main__":
    main()

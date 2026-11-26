"""Standalone single-sequence inference example for Team 1 handoff verification.

Accepts one ``(30, 1662)`` float32 landmark sequence (either from a ``.npy``
file or a synthetic dummy tensor), runs the exported model package with exact
preprocessing parity, and returns the predicted class ID, Bahasa Malaysia
display label, confidence score, and measured latency in milliseconds.

Usage examples:
    python models/inference_demo.py --dummy
    python models/inference_demo.py --package-dir models/weights --sequence path/to/clip.npy
"""

from __future__ import annotations

import argparse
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

from models.bim_bilstm import (
    build_bim_bilstm,
    validate_probability_output,
    validate_sequence_batch,
)
from models.export_package import (
    apply_preprocessing,
    build_label_map_payload,
    build_preprocessing_payload,
    load_model_package,
)
from src.utils import config


def predict_single_sequence(
    sequence: Any,
    model: Any,
    label_map: dict[str, Any],
    preprocessing_config: dict[str, Any] | None = None,
    *,
    confidence_threshold: float | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Run timed inference on one ``(sequence_length, feature_dim)`` sequence.

    Args:
        sequence: 2D ``(T, F)`` or 3D ``(1, T, F)`` float32 landmark array.
        model: Loaded Keras BiLSTM model (or callable returning probabilities).
        label_map: Dictionary loaded from ``label_map.json``.
        preprocessing_config: Dictionary loaded from ``preprocessing.json``.
            If omitted, raw float32 validation is used without extra scaling.
        confidence_threshold: Threshold for ``passes_threshold``. Defaults to
            ``preprocessing_config`` or ``config.CONFIDENCE_THRESHOLD``.
        top_k: Number of highest-probability candidate classes to include.

    Returns:
        Prediction record aligned with ``PROJECT_CONTEXT.md``:
        ``class_index``, ``class_id``, ``label_ms``, ``confidence``,
        ``timestamp``, ``is_stable``, ``passes_threshold``, ``latency_ms``,
        and ``top_k``.
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")

    index_to_id = label_map.get("index_to_id")
    index_to_label_ms = label_map.get("index_to_label_ms")
    if not isinstance(index_to_id, list) or not isinstance(index_to_label_ms, list):
        raise ValueError(
            "label_map must contain 'index_to_id' and 'index_to_label_ms' lists."
        )
    if len(index_to_id) != len(index_to_label_ms) or len(index_to_id) < 2:
        raise ValueError("label_map class lists must be non-empty and equal length.")

    num_classes = len(index_to_id)

    if preprocessing_config is not None:
        batch = apply_preprocessing(
            sequence,
            preprocessing_config,
            allow_single_sample=True,
        )
        default_threshold = float(
            preprocessing_config.get("inference_defaults", {}).get(
                "confidence_threshold",
                config.CONFIDENCE_THRESHOLD,
            )
        )
    else:
        _, seq_len, feat_dim = model.input_shape
        batch = validate_sequence_batch(
            sequence,
            sequence_length=int(seq_len),
            feature_dim=int(feat_dim),
            allow_single_sample=True,
        )
        default_threshold = float(config.CONFIDENCE_THRESHOLD)

    if batch.shape[0] != 1:
        raise ValueError(
            f"predict_single_sequence expects exactly 1 sequence, got batch_size={batch.shape[0]}."
        )

    threshold = (
        float(confidence_threshold)
        if confidence_threshold is not None
        else default_threshold
    )

    start_sec = time.perf_counter()
    raw_output = model(batch, training=False)
    elapsed_ms = (time.perf_counter() - start_sec) * 1000.0

    probs_batch = validate_probability_output(
        raw_output.numpy() if hasattr(raw_output, "numpy") else raw_output,
        expected_batch_size=1,
        num_classes=num_classes,
    )
    probs = probs_batch[0]

    k = min(top_k, num_classes)
    ranked_indices = np.argsort(probs)[::-1][:k]
    best_idx = int(ranked_indices[0])
    best_conf = float(probs[best_idx])

    top_predictions = [
        {
            "class_index": int(idx),
            "class_id": index_to_id[int(idx)],
            "label_ms": index_to_label_ms[int(idx)],
            "confidence": round(float(probs[int(idx)]), 6),
        }
        for idx in ranked_indices
    ]

    return {
        "class_index": best_idx,
        "class_id": index_to_id[best_idx],
        "label_ms": index_to_label_ms[best_idx],
        "confidence": round(best_conf, 6),
        "timestamp": time.time(),
        "is_stable": False,
        "passes_threshold": bool(best_conf >= threshold),
        "confidence_threshold": threshold,
        "latency_ms": round(elapsed_ms, 3),
        "top_k": top_predictions,
    }


def _load_or_build_demo_bundle(
    package_dir: Path,
    allow_untrained_fallback: bool,
) -> tuple[Any, dict[str, Any], dict[str, Any], str]:
    """Load an exported model package, or build an untrained model in dummy mode."""
    manifest_path = package_dir / "package_manifest.json"
    if manifest_path.is_file():
        model, label_map, preprocessing, _ = load_model_package(
            package_dir,
            dictionary_path=config.DICTIONARY_PATH,
        )
        return model, label_map, preprocessing, f"exported package ({package_dir})"

    if not allow_untrained_fallback:
        raise FileNotFoundError(
            f"No exported model package found in '{package_dir}'. "
            "Export a trained model first or pass --dummy to test with an untrained BiLSTM."
        )

    model = build_bim_bilstm()
    label_map = build_label_map_payload(config.DICTIONARY_PATH)
    preprocessing = build_preprocessing_payload()
    return model, label_map, preprocessing, "untrained fallback BiLSTM (dummy check)"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run single-sequence BIM BiLSTM inference and timing check."
    )
    parser.add_argument(
        "--package-dir",
        type=Path,
        default=config.MODEL_DIR,
        help="Directory containing bim_bilstm.keras, label_map.json, preprocessing.json, and package_manifest.json.",
    )
    parser.add_argument(
        "--sequence",
        type=Path,
        default=None,
        help="Path to a .npy file containing one (30, 1662) float32 landmark sequence.",
    )
    parser.add_argument(
        "--dummy",
        action="store_true",
        help="Generate a deterministic synthetic (30, 1662) sequence (and allow untrained model fallback if weights are not exported yet).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top predicted classes to display.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help="Random seed used when --dummy is enabled.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.sequence is None and not args.dummy:
        raise SystemExit(
            "Specify --sequence <path/to/clip.npy> or pass --dummy for a synthetic sequence check."
        )

    model, label_map, preprocessing, source_desc = _load_or_build_demo_bundle(
        args.package_dir,
        allow_untrained_fallback=args.dummy,
    )

    if args.sequence is not None:
        sequence = np.load(args.sequence).astype(np.float32, copy=False)
    else:
        rng = np.random.default_rng(args.seed)
        seq_len = int(preprocessing["sequence_length"])
        feat_dim = int(preprocessing["feature_dim"])
        sequence = rng.standard_normal((seq_len, feat_dim)).astype(np.float32)

    result = predict_single_sequence(
        sequence=sequence,
        model=model,
        label_map=label_map,
        preprocessing_config=preprocessing,
        top_k=args.top_k,
    )
    print(f"Model source: {source_desc}")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Tune validation confidence and persist live-inference settings.

The BIM-SIGN Pose data contains isolated clips, so confidence can be selected
from the validation split directly. Temporal stability cannot be learned from
single predictions; the script records and validates the conservative live rule
(4 of 5 by default) alongside the measured confidence operating point.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.export_package import (
    PACKAGE_MANIFEST_FILENAME,
    compute_file_sha256,
    load_model_package,
)
from src.utils import config
from src.utils.dataset_loader import discover_clips_in_dir, stratified_group_split


def threshold_table(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    thresholds: np.ndarray,
) -> list[dict[str, float | int]]:
    predicted = np.argmax(probabilities, axis=1)
    confidence = np.max(probabilities, axis=1)
    correct = predicted == y_true
    rows: list[dict[str, float | int]] = []
    total = max(len(y_true), 1)
    for threshold in thresholds:
        accepted = confidence >= threshold
        accepted_count = int(np.sum(accepted))
        accepted_correct = int(np.sum(correct & accepted))
        precision = accepted_correct / accepted_count if accepted_count else 0.0
        coverage = accepted_count / total
        harmonic = (
            2.0 * precision * coverage / (precision + coverage)
            if precision + coverage > 0
            else 0.0
        )
        rows.append(
            {
                "threshold": round(float(threshold), 4),
                "accepted": accepted_count,
                "accepted_correct": accepted_correct,
                "precision": round(float(precision), 6),
                "coverage": round(float(coverage), 6),
                "precision_coverage_hmean": round(float(harmonic), 6),
            }
        )
    return rows


def choose_threshold(
    rows: list[dict[str, float | int]],
    *,
    target_precision: float,
) -> dict[str, float | int]:
    eligible = [row for row in rows if row["accepted"] and row["precision"] >= target_precision]
    if eligible:
        return max(eligible, key=lambda row: (row["coverage"], row["precision"]))
    return max(rows, key=lambda row: (row["precision_coverage_hmean"], row["precision"]))


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def update_package_metadata(
    package_dir: Path,
    preprocessing: dict,
    report: dict,
) -> None:
    preprocessing_path = package_dir / config.PREPROCESSING_PATH.name
    preprocessing["confidence_threshold"] = report["selected"]["threshold"]
    preprocessing["stability_window"] = report["stability_window"]
    preprocessing["stability_min_agree"] = report["stability_min_agree"]
    preprocessing["inference_defaults"] = {
        key: preprocessing[key] for key in
        ("confidence_threshold", "stability_window", "stability_min_agree")
    }
    preprocessing["inference_tuning_report"] = "inference_tuning.json"
    _write_json(preprocessing_path, preprocessing)

    report_path = package_dir / "inference_tuning.json"
    _write_json(report_path, report)

    manifest_path = package_dir / PACKAGE_MANIFEST_FILENAME
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = manifest["files"]["preprocessing"]
    record["size_bytes"] = preprocessing_path.stat().st_size
    record["size_mb"] = round(record["size_bytes"] / (1024 * 1024), 4)
    record["sha256"] = compute_file_sha256(preprocessing_path)
    tracked = ("model", "label_map", "preprocessing")
    total_bytes = sum(int(manifest["files"][key]["size_bytes"]) for key in tracked)
    manifest["total_size_bytes"] = total_bytes
    manifest["total_size_mb"] = round(total_bytes / (1024 * 1024), 4)
    manifest["inference_tuning"] = {
        "report": report_path.name,
        "selected_confidence_threshold": report["selected"]["threshold"],
        "stability_window": report["stability_window"],
        "stability_min_agree": report["stability_min_agree"],
    }
    _write_json(manifest_path, manifest)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_KEYPOINTS_DIR)
    parser.add_argument("--target-precision", type=float, default=0.95)
    parser.add_argument("--max-samples-per-class", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--stability-window", type=int, default=config.STABILITY_WINDOW)
    parser.add_argument("--stability-min-agree", type=int, default=config.STABILITY_MIN_AGREE)
    args = parser.parse_args()
    if not 0.0 < args.target_precision <= 1.0:
        raise SystemExit("--target-precision must be in (0, 1].")
    if not 1 <= args.stability_min_agree <= args.stability_window:
        raise SystemExit("Stability must satisfy 1 <= min-agree <= window.")

    model, _, preprocessing, manifest = load_model_package(
        args.package_dir,
        dictionary_path=config.DICTIONARY_PATH,
    )
    _, validation, _ = stratified_group_split(
        discover_clips_in_dir(args.raw_dir),
        seed=int(manifest.get("training_config", {}).get("seed", config.RANDOM_SEED)),
        max_samples_per_class=(args.max_samples_per_class if args.max_samples_per_class is not None
                               else manifest.get("training_config", {}).get("max_samples_per_class", 180)),
        holdout_self_signers=set(manifest.get("training_config", {}).get("holdout_self_signers", [])),
    )
    from scripts.audit_recognition import predict_records
    probabilities = predict_records(model, validation, preprocessing, args.batch_size)
    rows = threshold_table(
        np.array([rec.class_index for rec in validation]),
        probabilities,
        np.round(np.arange(0.50, 0.951, 0.01), 2),
    )
    selected = choose_threshold(rows, target_precision=args.target_precision)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_samples": len(validation),
        "target_precision": args.target_precision,
        "selected": selected,
        "stability_window": args.stability_window,
        "stability_min_agree": args.stability_min_agree,
        "stability_note": (
            "BIM-SIGN Pose provides isolated clips, not continuous prediction streams; "
            "the temporal rule remains a conservative live-demo setting."
        ),
        "operating_points": rows,
    }
    update_package_metadata(args.package_dir, preprocessing, report)
    print(
        "Selected confidence threshold "
        f"{selected['threshold']:.2f}: precision={selected['precision']:.3f}, "
        f"coverage={selected['coverage']:.3f} on {len(validation)} validation samples."
    )


if __name__ == "__main__":
    main()

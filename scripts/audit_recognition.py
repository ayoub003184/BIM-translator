"""Evaluate the deployed package on its original clip split using frozen statistics.

No fitting occurs here. --repair-package pins the verified legacy transform and
selects a confidence threshold on validation only; test is reported separately.
This is a clip-level benchmark, not evidence of unseen-signer webcam accuracy.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.export_package import (
    apply_preprocessing, load_model_package, normalize_signer_face_aware_experimental,
    signer_preprocessing_contract,
)
from scripts.tune_inference_thresholds import threshold_table, choose_threshold, update_package_metadata
from src.utils import config
from src.utils.dataset_loader import discover_clips_in_dir, stratified_group_split
from src.utils.model_adapter import _build_fast_infer
from src.vision.sequence_slicer import slice_sequence


def predict_records(model, records, preprocessing, batch_size=64, *, broken=False):
    """Stream raw clips through package statistics, never refit on evaluation data."""
    infer = _build_fast_infer(model)
    extra = preprocessing.get("extra", {})
    outputs = []
    for start in range(0, len(records), batch_size):
        raw = np.stack([
            slice_sequence(
                np.load(rec.path, allow_pickle=False),
                target_length=preprocessing["sequence_length"],
                feature_dim=preprocessing["feature_dim"],
                pad_mode=extra.get("pad_mode", "zero"),
                trim_mode=extra.get("trim_mode", "uniform"),
            ) for rec in records[start:start + batch_size]
        ])
        if broken:
            # Reproduce the previous mismatch for an apples-to-apples diagnostic.
            raw = normalize_signer_face_aware_experimental(raw)
            metadata = dict(preprocessing, normalization="zscore")
        else:
            metadata = preprocessing
        outputs.append(np.asarray(infer(apply_preprocessing(raw, metadata))))
    return np.concatenate(outputs)


def metrics(records, probabilities, class_ids, threshold):
    y = np.array([r.class_index for r in records])
    pred = probabilities.argmax(axis=1)
    matrix = np.zeros((len(class_ids), len(class_ids)), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    tp = np.diag(matrix)
    denom = matrix.sum(0) + matrix.sum(1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(len(class_ids)), where=denom > 0)
    per_class = [dict(class_id=c, samples=int(matrix[i].sum()), f1=float(f1[i]),
                      correct=int(tp[i])) for i, c in enumerate(class_ids)]
    return dict(samples=len(y), accuracy=float(np.mean(y == pred)),
                macro_f1=float(np.mean(f1)),
                accepted=threshold_table(y, probabilities, np.array([threshold]))[0],
                per_class=per_class)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-dir", type=Path, default=config.MODEL_DIR)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_KEYPOINTS_DIR)
    parser.add_argument("--max-samples-per-class", type=int, default=None)
    parser.add_argument("--target-precision", type=float, default=0.95)
    parser.add_argument("--compare-broken", action="store_true")
    parser.add_argument("--repair-package", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "models/training_logs/recognition_audit.json")
    args = parser.parse_args()
    model, labels, preproc, manifest = load_model_package(args.package_dir, dictionary_path=config.DICTIONARY_PATH)
    records = discover_clips_in_dir(args.raw_dir)
    cap = args.max_samples_per_class if args.max_samples_per_class is not None else manifest["training_config"].get("max_samples_per_class", 180)
    train, val, test = stratified_group_split(records, seed=int(manifest["training_config"]["seed"]),
                                             max_samples_per_class=cap,
                                             holdout_self_signers=set(manifest["training_config"].get("holdout_self_signers", [])))
    print(f"Frozen split: train={len(train)}, validation={len(val)}, test={len(test)}", flush=True)
    vp = predict_records(model, val, preproc)
    selected = choose_threshold(threshold_table(np.array([r.class_index for r in val]), vp,
                                               np.arange(0.50, 0.951, 0.01)),
                                target_precision=args.target_precision)
    tp = predict_records(model, test, preproc)
    class_ids = labels["index_to_id"]
    report = dict(created_at_utc=datetime.now(timezone.utc).isoformat(),
                  model_sha256=manifest["files"]["model"]["sha256"],
                  feature_transform=signer_preprocessing_contract(),
                  seed=manifest["training_config"]["seed"],
                  max_samples_per_class=cap,
                  split_unit="public clip; not signer-disjoint", target_precision=args.target_precision,
                  threshold_selected_on="validation only",
                  validation=metrics(val, vp, class_ids, selected["threshold"]),
                  test=metrics(test, tp, class_ids, selected["threshold"]),
                  split_paths={name: [str(r.path.relative_to(args.raw_dir)) for r in rows]
                               for name, rows in (("validation", val), ("test", test))})
    if args.compare_broken:
        bp = predict_records(model, test, preproc, broken=True)
        report["before_mismatched_preprocessing"] = metrics(test, bp, class_ids, .58)
    # Batch-one compiled model + preprocessing latency (warmup excluded).
    infer = _build_fast_infer(model)
    raw = np.load(test[0].path, allow_pickle=False)[None]
    for _ in range(3):
        np.asarray(infer(apply_preprocessing(raw, preproc)))
    timings = []
    for _ in range(30):
        start = time.perf_counter()
        np.asarray(infer(apply_preprocessing(raw, preproc)))
        timings.append((time.perf_counter() - start) * 1000)
    report["inference_ms_excluding_camera_extraction"] = dict(median=float(np.median(timings)), p95=float(np.percentile(timings, 95)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.repair_package:
        if report["validation"]["accuracy"] < .89 or report["test"]["accuracy"] < .89:
            raise SystemExit("Recovery gate failed; package metadata has not been changed.")
        preproc["feature_transform"] = signer_preprocessing_contract()
        preproc["recognition_mode"] = "completed_isolated_sign"
        tuning = dict(selected=selected, validation_samples=len(val), target_precision=args.target_precision,
                      stability_window=config.STABILITY_WINDOW, stability_min_agree=config.STABILITY_MIN_AGREE,
                      operating_points=threshold_table(np.array([r.class_index for r in val]), vp, np.arange(.5, .951, .01)),
                      created_at_utc=report["created_at_utc"],
                      note="Confidence calibrated on complete isolated validation clips. Streaming agreement is not calibrated.")
        update_package_metadata(args.package_dir, preproc, tuning)
        path = args.package_dir / "package_manifest.json"
        updated = json.loads(path.read_text(encoding="utf-8"))
        updated["validation_metrics"].update(val_accuracy=report["validation"]["accuracy"],
                                               test_accuracy=report["test"]["accuracy"],
                                               test_macro_f1=report["test"]["macro_f1"])
        updated["recognition_repair"] = dict(evaluated_at_utc=report["created_at_utc"],
                                             weights_changed=False, feature_transform=signer_preprocessing_contract())
        path.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    for name in ("before_mismatched_preprocessing", "validation", "test"):
        if name in report:
            m = report[name]
            print(f"{name}: accuracy={m['accuracy']:.4%}, macro-F1={m['macro_f1']:.4f}, accepted={m['accepted']}", flush=True)
    print(f"Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()

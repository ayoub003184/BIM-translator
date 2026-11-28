"""Deterministic dataset loading, stratified group splitting, and minibatching.

Implements Team 1's data-loading workstream:
    - Discovers ``.npy`` landmark sequences ordered identically to
      ``data/bim_dictionary.json`` (via ``src/utils/vocabulary.py``).
    - Distinguishes public BIM-SIGN Pose clips from optional self-recorded
      supplements (``self_<signer>_<session>_<nn>.npy``).
    - Performs deterministic class-stratified splitting with clip-level and
      self-recording session-level grouping so near-duplicate windows or
      same-session self recordings never leak across splits.
    - Supports train-only normalization (recorded in ``preprocessing.json``),
      balanced class-weight computation, class capping, balanced minibatch
      sampling, and structured split-integrity reporting.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Any, Iterator

import numpy as np

if __package__ in (None, ""):
    _PROJECT_ROOT = Path(__file__).resolve().parents[2]
    if str(_PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(_PROJECT_ROOT))

from models.export_package import (
    apply_preprocessing,
    build_preprocessing_payload,
    normalize_signer_centered,
    normalize_signer_interactions,
)
from models.loss_and_gradients import compute_balanced_class_weights
from src.utils import config
from src.utils.vocabulary import get_class_ids, get_id_to_index
from src.vision.sequence_slicer import slice_sequence, slice_sliding_windows

SELF_RECORDED_PATTERN = re.compile(
    r"^self_(?P<signer>[A-Za-z0-9-]+)_(?P<session>[A-Za-z0-9-]+)_(?P<index>\d+)$"
)
WINDOW_SUFFIX_PATTERN = re.compile(r"^(?P<base>.+?)_w\d+$")


@dataclass(frozen=True)
class ClipRecord:
    """Metadata describing one ``.npy`` landmark clip on disk."""

    path: Path
    class_id: str
    class_index: int
    clip_id: str
    group_id: str
    source: str  # "public" or "self_recorded"
    signer_id: str | None = None
    session_id: str | None = None


@dataclass
class DatasetSplit:
    """In-memory tensor split ready for training or evaluation."""

    name: str
    X: np.ndarray
    y: np.ndarray
    clip_ids: list[str]
    group_ids: list[str]
    sources: list[str]

    def __len__(self) -> int:
        return int(self.X.shape[0])


def parse_clip_provenance(path: Path, class_id: str) -> tuple[str, str, str, str | None, str | None]:
    """Infer ``(clip_id, group_id, source, signer_id, session_id)`` from filename.

    - Self-recorded clips follow ``self_<signer>_<session>_<nn>.npy`` and are
      grouped at the ``(signer, session)`` level so clips from one recording
      session never leak across train/val/test.
    - Public clips strip any ``_w<k>`` window suffix so all sliding windows
      from one source clip stay in the same split.
    """
    stem = path.stem
    win_match = WINDOW_SUFFIX_PATTERN.match(stem)
    base_stem = win_match.group("base") if win_match else stem

    self_match = SELF_RECORDED_PATTERN.match(base_stem)
    if self_match:
        signer = self_match.group("signer")
        session = self_match.group("session")
        group_id = f"self:{signer}:{session}"
        return base_stem, group_id, "self_recorded", signer, session

    group_id = f"public:{class_id}:{base_stem}"
    return base_stem, group_id, "public", None, None


def discover_clips_in_dir(
    root_dir: Path | str,
    dictionary_path: Path | str = config.DICTIONARY_PATH,
    *,
    exclude_clip_ids: set[str] | None = None,
) -> list[ClipRecord]:
    """Scan ``<root_dir>/<class_id>/*.npy`` in deterministic vocabulary order."""
    root = Path(root_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Keypoints directory not found: {root}")

    id_to_index = get_id_to_index(dictionary_path)
    excluded = set(exclude_clip_ids) if exclude_clip_ids else set()

    records: list[ClipRecord] = []
    for class_id, class_idx in id_to_index.items():
        class_dir = root / class_id
        if not class_dir.is_dir():
            continue
        for npy_path in sorted(class_dir.glob("*.npy")):
            clip_id, group_id, source, signer_id, session_id = parse_clip_provenance(
                npy_path,
                class_id,
            )
            if clip_id in excluded or npy_path.stem in excluded:
                continue
            records.append(
                ClipRecord(
                    path=npy_path,
                    class_id=class_id,
                    class_index=class_idx,
                    clip_id=clip_id,
                    group_id=group_id,
                    source=source,
                    signer_id=signer_id,
                    session_id=session_id,
                )
            )

    if not records:
        raise ValueError(
            f"No .npy clips matching '{dictionary_path}' were found under '{root}'."
        )
    return records


def verify_no_split_leakage(
    train_groups: list[str],
    val_groups: list[str],
    test_groups: list[str],
    *,
    train_clips: list[str] | None = None,
    val_clips: list[str] | None = None,
    test_clips: list[str] | None = None,
) -> dict[str, Any]:
    """Assert zero group_id (and clip_id) overlap across train/val/test splits."""
    tr_g, va_g, te_g = set(train_groups), set(val_groups), set(test_groups)
    overlaps = {
        "train_val_groups": sorted(tr_g & va_g),
        "train_test_groups": sorted(tr_g & te_g),
        "val_test_groups": sorted(va_g & te_g),
    }

    if train_clips is not None and val_clips is not None and test_clips is not None:
        tr_c, va_c, te_c = set(train_clips), set(val_clips), set(test_clips)
        overlaps["train_val_clips"] = sorted(tr_c & va_c)
        overlaps["train_test_clips"] = sorted(tr_c & te_c)
        overlaps["val_test_clips"] = sorted(va_c & te_c)

    leaked = {k: v for k, v in overlaps.items() if v}
    if leaked:
        summary = ", ".join(f"{k}={len(v)}" for k, v in leaked.items())
        raise ValueError(f"Data leakage detected across splits: {summary}")

    return {
        "leakage_free": True,
        "unique_train_groups": len(tr_g),
        "unique_val_groups": len(va_g),
        "unique_test_groups": len(te_g),
    }


def _allocate_group_counts(
    num_groups: int,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
) -> tuple[int, int, int]:
    """Compute integer (train, val, test) group counts preserving every split when possible."""
    if num_groups == 1:
        return 1, 0, 0
    if num_groups == 2:
        return 1, 1, 0

    n_val = max(1, int(round(num_groups * val_ratio))) if val_ratio > 0.0 else 0
    n_test = max(1, int(round(num_groups * test_ratio))) if test_ratio > 0.0 else 0

    # Ensure at least one group remains for training
    while n_val + n_test >= num_groups:
        if n_val >= n_test and n_val > 0:
            n_val -= 1
        elif n_test > 0:
            n_test -= 1
        else:
            break

    n_train = num_groups - n_val - n_test
    return n_train, n_val, n_test


def stratified_group_split(
    records: list[ClipRecord],
    *,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = config.RANDOM_SEED,
    max_samples_per_class: int | None = None,
    holdout_self_signers: set[str] | None = None,
) -> tuple[list[ClipRecord], list[ClipRecord], list[ClipRecord]]:
    """Deterministically split clip records by class without splitting any group.

    - All clips sharing a ``group_id`` stay in the same split (no clip or
      self-recording session leakage).
    - Optional ``max_samples_per_class`` caps over-represented classes (such as
      ``hi`` with 404 clips) deterministically using ``seed``.
    - Optional ``holdout_self_signers`` routes specified self-recorded signers
      strictly into ``test`` for realistic cross-signer evaluation.
    """
    if not records:
        raise ValueError("Cannot split an empty list of ClipRecord items.")
    ratio_sum = train_ratio + val_ratio + test_ratio
    if any(r < 0.0 for r in (train_ratio, val_ratio, test_ratio)) or not np.isclose(
        ratio_sum, 1.0, atol=1e-6
    ):
        raise ValueError(
            f"Split ratios must be non-negative and sum to 1.0, "
            f"got ({train_ratio}, {val_ratio}, {test_ratio})."
        )
    if max_samples_per_class is not None and max_samples_per_class < 3:
        raise ValueError(
            f"max_samples_per_class must be None or >= 3, got {max_samples_per_class!r}."
        )

    rng = np.random.default_rng(seed)
    holdout_signers = set(holdout_self_signers) if holdout_self_signers else set()

    train_records: list[ClipRecord] = []
    val_records: list[ClipRecord] = []
    test_records: list[ClipRecord] = []

    # Separate any explicitly held-out self-recorded signers directly into test
    remaining: list[ClipRecord] = []
    for rec in records:
        if rec.source == "self_recorded" and rec.signer_id in holdout_signers:
            test_records.append(rec)
        else:
            remaining.append(rec)

    # First handle self-recorded sessions globally (a session may contain multiple classes)
    self_by_group: dict[str, list[ClipRecord]] = defaultdict(list)
    public_by_class_group: dict[int, dict[str, list[ClipRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for rec in remaining:
        if rec.source == "self_recorded":
            self_by_group[rec.group_id].append(rec)
        else:
            public_by_class_group[rec.class_index][rec.group_id].append(rec)

    # Assign non-holdout self-recorded sessions atomically so a session never splits
    if self_by_group:
        session_keys = sorted(self_by_group.keys())
        rng.shuffle(session_keys)
        n_tr, n_va, _ = _allocate_group_counts(
            len(session_keys), train_ratio, val_ratio, test_ratio
        )
        for idx, gkey in enumerate(session_keys):
            if idx < n_tr:
                train_records.extend(self_by_group[gkey])
            elif idx < n_tr + n_va:
                val_records.extend(self_by_group[gkey])
            else:
                test_records.extend(self_by_group[gkey])

    # Stratified split for public clips per class
    for class_idx in sorted(public_by_class_group.keys()):
        group_map = public_by_class_group[class_idx]
        group_keys = sorted(group_map.keys())
        rng.shuffle(group_keys)

        if max_samples_per_class is not None and len(group_keys) > max_samples_per_class:
            group_keys = group_keys[:max_samples_per_class]

        n_tr, n_va, _ = _allocate_group_counts(
            len(group_keys), train_ratio, val_ratio, test_ratio
        )
        for idx, gkey in enumerate(group_keys):
            if idx < n_tr:
                train_records.extend(group_map[gkey])
            elif idx < n_tr + n_va:
                val_records.extend(group_map[gkey])
            else:
                test_records.extend(group_map[gkey])

    verify_no_split_leakage(
        [r.group_id for r in train_records],
        [r.group_id for r in val_records],
        [r.group_id for r in test_records],
        train_clips=[r.clip_id for r in train_records],
        val_clips=[r.clip_id for r in val_records],
        test_clips=[r.clip_id for r in test_records],
    )
    return train_records, val_records, test_records


def _materialize_split(
    name: str,
    records: list[ClipRecord],
    *,
    sequence_length: int,
    feature_dim: int,
    pad_mode: str,
    trim_mode: str,
    use_sliding_windows: bool,
    window_stride: int,
    max_windows_per_clip: int | None,
) -> DatasetSplit:
    """Load ``.npy`` files for one split and slice them into fixed-length tensors."""
    sequences: list[np.ndarray] = []
    labels: list[int] = []
    clip_ids: list[str] = []
    group_ids: list[str] = []
    sources: list[str] = []

    for rec in records:
        raw = np.load(rec.path)
        if use_sliding_windows:
            windows = slice_sliding_windows(
                raw,
                window_length=sequence_length,
                stride=window_stride,
                feature_dim=feature_dim,
                pad_mode=pad_mode,
                max_windows=max_windows_per_clip,
            )
        else:
            windows = [
                slice_sequence(
                    raw,
                    target_length=sequence_length,
                    feature_dim=feature_dim,
                    pad_mode=pad_mode,
                    trim_mode=trim_mode,
                )
            ]

        for window in windows:
            sequences.append(window)
            labels.append(rec.class_index)
            clip_ids.append(rec.clip_id)
            group_ids.append(rec.group_id)
            sources.append(rec.source)

    if sequences:
        X = np.ascontiguousarray(np.stack(sequences, axis=0), dtype=np.float32)
        y = np.asarray(labels, dtype=np.int32)
    else:
        X = np.empty((0, sequence_length, feature_dim), dtype=np.float32)
        y = np.empty((0,), dtype=np.int32)

    return DatasetSplit(
        name=name,
        X=X,
        y=y,
        clip_ids=clip_ids,
        group_ids=group_ids,
        sources=sources,
    )


def _fit_train_zscore_params(X_train: np.ndarray, eps: float = 1e-6) -> dict[str, Any]:
    """Compute per-feature mean and std strictly from training sequences."""
    if X_train.shape[0] == 0:
        raise ValueError("Cannot fit zscore statistics on an empty training set.")
    # Float64 accumulated moments without a multi-gigabyte float64 data copy.
    count = 0
    mean = np.zeros(X_train.shape[-1], dtype=np.float64)
    m2 = np.zeros_like(mean)
    for start in range(0, len(X_train), 64):
        chunk = X_train[start:start + 64].reshape(-1, X_train.shape[-1]).astype(np.float64)
        n = len(chunk)
        cm = chunk.mean(axis=0)
        delta = cm - mean
        m2 += ((chunk - cm) ** 2).sum(axis=0) + delta ** 2 * count * n / (count + n)
        mean += delta * n / (count + n)
        count += n
    std = np.sqrt(m2 / count).astype(np.float32)
    mean = mean.astype(np.float32)
    return {
        "mean": mean.tolist(),
        "std": std.tolist(),
        "eps": float(eps),
    }


def build_split_report(
    train_split: DatasetSplit,
    val_split: DatasetSplit,
    test_split: DatasetSplit,
    class_ids: list[str],
    *,
    seed: int,
    split_ratios: tuple[float, float, float],
    normalization: str,
    leakage_report: dict[str, Any],
) -> dict[str, Any]:
    """Build a JSON-serializable summary of class counts, balance, and split integrity."""
    num_classes = len(class_ids)
    train_counts = np.bincount(train_split.y, minlength=num_classes) if len(train_split) else np.zeros(num_classes, dtype=int)
    val_counts = np.bincount(val_split.y, minlength=num_classes) if len(val_split) else np.zeros(num_classes, dtype=int)
    test_counts = np.bincount(test_split.y, minlength=num_classes) if len(test_split) else np.zeros(num_classes, dtype=int)

    per_class: list[dict[str, Any]] = []
    for idx, cid in enumerate(class_ids):
        tr, va, te = int(train_counts[idx]), int(val_counts[idx]), int(test_counts[idx])
        per_class.append(
            {
                "class_index": idx,
                "class_id": cid,
                "train": tr,
                "validation": va,
                "test": te,
                "total": tr + va + te,
            }
        )

    nonzero_train = train_counts[train_counts > 0]
    imbalance_ratio = (
        round(float(nonzero_train.max() / nonzero_train.min()), 3)
        if nonzero_train.size > 0
        else 0.0
    )

    def _source_counts(split: DatasetSplit) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for src in split.sources:
            counts[src] += 1
        return dict(counts)

    return {
        "seed": int(seed),
        "split_ratios": {
            "train": float(split_ratios[0]),
            "validation": float(split_ratios[1]),
            "test": float(split_ratios[2]),
        },
        "normalization": normalization,
        "num_classes": num_classes,
        "totals": {
            "train": len(train_split),
            "validation": len(val_split),
            "test": len(test_split),
            "all": len(train_split) + len(val_split) + len(test_split),
        },
        "sources": {
            "train": _source_counts(train_split),
            "validation": _source_counts(val_split),
            "test": _source_counts(test_split),
        },
        "train_imbalance_ratio": imbalance_ratio,
        "leakage_check": leakage_report,
        "per_class_counts": per_class,
    }


def load_dataset_splits(
    raw_dir: Path | str = config.RAW_KEYPOINTS_DIR,
    dictionary_path: Path | str = config.DICTIONARY_PATH,
    *,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = config.RANDOM_SEED,
    sequence_length: int = config.SEQUENCE_LENGTH,
    feature_dim: int = config.FEATURE_DIM,
    pad_mode: str = "zero",
    trim_mode: str = "uniform",
    use_sliding_windows: bool = False,
    window_stride: int = 15,
    max_windows_per_clip: int | None = None,
    max_samples_per_class: int | None = None,
    holdout_self_signers: set[str] | None = None,
    exclude_clip_ids: set[str] | None = None,
    normalization: str = "none",
    use_presplit_dirs: bool = False,
    train_dir: Path | str = config.TRAIN_DIR,
    val_dir: Path | str = config.VALIDATION_DIR,
    test_dir: Path | str = config.TEST_DIR,
    max_class_weight: float | None = None,
) -> tuple[DatasetSplit, DatasetSplit, DatasetSplit, dict[str, Any]]:
    """Load, split, slice, normalize, and report train/validation/test datasets.

    Returns:
        ``(train_split, val_split, test_split, metadata)`` where ``metadata``
        contains ``split_report``, ``preprocessing_config``, ``class_weights``,
        and ``class_ids``.
    """
    class_ids = get_class_ids(dictionary_path)
    num_classes = len(class_ids)

    if use_presplit_dirs:
        train_recs = discover_clips_in_dir(
            train_dir, dictionary_path, exclude_clip_ids=exclude_clip_ids
        )
        val_recs = discover_clips_in_dir(
            val_dir, dictionary_path, exclude_clip_ids=exclude_clip_ids
        )
        test_recs = discover_clips_in_dir(
            test_dir, dictionary_path, exclude_clip_ids=exclude_clip_ids
        )
    else:
        all_records = discover_clips_in_dir(
            raw_dir,
            dictionary_path,
            exclude_clip_ids=exclude_clip_ids,
        )
        train_recs, val_recs, test_recs = stratified_group_split(
            all_records,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            seed=seed,
            max_samples_per_class=max_samples_per_class,
            holdout_self_signers=holdout_self_signers,
        )

    # Slice clips AFTER splitting so sliding windows from one clip never cross splits
    train_split = _materialize_split(
        "train",
        train_recs,
        sequence_length=sequence_length,
        feature_dim=feature_dim,
        pad_mode=pad_mode,
        trim_mode=trim_mode,
        use_sliding_windows=use_sliding_windows,
        window_stride=window_stride,
        max_windows_per_clip=max_windows_per_clip,
    )
    val_split = _materialize_split(
        "validation",
        val_recs,
        sequence_length=sequence_length,
        feature_dim=feature_dim,
        pad_mode=pad_mode,
        trim_mode=trim_mode,
        use_sliding_windows=False,
        window_stride=window_stride,
        max_windows_per_clip=None,
    )
    test_split = _materialize_split(
        "test",
        test_recs,
        sequence_length=sequence_length,
        feature_dim=feature_dim,
        pad_mode=pad_mode,
        trim_mode=trim_mode,
        use_sliding_windows=False,
        window_stride=window_stride,
        max_windows_per_clip=None,
    )

    leakage_report = verify_no_split_leakage(
        train_split.group_ids,
        val_split.group_ids,
        test_split.group_ids,
        train_clips=train_split.clip_ids,
        val_clips=val_split.clip_ids,
        test_clips=test_split.clip_ids,
    )

    norm_key = normalization.strip().lower()
    if norm_key in ("signer_zscore", "interaction_zscore"):
        transform = normalize_signer_interactions if norm_key == "interaction_zscore" else normalize_signer_centered
        centered_train = np.empty_like(train_split.X)
        for start in range(0, len(train_split), 64):
            centered_train[start:start + 64] = transform(train_split.X[start:start + 64])
        norm_params = _fit_train_zscore_params(centered_train)
    elif norm_key == "zscore":
        centered_train = None
        norm_params = _fit_train_zscore_params(train_split.X)
    else:
        centered_train = None
        norm_params = None

    preprocessing_config = build_preprocessing_payload(
        sequence_length=sequence_length,
        feature_dim=feature_dim,
        normalization=norm_key,
        normalization_params=norm_params,
        extra_metadata={
            "pad_mode": pad_mode,
            "trim_mode": trim_mode,
            "use_sliding_windows": bool(use_sliding_windows),
        },
    )

    if norm_key in ("signer_zscore", "interaction_zscore") and centered_train is not None and len(train_split) > 0:
        mean = np.asarray(norm_params["mean"], dtype=np.float32)
        std = np.asarray(norm_params["std"], dtype=np.float32)
        eps = np.float32(norm_params.get("eps", 1e-6))
        safe_std = np.where(std < eps, np.float32(1.0), std)
        train_split.X = ((centered_train - mean) / safe_std).astype(np.float32, copy=False)
        for split in (val_split, test_split):
            if len(split) > 0:
                split.X = apply_preprocessing(split.X, preprocessing_config)
    else:
        for split in (train_split, val_split, test_split):
            if len(split) > 0:
                split.X = apply_preprocessing(split.X, preprocessing_config)

    class_weights = compute_balanced_class_weights(
        train_split.y,
        num_classes=num_classes,
        max_weight=max_class_weight,
        allow_missing_classes=True,
    )
    split_report = build_split_report(
        train_split,
        val_split,
        test_split,
        class_ids,
        seed=seed,
        split_ratios=(train_ratio, val_ratio, test_ratio),
        normalization=norm_key,
        leakage_report=leakage_report,
    )

    metadata = {
        "class_ids": class_ids,
        "num_classes": num_classes,
        "preprocessing_config": preprocessing_config,
        "class_weights": class_weights,
        "split_report": split_report,
    }
    return train_split, val_split, test_split, metadata


def generate_synthetic_dataset(
    *,
    num_classes: int | None = None,
    samples_per_class: int = 10,
    sequence_length: int = config.SEQUENCE_LENGTH,
    feature_dim: int = config.FEATURE_DIM,
    seed: int = config.RANDOM_SEED,
    dictionary_path: Path | str = config.DICTIONARY_PATH,
) -> tuple[DatasetSplit, DatasetSplit, DatasetSplit, dict[str, Any]]:
    """Generate a deterministic synthetic dataset for dry-run pipeline verification."""
    if num_classes is None:
        class_ids = get_class_ids(dictionary_path)
        resolved_classes = len(class_ids)
    else:
        resolved_classes = int(num_classes)
        class_ids = [f"class_{i:02d}" for i in range(resolved_classes)]

    if samples_per_class < 3:
        raise ValueError(f"samples_per_class must be >= 3, got {samples_per_class}.")

    rng = np.random.default_rng(seed)
    # Give each class a distinct prototype signal so the BiLSTM can learn during dry-run
    prototypes = rng.standard_normal((resolved_classes, feature_dim)).astype(np.float32) * 0.5

    splits_data: dict[str, tuple[list[np.ndarray], list[int], list[str], list[str], list[str]]] = {
        "train": ([], [], [], [], []),
        "validation": ([], [], [], [], []),
        "test": ([], [], [], [], []),
    }

    n_tr, n_va, _ = _allocate_group_counts(samples_per_class, 0.80, 0.10, 0.10)
    for class_idx, cid in enumerate(class_ids):
        for sample_idx in range(samples_per_class):
            noise = rng.standard_normal((sequence_length, feature_dim)).astype(np.float32) * 0.15
            seq = (prototypes[class_idx][None, :] + noise).astype(np.float32)
            clip_id = f"synthetic_{cid}_{sample_idx:03d}"
            group_id = f"synthetic:{cid}:{sample_idx:03d}"

            if sample_idx < n_tr:
                target = splits_data["train"]
            elif sample_idx < n_tr + n_va:
                target = splits_data["validation"]
            else:
                target = splits_data["test"]

            target[0].append(seq)
            target[1].append(class_idx)
            target[2].append(clip_id)
            target[3].append(group_id)
            target[4].append("synthetic")

    def _to_split(name: str) -> DatasetSplit:
        xs, ys, cids, gids, srcs = splits_data[name]
        return DatasetSplit(
            name=name,
            X=np.ascontiguousarray(np.stack(xs, axis=0), dtype=np.float32),
            y=np.asarray(ys, dtype=np.int32),
            clip_ids=cids,
            group_ids=gids,
            sources=srcs,
        )

    train_split = _to_split("train")
    val_split = _to_split("validation")
    test_split = _to_split("test")

    leakage_report = verify_no_split_leakage(
        train_split.group_ids,
        val_split.group_ids,
        test_split.group_ids,
        train_clips=train_split.clip_ids,
        val_clips=val_split.clip_ids,
        test_clips=test_split.clip_ids,
    )
    preproc = build_preprocessing_payload(
        sequence_length=sequence_length,
        feature_dim=feature_dim,
        dataset_name="synthetic_dry_run",
    )
    class_weights = compute_balanced_class_weights(
        train_split.y,
        num_classes=resolved_classes,
    )
    split_report = build_split_report(
        train_split,
        val_split,
        test_split,
        class_ids,
        seed=seed,
        split_ratios=(0.80, 0.10, 0.10),
        normalization="none",
        leakage_report=leakage_report,
    )
    metadata = {
        "class_ids": class_ids,
        "num_classes": resolved_classes,
        "preprocessing_config": preproc,
        "class_weights": class_weights,
        "split_report": split_report,
    }
    return train_split, val_split, test_split, metadata


def iter_minibatches(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 32,
    *,
    shuffle: bool = True,
    seed: int | None = None,
    balanced_sampling: bool = False,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield deterministic ``(x_batch, y_batch)`` minibatches for training/eval.

    When ``balanced_sampling=True``, oversamples minority classes with
    replacement up to the majority class count so each epoch sees balanced
    class representation.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if X.shape[0] != y.shape[0]:
        raise ValueError(
            f"X and y sample counts do not match: {X.shape[0]} vs {y.shape[0]}."
        )
    if X.shape[0] == 0:
        return

    rng = np.random.default_rng(seed)

    if balanced_sampling:
        unique_classes = np.unique(y)
        class_indices = {int(c): np.where(y == c)[0] for c in unique_classes}
        target_per_class = max(len(idxs) for idxs in class_indices.values())
        sampled: list[np.ndarray] = []
        for c in sorted(class_indices.keys()):
            idxs = class_indices[c]
            if len(idxs) < target_per_class:
                extra = rng.choice(idxs, size=target_per_class - len(idxs), replace=True)
                sampled.append(np.concatenate([idxs, extra]))
            else:
                sampled.append(idxs)
        indices = np.concatenate(sampled)
        rng.shuffle(indices)
    else:
        indices = np.arange(X.shape[0], dtype=np.int64)
        if shuffle:
            rng.shuffle(indices)

    for start in range(0, len(indices), batch_size):
        batch_idx = indices[start : start + batch_size]
        yield X[batch_idx], y[batch_idx]

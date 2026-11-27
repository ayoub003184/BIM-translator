"""Convert BIM-SIGN pose archives/folders into the training directory.

The script accepts the official variable-length ``landmarks_full_1662`` ZIP,
the already-sliced 25-class ZIP, or one or more directories/ZIPs containing
``.npy`` arrays. It writes one standardized ``(30, 1662)`` float32 array per
source clip under ``data/keypoints/raw/<class_id>/``.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from io import BytesIO
from pathlib import Path, PurePosixPath
import sys
import zipfile

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import config
from src.utils.vocabulary import get_class_ids
from src.vision.sequence_slicer import slice_sequence


def excluded_ids(review_csv: Path | None) -> set[str]:
    if review_csv is None or not review_csv.is_file():
        return set()
    with review_csv.open("r", encoding="utf-8-sig", newline="") as handle:
        return {row["canonical_id"].strip() for row in csv.DictReader(handle)}


def infer_class_id(path: PurePosixPath, class_ids: tuple[str, ...]) -> str | None:
    for part in path.parts[:-1]:
        if part in class_ids:
            return part
    stem = path.stem
    for class_id in sorted(class_ids, key=len, reverse=True):
        if stem == class_id or stem.startswith(class_id + "_"):
            return class_id
    return None


def iter_arrays(source: Path):
    if source.is_dir():
        for path in sorted(source.rglob("*.npy")):
            yield PurePosixPath(path.relative_to(source).as_posix()), np.load(path, allow_pickle=False)
        return
    if not zipfile.is_zipfile(source):
        raise ValueError(f"Expected a directory or ZIP archive: {source}")
    with zipfile.ZipFile(source) as archive:
        # Do not call ZipFile.testzip() here: the official 7.2 GB archive
        # would be decompressed twice. Verify its published MD5 before this
        # step; each member is still CRC-checked when ZipFile.read() runs.
        for info in archive.infolist():
            if info.is_dir() or not info.filename.lower().endswith(".npy"):
                continue
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe archive path: {info.filename}")
            yield path, np.load(BytesIO(archive.read(info)), allow_pickle=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="+", type=Path)
    parser.add_argument("--output-dir", type=Path, default=config.RAW_KEYPOINTS_DIR)
    parser.add_argument("--review-candidates", type=Path, default=None)
    parser.add_argument("--pad-mode", choices=("zero", "edge"), default="zero")
    parser.add_argument("--trim-mode", choices=("uniform", "center", "tail"), default="uniform")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()

    class_ids = tuple(get_class_ids())
    excluded = excluded_ids(args.review_candidates)
    counts: Counter[str] = Counter()
    skipped = Counter()

    for source in args.sources:
        for archive_path, array in iter_arrays(source):
            class_id = infer_class_id(archive_path, class_ids)
            if class_id is None:
                skipped["unknown_class"] += 1
                continue
            canonical_id = archive_path.stem
            if canonical_id in excluded:
                skipped["review_candidate"] += 1
                continue
            try:
                standardized = slice_sequence(
                    array,
                    target_length=config.SEQUENCE_LENGTH,
                    feature_dim=config.FEATURE_DIM,
                    pad_mode=args.pad_mode,
                    trim_mode=args.trim_mode,
                )
            except (TypeError, ValueError):
                skipped["invalid_array"] += 1
                continue
            target = args.output_dir / class_id / f"{canonical_id}.npy"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, standardized.astype(np.float32, copy=False))
            counts[class_id] += 1
            prepared_total = sum(counts.values())
            if prepared_total % 500 == 0:
                print(f"Prepared {prepared_total} clips...", flush=True)

    missing = [class_id for class_id in class_ids if counts[class_id] == 0]
    print(f"Prepared {sum(counts.values())} clips across {len(counts)} classes in {args.output_dir}")
    for class_id in class_ids:
        print(f"{class_id:24} {counts[class_id]:4d}")
    print(f"Skipped: {dict(skipped)}")
    if missing:
        message = f"Missing {len(missing)} classes: {', '.join(missing)}"
        if args.allow_missing:
            print("WARNING:", message)
        else:
            raise SystemExit(message)


if __name__ == "__main__":
    main()

"""Recommended training entry point for the full 117-class BIM-SIGN model."""

from __future__ import annotations

import sys

from src.utils import config
from src.utils.vocabulary import get_class_ids
from train import main as train_main


def main() -> dict:
    class_ids = get_class_ids()
    if len(class_ids) != 117:
        raise SystemExit(f"Full training requires 117 dictionary classes, found {len(class_ids)}.")
    missing = [class_id for class_id in class_ids if not (config.RAW_KEYPOINTS_DIR / class_id).is_dir()]
    if missing:
        raise SystemExit(
            f"Training data is missing {len(missing)} class folders under "
            f"{config.RAW_KEYPOINTS_DIR}. Run scripts/prepare_bimsign_dataset.py first."
        )

    recommended = [
        "--mode", "single",
        "--raw-dir", str(config.RAW_KEYPOINTS_DIR),
        "--dictionary-path", str(config.DICTIONARY_PATH),
        "--model-version", "full117-v2",
        "--optimizer", "adam",
        "--lr", "1e-3",
        "--loss", "categorical_crossentropy",
        "--label-smoothing", "0.05",
        "--normalization", "signer_zscore",
        "--augment",
        "--use-class-weights",
        "--max-samples-per-class", "180",
        "--projection-dim", "256",
        "--lstm-units", "96,64",
        "--dense-units", "128",
        "--dropout", "0.35",
        "--epochs", "45",
        "--batch-size", "64",
        "--patience", "8",
    ]
    return train_main(recommended + sys.argv[1:])


if __name__ == "__main__":
    main()

"""Shared configuration for the whole project (maintainer: B / Team 2 leader).

Every path, threshold and size lives here. Other files import from this module
and never type their own absolute paths or magic numbers:

    from src.utils import config
    config.DICTIONARY_PATH

Values marked "agree with Team 1" may change after confirmation with Team 1.
The names will not change.
"""

from pathlib import Path

# Project root = the folder that contains main.py.
# config.py lives in <root>/src/utils/, so the root is two levels up.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------- Paths
DATA_DIR = PROJECT_ROOT / "data"
DICTIONARY_PATH = DATA_DIR / "bim_dictionary.json"
KEYPOINTS_DIR = DATA_DIR / "keypoints"
RAW_KEYPOINTS_DIR = KEYPOINTS_DIR / "raw"
TRAIN_DIR = KEYPOINTS_DIR / "train"
VALIDATION_DIR = KEYPOINTS_DIR / "validation"
TEST_DIR = KEYPOINTS_DIR / "test"

ASSETS_DIR = PROJECT_ROOT / "assets"
PREVIEW_DIR = ASSETS_DIR / "sign_previews"
ICON_DIR = ASSETS_DIR / "icons"

MODEL_DIR = PROJECT_ROOT / "models" / "weights"
MODEL_PATH = MODEL_DIR / "bim_bilstm.keras"            # agree with Team 1
LABEL_MAP_PATH = MODEL_DIR / "label_map.json"          # agree with Team 1
PREPROCESSING_PATH = MODEL_DIR / "preprocessing.json"  # agree with Team 1

# ------------------------------------------------ Landmarks and sequences
SEQUENCE_LENGTH = 30

POSE_LANDMARKS, POSE_VALUES = 33, 4    # x, y, z, visibility
FACE_LANDMARKS, FACE_VALUES = 468, 3   # x, y, z
HAND_LANDMARKS, HAND_VALUES = 21, 3    # x, y, z (per hand)

# 33*4 + 468*3 + 21*3 + 21*3 = 132 + 1404 + 63 + 63 = 1662
FEATURE_DIM = 1662                                             # agree with Team 1
LANDMARK_ORDER = ("pose", "face", "left_hand", "right_hand")   # agree with Team 1

# --------------------------------------------------- Dataset and splitting
DATASET_NAME = "TBD"                   # public dataset chosen by A
RANDOM_SEED = 42                       # agree with Team 1

# --------------------------------------------------- Real-time inference
CAMERA_INDEX = 0                       # may differ per computer (e.g. a Mac with an iPhone nearby)
CONFIDENCE_THRESHOLD = 0.80            # start value; tune on validation results
STABILITY_WINDOW = 5                   # agree with Team 1
STABILITY_MIN_AGREE = 4                # agree with Team 1
PREDICT_EVERY_N_FRAMES = 5             # run the model on every Nth extracted frame

# ---------------------------------------------- Speech, quiz and practice
TTS_COOLDOWN_SEC = 3.0
QUIZ_NUM_OPTIONS = 4
PRACTICE_COUNTDOWN_SEC = 3

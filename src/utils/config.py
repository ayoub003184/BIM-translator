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
DATASET_NAME = "BIM-SIGN Pose v1"
RANDOM_SEED = 42                       # agree with Team 1

# --------------------------------------------------- Real-time inference
CAMERA_INDEX = 0                       # may differ per computer (e.g. a Mac with an iPhone nearby)
# BIM-SIGN Pose clips were extracted from 16:9 video (face height/width ratio
# 2.15 in normalized coordinates). MediaPipe normalizes x by frame width and y
# by frame height, so live frames with another aspect (4:3 webcam, square
# preview clip) are rescaled vertically to this aspect before inference.
TRAINING_FRAME_ASPECT = 16.0 / 9.0
CONFIDENCE_THRESHOLD = 0.60            # start value; tuned on validation results in preprocessing.json
MINIMUM_CLASS_MARGIN = 0.08            # top-1 probability must separate from top-2
STABILITY_WINDOW = 4                   # sliding window over recent sequence predictions
STABILITY_MIN_AGREE = 3                # 3-of-4 agreement for responsive isolated-sign lock
MIN_SIGN_FRAMES = 14                   # minimum active gesture frames (~0.8s) before resampling to 30
NO_HANDS_RESET_FRAMES = 8              # tolerate short face-adjacent hand occlusions

# ---------------------------------------------- Speech, quiz and practice
TTS_COOLDOWN_SEC = 3.0
QUIZ_NUM_OPTIONS = 4
PRACTICE_COUNTDOWN_SEC = 3

MAX_SIGN_FRAMES = 240                  # reject overlong captures instead of classifying a tail
MAX_SIGN_SECONDS = 8.0

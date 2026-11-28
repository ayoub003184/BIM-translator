"""Optional team supplementary data-collection script for BIM-translator.

Records fixed-length keypoint sequences directly through ``LandmarkExtractor``
so live-collected supplements match the exact feature representation, landmark
order, dtype, and zero-fill policy defined in ``src/utils/config.py``.

Privacy & Storage Policy
------------------------
* Raw RGB video is NEVER saved to disk; only float32 keypoint `.npy` arrays are
  stored under ``data/keypoints/raw/<class_id>/``.
* Use anonymous signer IDs (e.g., ``S1``, ``S2``) rather than personal names.
* Output filenames use ``self_<signer>_<session>_<nn>.npy`` to keep self-recorded
  supplements strictly distinguishable from public dataset clips.
* Bulk `.npy` files must NOT be committed to Git (share externally with Team 1).

Recording Guidelines
--------------------
1. Framing: Center head-to-waist inside the on-screen guide box with clear room
   above the head and to both sides for full arm movement.
2. Lighting & Background: Use even front lighting and a plain, uncluttered
   background so MediaPipe Holistic reliably tracks both hands.
3. Hand Visibility: Keep signing hand(s) fully inside the frame; watch the live
   ``Hands`` status indicator before starting a clip.
4. Consent: Every participant must review and confirm informed consent before
   recording begins.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
import time
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from src.utils import config
from src.utils.vocabulary import get_class_ids, load_vocabulary
from src.vision.mediapipe_extractor import LandmarkExtractor
from src.vision.sign_capture import SignCapture, resample_complete_sign

SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9-]{1,16}$")

CONSENT_NOTICE = """
====================================================================
INFORMED CONSENT & RECORDING GUIDELINES (BIM-translator)
====================================================================
1. What is stored:
   - ONLY anonymized MediaPipe Holistic keypoint arrays (.npy, float32).
   - NO raw webcam video or RGB images are recorded or saved.
   - A small CSV manifest logs anonymous signer_id, session_id, class_id,
     timestamp, and hand-visibility ratio for dataset provenance.
2. Framing & Hand Visibility:
   - Sit centered in the green framing box (head to upper torso/waist).
   - Ensure even front lighting and keep both hands visible inside frame.
3. Controls during capture:
   - [SPACE] : Start countdown and record one clip
   - [D]     : Delete the most recently saved clip from this session
   - [Q]     : Quit cleanly
====================================================================
""".strip()


def _get_sequence_length() -> int:
    return int(getattr(config, "SEQUENCE_LENGTH", 30))


def _get_feature_dim() -> int:
    return int(getattr(config, "FEATURE_DIM", 1662))


def _get_raw_keypoints_dir() -> Path:
    for attr in ("RAW_KEYPOINTS_DIR", "KEYPOINTS_RAW_DIR", "RAW_DATA_DIR"):
        value = getattr(config, attr, None)
        if value is not None:
            return Path(value)
    dict_path = getattr(config, "DICTIONARY_PATH", None)
    if dict_path is not None:
        return Path(dict_path).resolve().parent / "keypoints" / "raw"
    return Path(__file__).resolve().parent / "data" / "keypoints" / "raw"


def _build_label_lookup() -> dict[str, str]:
    vocab = load_vocabulary()
    if isinstance(vocab, dict):
        return {
            str(k): str(v.get("label_ms", k)) if isinstance(v, dict) else str(k)
            for k, v in vocab.items()
        }
    return {
        str(entry["id"]): str(entry.get("label_ms", entry["id"]))
        for entry in vocab
    }


def _validate_token(name: str, value: str) -> str:
    cleaned = value.strip()
    if not SAFE_TOKEN_RE.match(cleaned):
        raise ValueError(
            f"Invalid {name} '{value}'. Use a short anonymous code "
            "(1-16 chars: letters, digits or '-', e.g., 'S1' or 's01')."
        )
    return cleaned


def _next_clip_index(class_dir: Path, signer: str, session: str) -> int:
    prefix = f"self_{signer}_{session}_"
    max_idx = 0
    if class_dir.exists():
        for path in class_dir.glob(f"{prefix}*.npy"):
            suffix = path.stem[len(prefix) :]
            if suffix.isdigit():
                max_idx = max(max_idx, int(suffix))
    return max_idx + 1


def _append_manifest_row(manifest_path: Path, row: dict[str, Any]) -> None:
    fieldnames = [
        "filename",
        "relative_path",
        "class_id",
        "signer_id",
        "session_id",
        "source",
        "num_frames",
        "feature_dim",
        "hand_visible_ratio",
        "consent_confirmed",
        "recorded_at_utc",
    ]
    file_exists = manifest_path.exists()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _draw_overlay(
    frame_bgr: np.ndarray,
    results: Any,
    *,
    class_id: str,
    label_ms: str,
    saved_count: int,
    target_clips: int,
    status_text: str,
    status_color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Draw pose and hand landmarks (skip 468 face mesh points for clean preview;
    # full 1662-dim vector still includes face landmarks during extraction).
    mp_drawing = mp.solutions.drawing_utils
    mp_holistic = mp.solutions.holistic
    if results is not None:
        if results.pose_landmarks is not None:
            mp_drawing.draw_landmarks(
                canvas, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS
            )
        if results.left_hand_landmarks is not None:
            mp_drawing.draw_landmarks(
                canvas, results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS
            )
        if results.right_hand_landmarks is not None:
            mp_drawing.draw_landmarks(
                canvas, results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS
            )

    # Framing guide box
    box_x1, box_y1 = int(w * 0.15), int(h * 0.08)
    box_x2, box_y2 = int(w * 0.85), int(h * 0.94)
    cv2.rectangle(canvas, (box_x1, box_y1), (box_x2, box_y2), (80, 200, 80), 2)

    # Hand visibility indicator
    left_ok = results is not None and results.left_hand_landmarks is not None
    right_ok = results is not None and results.right_hand_landmarks is not None
    hands_text = f"Hands: L={'OK' if left_ok else 'MISSING'} | R={'OK' if right_ok else 'MISSING'}"
    hands_color = (0, 220, 0) if (left_ok or right_ok) else (0, 140, 255)

    # Top banner
    cv2.rectangle(canvas, (0, 0), (w, 96), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        f"Class: {class_id} ({label_ms})   Clips: {saved_count}/{target_clips}",
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        canvas,
        hands_text,
        (14, 58),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        hands_color,
        2,
    )
    cv2.putText(
        canvas,
        status_text,
        (14, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        status_color,
        2,
    )

    # Bottom controls hint
    cv2.rectangle(canvas, (0, h - 32), (w, h), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        "[SPACE] Record clip   [D] Delete last clip   [Q] Quit   (No RGB video saved)",
        (14, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (210, 210, 210),
        1,
    )
    return canvas


def _record_single_clip(
    cap: cv2.VideoCapture,
    extractor: LandmarkExtractor,
    *,
    class_id: str,
    label_ms: str,
    saved_count: int,
    target_clips: int,
    countdown_sec: float,
    sequence_length: int,
    feature_dim: int,
    window_name: str,
) -> tuple[np.ndarray | None, float, bool]:
    """Capture one complete sign, then uniformly resample to ``sequence_length``.

    Returns ``(sequence_or_none, hand_visible_ratio, aborted)``.
    """
    # Countdown phase
    deadline = time.monotonic() + max(0.0, countdown_sec)
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if not ok:
            return None, 0.0, True
        _, results = extractor.extract(frame)
        remaining = max(0.1, deadline - time.monotonic())
        overlay = _draw_overlay(
            frame,
            results,
            class_id=class_id,
            label_ms=label_ms,
            saved_count=saved_count,
            target_clips=target_clips,
            status_text=f"GET READY... {remaining:.1f}s",
            status_color=(0, 215, 255),
        )
        cv2.imshow(window_name, overlay)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
            return None, 0.0, True

    # Capture phase
    capture = SignCapture()
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        ok, frame = cap.read()
        if not ok:
            return None, 0.0, True
        vector, results = extractor.extract(frame)
        if vector.shape != (feature_dim,) or vector.dtype != np.float32:
            raise RuntimeError(
                f"Unexpected extractor output: shape={vector.shape}, dtype={vector.dtype}"
            )
        has_hand = results is not None and (
            results.left_hand_landmarks is not None
            or results.right_hand_landmarks is not None
        )
        complete = capture.push(vector, has_hand, time.monotonic())
        overlay = _draw_overlay(
            frame,
            results,
            class_id=class_id,
            label_ms=label_ms,
            saved_count=saved_count,
            target_clips=target_clips,
            status_text=capture.status,
            status_color=(0, 60, 255),
        )
        cv2.imshow(window_name, overlay)
        if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
            return None, 0.0, True
        if complete is not None:
            hand_ratio = float(np.mean(np.any(complete[:, 1536:] != 0, axis=1)))
            return resample_complete_sign(complete, sequence_length), hand_ratio, False
    return None, 0.0, False


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect optional supplementary BIM keypoint sequences "
            "(saves float32 .npy keypoints only; never saves raw video)."
        )
    )
    parser.add_argument(
        "--list-classes",
        action="store_true",
        help="Print all valid vocabulary class IDs from bim_dictionary.json and exit.",
    )
    parser.add_argument(
        "--class-id",
        type=str,
        help="Target vocabulary class ID (lowercase snake_case, e.g., 'tolong').",
    )
    parser.add_argument(
        "--signer",
        type=str,
        default="S1",
        help="Anonymous signer ID (e.g., S1, S2). Do NOT use personal names.",
    )
    parser.add_argument(
        "--session",
        type=str,
        default="s01",
        help="Recording session identifier (e.g., s01, s02).",
    )
    parser.add_argument(
        "--clips",
        type=int,
        default=5,
        help="Number of clips to record in this run (default: 5).",
    )
    parser.add_argument(
        "--countdown",
        type=float,
        default=3.0,
        help="Countdown duration in seconds before each clip (default: 3.0).",
    )
    parser.add_argument(
        "--min-hand-ratio",
        type=float,
        default=0.30,
        help=(
            "Minimum fraction of frames requiring at least one visible hand to "
            "accept a clip (default: 0.30)."
        ),
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV webcam device index (default: 0).",
    )
    parser.add_argument(
        "--consent-confirmed",
        action="store_true",
        help="Skip interactive consent prompt when consent has already been obtained.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    class_ids = list(get_class_ids())
    labels = _build_label_lookup()

    if args.list_classes:
        print(f"Loaded {len(class_ids)} classes (FEATURE_DIM={_get_feature_dim()}, "
              f"SEQUENCE_LENGTH={_get_sequence_length()}):")
        for idx, cid in enumerate(class_ids):
            print(f"  [{idx:02d}] {cid:<16} -> {labels.get(cid, cid)}")
        return 0

    if not args.class_id:
        print("Error: --class-id is required (or pass --list-classes).", file=sys.stderr)
        return 2

    if args.class_id not in class_ids:
        print(
            f"Error: Unknown class_id '{args.class_id}'. "
            "Run with --list-classes to see valid vocabulary IDs.",
            file=sys.stderr,
        )
        return 2

    if args.clips <= 0:
        print("Error: --clips must be a positive integer.", file=sys.stderr)
        return 2

    signer = _validate_token("signer", args.signer)
    session = _validate_token("session", args.session)

    print(CONSENT_NOTICE)
    if not args.consent_confirmed:
        reply = input("Confirm participant informed consent to proceed? [y/N]: ").strip().lower()
        if reply not in ("y", "yes"):
            print("Recording cancelled (informed consent not confirmed).")
            return 0

    sequence_length = _get_sequence_length()
    feature_dim = _get_feature_dim()
    raw_root = _get_raw_keypoints_dir()
    class_dir = raw_root / args.class_id
    class_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = raw_root / "self_recording_metadata.csv"

    next_idx = _next_clip_index(class_dir, signer, session)
    label_ms = labels.get(args.class_id, args.class_id)
    window_name = "BIM Supplementary Collector"

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: Unable to open camera index {args.camera}.", file=sys.stderr)
        return 1

    saved_files: list[Path] = []
    status_text = "IDLE - Press SPACE when centered and hands are visible"
    status_color = (0, 255, 0)

    try:
        with LandmarkExtractor(static_image_mode=False) as extractor:
            while len(saved_files) < args.clips:
                ok, frame = cap.read()
                if not ok:
                    print("Error: Failed to read frame from webcam.", file=sys.stderr)
                    return 1

                _, results = extractor.extract(frame)
                overlay = _draw_overlay(
                    frame,
                    results,
                    class_id=args.class_id,
                    label_ms=label_ms,
                    saved_count=len(saved_files),
                    target_clips=args.clips,
                    status_text=status_text,
                    status_color=status_color,
                )
                cv2.imshow(window_name, overlay)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), ord("Q")):
                    break

                if key in (ord("d"), ord("D")):
                    if saved_files:
                        last_path = saved_files.pop()
                        if last_path.exists():
                            last_path.unlink()
                        status_text = f"Deleted last clip: {last_path.name}"
                        status_color = (0, 180, 255)
                        print(status_text)
                    else:
                        status_text = "No saved clip to delete in this session."
                        status_color = (0, 180, 255)
                    continue

                if key == ord(" "):
                    sequence, hand_ratio, aborted = _record_single_clip(
                        cap,
                        extractor,
                        class_id=args.class_id,
                        label_ms=label_ms,
                        saved_count=len(saved_files),
                        target_clips=args.clips,
                        countdown_sec=args.countdown,
                        sequence_length=sequence_length,
                        feature_dim=feature_dim,
                        window_name=window_name,
                    )
                    if aborted:
                        break
                    if sequence is None:
                        status_text = "No complete sign captured. Press SPACE to retry, then lower both hands to finish."
                        status_color = (0, 100, 255)
                        continue

                    if hand_ratio < args.min_hand_ratio:
                        status_text = (
                            f"DISCARDED (hands visible {hand_ratio:.0%} < "
                            f"{args.min_hand_ratio:.0%}) - adjust framing & retry"
                        )
                        status_color = (0, 100, 255)
                        print(status_text)
                        continue

                    filename = f"self_{signer}_{session}_{next_idx:03d}.npy"
                    out_path = class_dir / filename
                    np.save(out_path, sequence)
                    next_idx += 1
                    saved_files.append(out_path)

                    _append_manifest_row(
                        manifest_path,
                        {
                            "filename": filename,
                            "relative_path": str(Path(args.class_id) / filename),
                            "class_id": args.class_id,
                            "signer_id": signer,
                            "session_id": session,
                            "source": "self_recorded",
                            "num_frames": sequence_length,
                            "feature_dim": feature_dim,
                            "hand_visible_ratio": f"{hand_ratio:.3f}",
                            "consent_confirmed": "true",
                            "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    status_text = f"SAVED {filename} (hands visible {hand_ratio:.0%})"
                    status_color = (0, 255, 0)
                    print(
                        f"[{len(saved_files)}/{args.clips}] Saved {out_path} "
                        f"shape={sequence.shape} dtype={sequence.dtype} "
                        f"hands={hand_ratio:.0%}"
                    )
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(
        f"Done. Saved {len(saved_files)} clip(s) for '{args.class_id}' "
        f"into {class_dir}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

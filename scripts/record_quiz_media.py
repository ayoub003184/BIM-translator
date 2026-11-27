"""Record real webcam sign clips (.mp4 and/or .gif) for the BIMT Quiz preview.

Example usage:
    python scripts/record_quiz_media.py terima_kasih selamat_pagi tolong

Recorded clips are saved under ``assets/sign_previews/<class_id>.mp4`` (which
the Quiz and Practice hint views automatically prefer over skeletal GIFs).
"""

from __future__ import annotations

import argparse
import platform
from pathlib import Path
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import config
from src.utils.translations import format_bilingual
from src.utils.vocabulary import load_vocabulary


def _open_camera(camera_index: int) -> cv2.VideoCapture:
    if platform.system() == "Windows" and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(camera_index)


def record_clip(
    class_id: str,
    label_display: str,
    output_mp4: Path,
    *,
    camera_index: int = config.CAMERA_INDEX,
    duration_sec: float = 2.2,
    fps: float = 15.0,
    size: int = 320,
) -> bool:
    cap = _open_camera(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open camera {camera_index}.")

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    recording = False
    countdown_end = 0.0
    frames: list = []
    target_frames = max(10, int(round(duration_sec * fps)))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            display = cv2.flip(frame, 1)
            now = time.monotonic()

            if countdown_end > 0.0 and now < countdown_end:
                rem = int(countdown_end - now) + 1
                cv2.putText(
                    display, f"Get ready: {rem}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 200, 255), 3,
                )
            elif countdown_end > 0.0 and not recording:
                recording = True
                frames = []

            if recording:
                # Center-crop square and resize for compact file size
                h, w = frame.shape[:2]
                side = min(h, w)
                y0, x0 = (h - side) // 2, (w - side) // 2
                crop = cv2.resize(frame[y0 : y0 + side, x0 : x0 + side], (size, size))
                frames.append(crop)
                cv2.putText(
                    display, f"REC {len(frames)}/{target_frames}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3,
                )
                if len(frames) >= target_frames:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(output_mp4), fourcc, fps, (size, size))
                    for f in frames:
                        writer.write(f)
                    writer.release()
                    print(f"Saved {output_mp4} ({output_mp4.stat().st_size / 1024:.1f} KB)")
                    return True
            else:
                cv2.putText(
                    display, f"{label_display} | [SPACE]=Record [S]=Skip [Q]=Quit",
                    (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2,
                )

            cv2.imshow("BIMT Quiz Video Recorder", display)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(" ") and not recording and countdown_end == 0.0:
                countdown_end = time.monotonic() + 2.0
            elif key in (ord("s"), ord("S")):
                return False
            elif key in (ord("q"), ord("Q"), 27):
                raise KeyboardInterrupt
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("class_ids", nargs="+", help="Vocabulary IDs to record")
    parser.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    parser.add_argument("--duration", type=float, default=2.2)
    args = parser.parse_args()

    vocab = {e["id"]: e for e in load_vocabulary()}
    for cid in args.class_ids:
        if cid not in vocab:
            raise SystemExit(f"Unknown class_id: {cid}")
        label = format_bilingual(cid, vocab[cid]["label_ms"])
        out = config.PREVIEW_DIR / f"{cid}.mp4"
        try:
            record_clip(cid, label, out, camera_index=args.camera, duration_sec=args.duration)
        except KeyboardInterrupt:
            print("Stopped.")
            break


if __name__ == "__main__":
    main()

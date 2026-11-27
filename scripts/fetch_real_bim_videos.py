"""Fetch and slice real human BIM sign preview clips (.mp4) for Quiz & Practice.

Sources publicly accessible Malaysian BIM educational videos (Malaysian
Federation of the Deaf / Unit PBIM MFD, Cikgu Sign Language Channel, and
Linda Off BIM tutorials), trims verified isolated-sign segments, crops cleanly
around the human signer (excluding burned-in captions/diagrams so Sign -> Word
quiz prompts never leak the answer), and writes compact 224x224 MP4 clips to
``assets/sign_previews/<class_id>.mp4``.

Usage (maintainer / offline asset preparation):
    python scripts/fetch_real_bim_videos.py --clean-cache
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import config
from src.utils.vocabulary import get_class_ids


@dataclass(frozen=True)
class VideoClipSpec:
    class_id: str
    youtube_id: str
    start_sec: float
    end_sec: float
    # Normalized crop box (x0, y0, x1, y1) isolating the human signer cleanly
    crop_box: tuple[float, float, float, float]
    source_credit: str


CLIP_SPECS: tuple[VideoClipSpec, ...] = (
    # --- Official Malaysian Federation of the Deaf (Unit PBIM MFD) - Keluarga ---
    VideoClipSpec("perempuan", "hiw_GgzhXnk", 125.2, 127.4, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("lelaki", "hiw_GgzhXnk", 128.2, 130.4, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("sudah", "hiw_GgzhXnk", 133.7, 135.7, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("keluarga", "hiw_GgzhXnk", 138.9, 141.3, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("ayah", "hiw_GgzhXnk", 141.8, 144.0, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("emak", "hiw_GgzhXnk", 144.6, 146.7, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("anak", "hiw_GgzhXnk", 147.1, 149.3, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("kakak", "hiw_GgzhXnk", 159.0, 161.4, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("abang", "hiw_GgzhXnk", 162.3, 164.5, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("adik_perempuan", "hiw_GgzhXnk", 165.3, 167.5, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("adik_lelaki", "hiw_GgzhXnk", 168.3, 170.4, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("datuk", "hiw_GgzhXnk", 171.4, 173.6, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("nenek", "hiw_GgzhXnk", 174.6, 176.9, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    # --- Official Unit PBIM MFD - Cuaca, Jadual & Pekerjaan ---
    VideoClipSpec("panas", "IO2fKm3pn1Q", 51.2, 53.7, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("sejuk", "IO2fKm3pn1Q", 54.4, 56.9, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("panas_2", "IO2fKm3pn1Q", 61.4, 63.9, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("hujan", "IO2fKm3pn1Q", 64.7, 67.3, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("hari", "tla0SRJuphs", 33.9, 36.3, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("esok", "tla0SRJuphs", 68.9, 71.7, (0.22, 0.02, 0.78, 0.96), "Unit PBIM MFD"),
    VideoClipSpec("polis", "JTE6xETSzwY", 41.0, 44.0, (0.24, 0.02, 0.76, 0.86), "Unit PBIM MFD"),
    # --- Cikgu Sign Language Channel - Greetings & Actions (clean right-side teacher portrait) ---
    VideoClipSpec("assalamualaikum", "sgxPmVvxC1s", 26.5, 30.2, (0.35, 0.16, 0.73, 0.98), "Cikgu Sign Language"),
    VideoClipSpec("waalaikumussalam", "sgxPmVvxC1s", 32.5, 36.2, (0.35, 0.16, 0.73, 0.98), "Cikgu Sign Language"),
    VideoClipSpec("hi", "sgxPmVvxC1s", 38.5, 42.2, (0.35, 0.16, 0.73, 0.98), "Cikgu Sign Language"),
    VideoClipSpec("terima_kasih", "sgxPmVvxC1s", 44.5, 48.2, (0.35, 0.16, 0.73, 0.98), "Cikgu Sign Language"),
    VideoClipSpec("apa_khabar", "sgxPmVvxC1s", 56.5, 60.5, (0.35, 0.16, 0.73, 0.98), "Cikgu Sign Language"),
    VideoClipSpec("khabar_baik", "sgxPmVvxC1s", 62.5, 66.5, (0.35, 0.16, 0.73, 0.98), "Cikgu Sign Language"),
    VideoClipSpec("selamat_pagi", "sgxPmVvxC1s", 86.5, 90.5, (0.35, 0.16, 0.73, 0.98), "Cikgu Sign Language"),
    VideoClipSpec("bawa", "9R7Qshw9yiA", 66.8, 70.4, (0.35, 0.16, 0.73, 0.98), "Cikgu Sign Language"),
    VideoClipSpec("ambil", "9R7Qshw9yiA", 218.8, 222.5, (0.35, 0.16, 0.73, 0.98), "Cikgu Sign Language"),
    # --- Linda Off BIM Tutorials - Kata Tanya & Kata Sifat (clean center studio crop) ---
    VideoClipSpec("apa", "CrHaVEZawGA", 12.2, 15.8, (0.28, 0.02, 0.72, 0.85), "Linda Off BIM"),
    VideoClipSpec("bagaimana", "CrHaVEZawGA", 20.5, 24.2, (0.28, 0.02, 0.72, 0.85), "Linda Off BIM"),
    VideoClipSpec("bila", "CrHaVEZawGA", 32.5, 36.2, (0.28, 0.02, 0.72, 0.85), "Linda Off BIM"),
    VideoClipSpec("berapa", "CrHaVEZawGA", 37.0, 40.6, (0.28, 0.02, 0.72, 0.85), "Linda Off BIM"),
    VideoClipSpec("mana", "CrHaVEZawGA", 45.0, 48.6, (0.28, 0.02, 0.72, 0.85), "Linda Off BIM"),
    VideoClipSpec("siapa", "CrHaVEZawGA", 57.0, 60.6, (0.28, 0.02, 0.72, 0.85), "Linda Off BIM"),
    VideoClipSpec("baik", "fj4ypYNj9_o", 97.5, 101.2, (0.31, 0.02, 0.75, 0.86), "Linda Off BIM"),
)


def _download_sources(cache_dir: Path, youtube_ids: set[str]) -> dict[str, Path]:
    import yt_dlp

    cache_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": (
            "134/bestvideo[ext=mp4][height<=360][protocol=https]"
            "/bestvideo[ext=mp4][height<=480]/bestvideo[height<=360]"
        ),
        "outtmpl": str(cache_dir / "%(id)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "nopart": True,
    }
    resolved: dict[str, Path] = {}
    with yt_dlp.YoutubeDL(opts) as ydl:
        for vid in sorted(youtube_ids):
            existing = [
                p for p in cache_dir.glob(f"{vid}.*") if p.suffix.lower() in (".mp4", ".webm")
            ]
            if not existing:
                ydl.download([f"https://www.youtube.com/watch?v={vid}"])
                existing = [
                    p
                    for p in cache_dir.glob(f"{vid}.*")
                    if p.suffix.lower() in (".mp4", ".webm")
                ]
            if not existing:
                raise RuntimeError(f"Could not download source video {vid}")
            resolved[vid] = existing[0]
    return resolved


def _crop_and_square(
    frame_bgr: np.ndarray,
    crop_box: tuple[float, float, float, float],
    target_size: int,
) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x0 = max(0, min(w - 2, int(round(crop_box[0] * w))))
    y0 = max(0, min(h - 2, int(round(crop_box[1] * h))))
    x1 = max(x0 + 2, min(w, int(round(crop_box[2] * w))))
    y1 = max(y0 + 2, min(h, int(round(crop_box[3] * h))))
    sub = frame_bgr[y0:y1, x0:x1]

    sh, sw = sub.shape[:2]
    scale = min(target_size / max(sw, 1), target_size / max(sh, 1))
    nw = max(2, int(round(sw * scale)))
    nh = max(2, int(round(sh * scale)))
    resized = cv2.resize(sub, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((target_size, target_size, 3), 18, dtype=np.uint8)
    ox = (target_size - nw) // 2
    oy = (target_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def extract_clip(
    source_path: Path,
    out_path: Path,
    spec: VideoClipSpec,
    *,
    target_size: int = 224,
    target_fps: float = 14.0,
) -> tuple[int, np.ndarray]:
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {source_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if src_fps <= 1.0 or src_fps > 120.0:
        src_fps = 25.0

    start_frame = max(0, int(round(spec.start_sec * src_fps)))
    end_frame = max(start_frame + 5, int(round(spec.end_sec * src_fps)))
    duration_sec = max(0.5, spec.end_sec - spec.start_sec)
    num_out_frames = max(18, min(48, int(round(duration_sec * target_fps))))
    sample_indices = np.linspace(start_frame, end_frame, num=num_out_frames, dtype=int)

    cap.set(cv2.CAP_PROP_POS_FRAMES, int(sample_indices[0]))
    current_idx = int(sample_indices[0])
    target_set = list(sample_indices)
    ptr = 0
    frames_out: list[np.ndarray] = []

    try:
        while ptr < len(target_set):
            ok, frame_bgr = cap.read()
            if not ok:
                break
            while ptr < len(target_set) and current_idx >= target_set[ptr]:
                frames_out.append(_crop_and_square(frame_bgr, spec.crop_box, target_size))
                ptr += 1
            current_idx += 1
    finally:
        cap.release()

    if len(frames_out) < 12:
        raise RuntimeError(f"Too few frames ({len(frames_out)}) extracted for {spec.class_id}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(target_fps),
        (target_size, target_size),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for {out_path}")
    try:
        for fr in frames_out:
            writer.write(fr)
    finally:
        writer.release()

    # Re-open and verify decoded playback
    verify = cv2.VideoCapture(str(out_path))
    decoded = 0
    while True:
        ok, _ = verify.read()
        if not ok:
            break
        decoded += 1
    verify.release()
    if decoded < 12:
        raise RuntimeError(f"Verification failed for {out_path} ({decoded} decoded frames)")

    mid_frame = frames_out[len(frames_out) // 2]
    return decoded, mid_frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=PROJECT_ROOT / "tmp" / "raw_yt")
    parser.add_argument("--out-dir", type=Path, default=config.PREVIEW_DIR)
    parser.add_argument("--target-size", type=int, default=208)
    parser.add_argument("--fps", type=float, default=14.0)
    parser.add_argument("--verification-sheet", type=Path, default=None)
    parser.add_argument("--clean-cache", action="store_true")
    args = parser.parse_args()

    valid_ids = set(get_class_ids())
    for spec in CLIP_SPECS:
        if spec.class_id not in valid_ids:
            raise ValueError(f"Clip spec {spec.class_id!r} is not in bim_dictionary.json")

    sources = _download_sources(args.cache_dir, {s.youtube_id for s in CLIP_SPECS})
    thumbs: list[np.ndarray] = []
    total_bytes = 0

    for spec in CLIP_SPECS:
        out_path = args.out_dir / f"{spec.class_id}.mp4"
        decoded, mid = extract_clip(
            sources[spec.youtube_id],
            out_path,
            spec,
            target_size=args.target_size,
            target_fps=args.fps,
        )
        size_kb = out_path.stat().st_size / 1024.0
        total_bytes += out_path.stat().st_size
        vis = cv2.resize(mid, (160, 160))
        cv2.putText(
            vis,
            spec.class_id[:16],
            (5, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
        thumbs.append(vis)
        print(f"  [OK] {spec.class_id:18s} | {decoded:2d}f | {size_kb:6.1f} KB | {spec.source_credit}")

    if args.verification_sheet is not None and thumbs:
        cols = 6
        while len(thumbs) % cols != 0:
            thumbs.append(np.zeros((160, 160, 3), dtype=np.uint8))
        rows = [np.hstack(thumbs[i : i + cols]) for i in range(0, len(thumbs), cols)]
        args.verification_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.verification_sheet), np.vstack(rows))
        print(f"Saved verification sheet to {args.verification_sheet}")

    print(
        f"Extracted {len(CLIP_SPECS)} real human BIM sign MP4 clips "
        f"({total_bytes / (1024 * 1024):.2f} MB total)."
    )

    if args.clean_cache and args.cache_dir.exists():
        shutil.rmtree(args.cache_dir, ignore_errors=True)
        print(f"Cleaned temporary download cache {args.cache_dir}")


if __name__ == "__main__":
    main()

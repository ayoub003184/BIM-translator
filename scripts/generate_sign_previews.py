"""Generate compact animated skeleton GIF previews for all BIM vocabulary classes.

Reads one representative clean ``(30, 1662)`` sequence per class from
``data/keypoints/raw/<class_id>/`` and renders a lightweight 2D skeletal
animation to ``assets/sign_previews/<class_id>.gif``. Because previews are
synthesized directly from the CC BY-NC 4.0 BIM-SIGN Pose keypoints, no
external copyrighted video assets are needed and total size stays ~1-2 MB.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Iterable

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils import config
from src.utils.vocabulary import load_vocabulary

# MediaPipe Pose upper-body connections (indices in 0..32)
POSE_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (11, 12),  # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24), (23, 24),  # torso
    (15, 17), (15, 19), (15, 21),  # left wrist-hand
    (16, 18), (16, 20), (16, 22),  # right wrist-hand
)

# MediaPipe Hand connections (indices in 0..20)
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # index
    (0, 9), (9, 10), (10, 11), (11, 12),   # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
    (5, 9), (9, 13), (13, 17),             # palm
)

# Sparse face contour indices for clean silhouette without visual clutter
FACE_OVAL_INDICES: tuple[int, ...] = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
)

BG_COLOR = (18, 22, 31)
POSE_COLOR = (110, 180, 255)
FACE_COLOR = (145, 160, 185)
LEFT_HAND_COLOR = (90, 230, 170)
RIGHT_HAND_COLOR = (255, 175, 85)


def _split_landmarks(frame_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pose = frame_vec[:132].reshape(33, 4)
    face = frame_vec[132:1536].reshape(468, 3)
    left_hand = frame_vec[1536:1599].reshape(21, 3)
    right_hand = frame_vec[1599:1662].reshape(21, 3)
    return pose, face, left_hand, right_hand


def _valid_xy(points_xy: np.ndarray) -> np.ndarray:
    mask = (np.abs(points_xy[:, 0]) + np.abs(points_xy[:, 1])) > 1e-5
    mask &= (points_xy[:, 0] >= -0.2) & (points_xy[:, 0] <= 1.2)
    mask &= (points_xy[:, 1] >= -0.2) & (points_xy[:, 1] <= 1.2)
    return mask


def _choose_representative_clip(class_dir: Path) -> Path | None:
    clips = sorted(class_dir.glob("*.npy"))
    if not clips:
        return None
    # Sample up to 25 clips to pick one with strong hand visibility
    step = max(1, len(clips) // 25)
    best_path = clips[0]
    best_score = -1.0
    for clip_path in clips[::step]:
        arr = np.load(clip_path, allow_pickle=False)
        if arr.ndim != 2 or arr.shape[1] != config.FEATURE_DIM:
            continue
        hands = arr[:, 1536:1662]
        active_ratio = float(np.mean(np.abs(hands).sum(axis=1) > 1e-4))
        motion = float(np.mean(np.abs(np.diff(hands, axis=0)))) if arr.shape[0] > 1 else 0.0
        score = active_ratio + 2.0 * motion
        if score > best_score:
            best_score = score
            best_path = clip_path
    return best_path


def _compute_viewport(sequence: np.ndarray) -> tuple[float, float, float]:
    all_pts: list[np.ndarray] = []
    for frame in sequence:
        pose, face, lh, rh = _split_landmarks(frame)
        upper_pose = pose[:25, :2]
        for group in (upper_pose, lh[:, :2], rh[:, :2], face[list(FACE_OVAL_INDICES), :2]):
            mask = _valid_xy(group)
            if np.any(mask):
                all_pts.append(group[mask])
    if not all_pts:
        return 0.5, 0.5, 1.0
    pts = np.concatenate(all_pts, axis=0)
    min_x, min_y = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    max_x, max_y = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    cx = 0.5 * (min_x + max_x)
    cy = 0.5 * (min_y + max_y)
    span = max(max_x - min_x, max_y - min_y, 0.25) * 1.25
    return cx, cy, span


def _to_canvas(
    xy: np.ndarray,
    cx: float,
    cy: float,
    span: float,
    size: int,
) -> tuple[float, float]:
    nx = (float(xy[0]) - cx) / span + 0.5
    ny = (float(xy[1]) - cy) / span + 0.5
    return nx * (size - 1), ny * (size - 1)


def _draw_connections(
    draw: ImageDraw.ImageDraw,
    pts: np.ndarray,
    connections: Iterable[tuple[int, int]],
    cx: float,
    cy: float,
    span: float,
    size: int,
    color: tuple[int, int, int],
    width: int,
    joint_r: int,
) -> None:
    valid = _valid_xy(pts[:, :2])
    for i, j in connections:
        if i < len(pts) and j < len(pts) and valid[i] and valid[j]:
            p1 = _to_canvas(pts[i, :2], cx, cy, span, size)
            p2 = _to_canvas(pts[j, :2], cx, cy, span, size)
            draw.line([p1, p2], fill=color, width=width)
    for idx in range(len(pts)):
        if valid[idx]:
            px, py = _to_canvas(pts[idx, :2], cx, cy, span, size)
            draw.ellipse([px - joint_r, py - joint_r, px + joint_r, py + joint_r], fill=color)


def render_sequence_gif(
    sequence: np.ndarray,
    output_path: Path,
    *,
    size: int = 180,
    stride: int = 2,
    duration_ms: int = 110,
) -> None:
    """Render a ``(T, 1662)`` MediaPipe sequence into a compact animated GIF."""
    frames_seq = sequence[::stride]
    cx, cy, span = _compute_viewport(frames_seq)

    images: list[Image.Image] = []
    for frame in frames_seq:
        pose, face, lh, rh = _split_landmarks(frame)
        img = Image.new("RGB", (size, size), BG_COLOR)
        draw = ImageDraw.Draw(img)

        # Face oval silhouette
        face_pts = face[list(FACE_OVAL_INDICES), :2]
        face_valid = _valid_xy(face_pts)
        if np.sum(face_valid) >= 6:
            oval_xy = [
                _to_canvas(face_pts[i], cx, cy, span, size)
                for i in range(len(face_pts))
                if face_valid[i]
            ]
            if len(oval_xy) >= 3:
                draw.polygon(oval_xy, outline=FACE_COLOR)

        # Pose upper body
        _draw_connections(
            draw, pose[:, :2], POSE_CONNECTIONS, cx, cy, span, size,
            POSE_COLOR, width=2, joint_r=2,
        )
        # Left & right hands
        _draw_connections(
            draw, lh[:, :2], HAND_CONNECTIONS, cx, cy, span, size,
            LEFT_HAND_COLOR, width=2, joint_r=2,
        )
        _draw_connections(
            draw, rh[:, :2], HAND_CONNECTIONS, cx, cy, span, size,
            RIGHT_HAND_COLOR, width=2, joint_r=2,
        )

        images.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=32))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        output_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=config.RAW_KEYPOINTS_DIR)
    parser.add_argument("--size", type=int, default=180)
    parser.add_argument("--stride", type=int, default=2)
    args = parser.parse_args()

    entries = load_vocabulary()
    generated = 0
    missing = 0
    for entry in entries:
        class_id = entry["id"]
        preview_rel = entry["preview_asset"]
        out_path = config.PROJECT_ROOT / preview_rel
        clip_path = _choose_representative_clip(args.raw_dir / class_id)
        if clip_path is None:
            missing += 1
            continue
        seq = np.load(clip_path, allow_pickle=False)
        render_sequence_gif(seq, out_path, size=args.size, stride=args.stride)
        generated += 1

    total_bytes = sum(
        (config.PROJECT_ROOT / e["preview_asset"]).stat().st_size
        for e in entries
        if (config.PROJECT_ROOT / e["preview_asset"]).is_file()
    )
    print(
        f"Generated {generated} preview GIFs ({missing} missing classes), "
        f"total size = {total_bytes / (1024 * 1024):.2f} MB"
    )


if __name__ == "__main__":
    main()

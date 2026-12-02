"""Visualization utilities for bounding boxes, HUD overlays, and failure-case montages."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple
import math

import cv2
import numpy as np

from src.models.base import Detection

CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "fire": (0, 69, 255),     # Bright Orange-Red (BGR)
    "smoke": (200, 160, 40),  # Steel Blue-Cyan (BGR)
}


def draw_detections(
    image_bgr: np.ndarray,
    detections: Sequence[Detection],
    line_thickness: int = 2,
) -> np.ndarray:
    """Draw labeled bounding boxes with track IDs and confidence scores."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    font_scale = max(0.45, min(w, h) / 1400.0)

    for det in detections:
        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox_xyxy]
        color = CLASS_COLORS.get(det.class_name, (0, 255, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, line_thickness)

        tid_str = f"#{det.track_id} " if det.track_id is not None else ""
        label = f"{tid_str}{det.class_name.upper()} {det.confidence:.2f}"
        if det.meta.get("carry_over"):
            label += " [HOLD]"

        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        top_y = max(th + 6, y1)
        cv2.rectangle(canvas, (x1, top_y - th - 6), (x1 + tw + 6, top_y + baseline - 2), color, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 3, top_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def draw_hud(
    image_bgr: np.ndarray,
    video_name: str,
    frame_idx: int,
    timestamp_sec: float,
    fps_instant: float,
    detections: Sequence[Detection],
    mode_label: str = "IMPROVED",
    extra_banner: Optional[str] = None,
) -> np.ndarray:
    """Render a compact status HUD in the top-left corner of a video frame."""
    canvas = image_bgr.copy()
    has_fire = any(d.class_name == "fire" for d in detections)
    has_smoke = any(d.class_name == "smoke" for d in detections)

    if has_fire:
        status_text, status_color = "ALERT: FIRE DETECTED", (0, 0, 230)
    elif has_smoke:
        status_text, status_color = "WARNING: SMOKE DETECTED", (0, 165, 255)
    else:
        status_text, status_color = "STATUS: NORMAL", (40, 180, 40)

    overlay = canvas.copy()
    box_h = 92 if extra_banner is None else 116
    cv2.rectangle(overlay, (10, 10), (430, 10 + box_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0, canvas)

    cv2.putText(
        canvas,
        f"{video_name} | f={frame_idx} ({timestamp_sec:.2f}s) | {mode_label}",
        (20, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        status_text,
        (20, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        status_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        f"FPS: {fps_instant:5.1f} | Detections: {len(detections)}",
        (20, 88),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (200, 230, 255),
        1,
        cv2.LINE_AA,
    )
    if extra_banner:
        cv2.putText(
            canvas,
            extra_banner,
            (20, 112),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def create_montage(
    images: Sequence[np.ndarray],
    cols: int = 3,
    tile_size: Tuple[int, int] = (480, 270),
) -> Optional[np.ndarray]:
    """Assemble a uniform grid montage from annotated failure-case frames."""
    if not images:
        return None
    cols = max(1, int(cols))
    rows = int(math.ceil(len(images) / cols))
    tw, th = tile_size

    grid = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for idx, img in enumerate(images):
        r = idx // cols
        c = idx % cols
        # Aspect-preserving fit inside each tile
        ih, iw = img.shape[:2]
        scale = min(tw / max(iw, 1), th / max(ih, 1))
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
        x_off = c * tw + (tw - nw) // 2
        y_off = r * th + (th - nh) // 2
        grid[y_off : y_off + nh, x_off : x_off + nw] = resized
    return grid

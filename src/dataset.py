"""Video dataset discovery, frame extraction, and aspect-aware preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple
import time

import cv2
import numpy as np

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass(frozen=True)
class VideoMetadata:
    """Technical metadata extracted from a video source."""

    path: str
    name: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    codec: str

    @property
    def orientation(self) -> str:
        return "portrait" if self.height > self.width else "landscape"


@dataclass
class FramePacket:
    """Single decoded video frame bundled with timing and preprocessing metadata."""

    frame_idx: int
    timestamp_sec: float
    image_bgr: np.ndarray
    decode_ms: float
    preprocessed_bgr: Optional[np.ndarray] = None
    scale_ratio: float = 1.0
    pad_xy: Tuple[int, int] = (0, 0)
    preprocess_ms: float = 0.0


def letterbox_resize(
    image: np.ndarray,
    target_size: int = 640,
    pad_value: int = 114,
    keep_aspect_ratio: bool = True,
) -> Tuple[np.ndarray, float, Tuple[int, int]]:
    """Resize image to target_size x target_size while preserving aspect ratio.

    Preserving aspect ratio is critical for the ORBRO a1_fire dataset, which mixes
    16:9 landscape CCTV footage (1920x1080) and 9:16 portrait mobile videos (1080x1920).
    """
    orig_h, orig_w = image.shape[:2]
    if not keep_aspect_ratio:
        resized = cv2.resize(image, (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        return resized, target_size / max(orig_w, 1), (0, 0)

    scale = min(target_size / orig_w, target_size / orig_h)
    new_w = int(round(orig_w * scale))
    new_h = int(round(orig_h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (target_size - new_w) // 2
    pad_h = (target_size - new_h) // 2

    canvas = np.full((target_size, target_size, 3), pad_value, dtype=image.dtype)
    canvas[pad_h : pad_h + new_h, pad_w : pad_w + new_w] = resized
    return canvas, scale, (pad_w, pad_h)


def discover_videos(source: str | Path) -> List[Path]:
    """Return sorted list of video file paths from a file or directory."""
    src_path = Path(source)
    if src_path.is_file():
        return [src_path]
    if not src_path.exists():
        raise FileNotFoundError(f"Video source path does not exist: {src_path}")

    videos = sorted(
        p for p in src_path.iterdir()
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    if not videos:
        raise FileNotFoundError(f"No supported video files found in: {src_path}")
    return videos


class VideoStreamLoader:
    """Iterable video reader supporting H.264/HEVC, striding, and letterbox preprocessing."""

    def __init__(
        self,
        video_path: str | Path,
        target_size: int = 640,
        keep_aspect_ratio: bool = True,
        pad_value: int = 114,
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        return_preprocessed: bool = False,
    ) -> None:
        self.video_path = Path(video_path)
        if not self.video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")

        self.target_size = int(target_size)
        self.keep_aspect_ratio = bool(keep_aspect_ratio)
        self.pad_value = int(pad_value)
        self.frame_stride = max(1, int(frame_stride))
        self.max_frames = max_frames
        self.return_preprocessed = bool(return_preprocessed)
        self.metadata = self._probe_metadata()

    def _probe_metadata(self) -> VideoMetadata:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.video_path}")
        try:
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
            codec = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip()
            duration_sec = total_frames / fps if fps > 0 else 0.0
            return VideoMetadata(
                path=str(self.video_path),
                name=self.video_path.name,
                width=width,
                height=height,
                fps=fps,
                total_frames=total_frames,
                duration_sec=duration_sec,
                codec=codec or "unknown",
            )
        finally:
            cap.release()

    def __iter__(self) -> Iterator[FramePacket]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video stream: {self.video_path}")

        frame_idx = 0
        yielded = 0
        fps = self.metadata.fps if self.metadata.fps > 0 else 30.0

        try:
            while True:
                t0 = time.perf_counter()
                ok, frame = cap.read()
                decode_ms = (time.perf_counter() - t0) * 1000.0
                if not ok or frame is None:
                    break

                if frame_idx % self.frame_stride == 0:
                    packet = FramePacket(
                        frame_idx=frame_idx,
                        timestamp_sec=frame_idx / fps,
                        image_bgr=frame,
                        decode_ms=decode_ms,
                    )
                    if self.return_preprocessed:
                        tp0 = time.perf_counter()
                        pre, scale, pad_xy = letterbox_resize(
                            frame,
                            target_size=self.target_size,
                            pad_value=self.pad_value,
                            keep_aspect_ratio=self.keep_aspect_ratio,
                        )
                        packet.preprocessed_bgr = pre
                        packet.scale_ratio = scale
                        packet.pad_xy = pad_xy
                        packet.preprocess_ms = (time.perf_counter() - tp0) * 1000.0

                    yield packet
                    yielded += 1
                    if self.max_frames is not None and yielded >= self.max_frames:
                        break

                frame_idx += 1
        finally:
            cap.release()

"""Temporal persistence (K-of-N), dual-threshold hysteresis, and EMA smoothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Tuple

from src.models.base import Detection
from .heuristics import compute_iou


@dataclass
class TrackState:
    """Lightweight IoU-based spatial-temporal track for fire/smoke stabilization."""

    track_id: int
    class_id: int
    class_name: str
    bbox_xyxy: Tuple[float, float, float, float]
    ema_conf: float
    window_size: int
    confirmed: bool = False
    missed_frames: int = 0
    hits_history: Deque[int] = field(default_factory=deque)
    meta: Dict[str, Any] = field(default_factory=dict)

    def record_hit(
        self,
        bbox_xyxy: Tuple[float, float, float, float],
        raw_conf: float,
        ema_alpha: float,
        high_thresh: float,
        k_confirm: int,
        meta: Dict[str, Any],
    ) -> None:
        self.bbox_xyxy = bbox_xyxy
        self.ema_conf = ema_alpha * raw_conf + (1.0 - ema_alpha) * self.ema_conf
        self.missed_frames = 0
        self.meta = dict(meta)
        self.hits_history.append(1)
        while len(self.hits_history) > self.window_size:
            self.hits_history.popleft()

        if not self.confirmed:
            if sum(self.hits_history) >= k_confirm or self.ema_conf >= high_thresh:
                self.confirmed = True

    def record_miss(self) -> None:
        self.missed_frames += 1
        self.hits_history.append(0)
        while len(self.hits_history) > self.window_size:
            self.hits_history.popleft()


class TemporalPersistenceFilter:
    """Suppresses transient single-frame FP spikes while stabilizing wind-flickering FN."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.enabled = bool(cfg.get("enabled", True))
        self.window_size = max(1, int(cfg.get("window_size", 8)))
        self.k_confirm = max(1, int(cfg.get("k_confirm", 5)))
        self.iou_match_thresh = float(cfg.get("iou_match_thresh", 0.25))
        self.max_missed_frames = max(0, int(cfg.get("max_missed_frames", 5)))
        self.ema_alpha = float(cfg.get("ema_alpha", 0.40))
        self.thresholds = cfg.get(
            "thresholds",
            {
                "fire": {"high": 0.45, "low": 0.25},
                "smoke": {"high": 0.35, "low": 0.18},
            },
        )
        self._tracks: List[TrackState] = []
        self._next_track_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_track_id = 1

    def _get_thresholds(self, class_name: str) -> Tuple[float, float]:
        cls_cfg = self.thresholds.get(class_name, {"high": 0.40, "low": 0.22})
        return float(cls_cfg["high"]), float(cls_cfg["low"])

    def update(self, detections: List[Detection]) -> List[Detection]:
        if not self.enabled:
            return detections

        # Pre-filter by each class's low sustain threshold
        candidates: List[Detection] = []
        for det in detections:
            _, low_th = self._get_thresholds(det.class_name)
            if det.confidence >= low_th:
                candidates.append(det)

        matched_track_indices = set()
        matched_det_indices = set()

        # Greedy highest-IoU class-consistent matching
        pairs: List[Tuple[float, int, int]] = []
        for t_idx, track in enumerate(self._tracks):
            for d_idx, det in enumerate(candidates):
                if track.class_name != det.class_name:
                    continue
                iou = compute_iou(track.bbox_xyxy, det.bbox_xyxy)
                if iou >= self.iou_match_thresh:
                    pairs.append((iou, t_idx, d_idx))
        pairs.sort(key=lambda x: x[0], reverse=True)

        for _, t_idx, d_idx in pairs:
            if t_idx in matched_track_indices or d_idx in matched_det_indices:
                continue
            track = self._tracks[t_idx]
            det = candidates[d_idx]
            high_th, _ = self._get_thresholds(det.class_name)
            track.record_hit(
                bbox_xyxy=det.bbox_xyxy,
                raw_conf=det.confidence,
                ema_alpha=self.ema_alpha,
                high_thresh=high_th,
                k_confirm=self.k_confirm,
                meta=det.meta,
            )
            matched_track_indices.add(t_idx)
            matched_det_indices.add(d_idx)

        # Age unmatched tracks
        for t_idx, track in enumerate(self._tracks):
            if t_idx not in matched_track_indices:
                track.record_miss()

        # Prune stale tracks
        self._tracks = [
            t for t in self._tracks if t.missed_frames <= self.max_missed_frames
        ]

        # Spawn new tracks for unmatched detections
        for d_idx, det in enumerate(candidates):
            if d_idx in matched_det_indices:
                continue
            high_th, _ = self._get_thresholds(det.class_name)
            hits = deque([1], maxlen=self.window_size)
            is_fast_confirmed = det.confidence >= high_th and self.k_confirm <= 1
            self._tracks.append(
                TrackState(
                    track_id=self._next_track_id,
                    class_id=det.class_id,
                    class_name=det.class_name,
                    bbox_xyxy=det.bbox_xyxy,
                    ema_conf=det.confidence,
                    window_size=self.window_size,
                    confirmed=is_fast_confirmed,
                    missed_frames=0,
                    hits_history=hits,
                    meta=dict(det.meta),
                )
            )
            self._next_track_id += 1

        # Emit confirmed tracks (including brief carry-over across 1-2 missed wind-flicker frames)
        confirmed_outputs: List[Detection] = []
        for track in self._tracks:
            if not track.confirmed:
                continue
            # Only emit live detections or short carry-over (<= 2 missed frames)
            if track.missed_frames > min(2, self.max_missed_frames):
                continue
            decay = 0.92 ** track.missed_frames
            meta = dict(track.meta)
            meta["hits_in_window"] = f"{sum(track.hits_history)}/{len(track.hits_history)}"
            meta["carry_over"] = track.missed_frames > 0
            confirmed_outputs.append(
                Detection(
                    bbox_xyxy=track.bbox_xyxy,
                    confidence=float(track.ema_conf * decay),
                    class_id=track.class_id,
                    class_name=track.class_name,
                    track_id=track.track_id,
                    meta=meta,
                )
            )

        confirmed_outputs.sort(key=lambda d: d.confidence, reverse=True)
        return confirmed_outputs

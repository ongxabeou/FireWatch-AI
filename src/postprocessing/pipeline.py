"""Composable post-processing pipeline supporting Baseline vs Improved toggling."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from src.models.base import Detection
from .heuristics import HeuristicFilter, class_aware_nms
from .temporal_filter import TemporalPersistenceFilter


class PostProcessingPipeline:
    """Applies Class-Aware Soft-NMS -> Heuristic Filter -> Temporal Persistence Filter."""

    def __init__(self, cfg: Dict[str, Any]) -> None:
        pp_cfg = cfg.get("postprocessing", {})
        self.enabled = bool(pp_cfg.get("enabled", True))
        self.baseline_conf_threshold = float(pp_cfg.get("baseline_conf_threshold", 0.25))

        nms_cfg = pp_cfg.get("nms", {})
        self.nms_enabled = bool(nms_cfg.get("enabled", True))
        self.nms_class_aware = bool(nms_cfg.get("class_aware", True))
        self.nms_method = str(nms_cfg.get("method", "soft"))
        self.nms_iou_thresholds = nms_cfg.get("iou_thresholds", {"fire": 0.45, "smoke": 0.55})
        self.nms_soft_sigma = float(nms_cfg.get("soft_sigma", 0.50))
        self.nms_min_score = float(nms_cfg.get("min_score_after_nms", 0.12))

        frame_stride = int(cfg.get("video", {}).get("frame_stride", 1))
        self.heuristic_filter = HeuristicFilter(pp_cfg.get("heuristics", {}))
        self.temporal_filter = TemporalPersistenceFilter(
            pp_cfg.get("temporal", {}), frame_stride=frame_stride
        )

    def reset(self) -> None:
        self.heuristic_filter.reset()
        self.temporal_filter.reset()

    def process(self, raw_detections: List[Detection], frame_bgr: np.ndarray) -> List[Detection]:
        if not self.enabled:
            # Pure single-frame baseline: fixed confidence cutoff only
            return [
                d for d in raw_detections if d.confidence >= self.baseline_conf_threshold
            ]

        dets = raw_detections
        if self.nms_enabled:
            dets = class_aware_nms(
                dets,
                iou_thresholds=self.nms_iou_thresholds,
                class_aware=self.nms_class_aware,
                method=self.nms_method,
                soft_sigma=self.nms_soft_sigma,
                min_score=self.nms_min_score,
            )

        dets = self.heuristic_filter.apply(dets, frame_bgr)
        dets = self.temporal_filter.update(dets)
        return dets

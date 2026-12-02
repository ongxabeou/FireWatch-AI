"""Class-aware Soft-NMS and physics/geometry heuristic filters for Fire & Smoke."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple
import math

import cv2
import numpy as np

from src.models.base import Detection


def compute_iou(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    """Compute Intersection over Union (IoU) between two xyxy bounding boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _nms_single_group(
    dets: List[Detection],
    iou_thresh: float,
    method: str = "soft",
    soft_sigma: float = 0.5,
    min_score: float = 0.12,
) -> List[Detection]:
    if not dets:
        return []

    working = [deepcopy(d) for d in dets]
    kept: List[Detection] = []

    while working:
        working.sort(key=lambda d: d.confidence, reverse=True)
        best = working.pop(0)
        if best.confidence < min_score:
            break
        kept.append(best)

        remaining: List[Detection] = []
        for cand in working:
            iou = compute_iou(best.bbox_xyxy, cand.bbox_xyxy)
            if method == "soft":
                if iou > iou_thresh:
                    decay = math.exp(-(iou * iou) / max(soft_sigma, 1e-6))
                    cand.confidence *= decay
                if cand.confidence >= min_score:
                    remaining.append(cand)
            else:
                if iou <= iou_thresh:
                    remaining.append(cand)
        working = remaining

    return kept


def class_aware_nms(
    detections: List[Detection],
    iou_thresholds: Optional[Dict[str, float]] = None,
    class_aware: bool = True,
    method: str = "soft",
    soft_sigma: float = 0.50,
    min_score: float = 0.12,
) -> List[Detection]:
    """Apply Hard-NMS or Gaussian Soft-NMS, preserving overlapping fire inside smoke."""
    if not detections:
        return []

    iou_map = iou_thresholds or {"fire": 0.45, "smoke": 0.55}
    if not class_aware:
        return _nms_single_group(
            detections,
            iou_thresh=float(iou_map.get("fire", 0.45)),
            method=method,
            soft_sigma=soft_sigma,
            min_score=min_score,
        )

    grouped: Dict[str, List[Detection]] = {}
    for det in detections:
        grouped.setdefault(det.class_name, []).append(det)

    outputs: List[Detection] = []
    for cls_name, group in grouped.items():
        thresh = float(iou_map.get(cls_name, 0.45))
        outputs.extend(
            _nms_single_group(
                group,
                iou_thresh=thresh,
                method=method,
                soft_sigma=soft_sigma,
                min_score=min_score,
            )
        )
    outputs.sort(key=lambda d: d.confidence, reverse=True)
    return outputs


class HeuristicFilter:
    """Suppresses static industrial distractors (hi-vis vests, yellow bollards, glare).

    Uses soft confidence penalties rather than brittle hard cutoffs so that valid flames
    under handheld camera shake (phone1-4.mp4) are not accidentally discarded.
    """

    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.enabled = bool(cfg.get("enabled", True))
        self.min_box_area_ratio = float(cfg.get("min_box_area_ratio", 0.00015))
        self.max_box_area_ratio = float(cfg.get("max_box_area_ratio", 0.95))
        self.static_flicker_filter = bool(cfg.get("static_flicker_filter", True))
        self.min_flicker_energy = float(cfg.get("min_flicker_energy", 3.5))
        self.min_smoke_flicker_energy = float(cfg.get("min_smoke_flicker_energy", 1.5))
        self.max_conf_for_flicker_check = float(cfg.get("max_conf_for_flicker_check", 0.65))
        self.max_smoke_conf_for_flicker_check = float(cfg.get("max_smoke_conf_for_flicker_check", 0.45))
        self.flicker_penalty = float(cfg.get("flicker_penalty", 0.55))
        self.incandescent_check = bool(cfg.get("incandescent_check", True))
        self.min_incandescent_y_p98 = float(cfg.get("min_incandescent_y_p98", 206.0))
        self.incandescent_penalty = float(cfg.get("incandescent_penalty", 0.55))
        self.ycbcr_fire_check = bool(cfg.get("ycbcr_fire_check", True))
        self.min_fire_pixel_ratio = float(cfg.get("min_fire_pixel_ratio", 0.08))
        self.ycbcr_penalty = float(cfg.get("ycbcr_penalty", 0.60))

        self._prev_gray_small: Optional[np.ndarray] = None
        self._work_scale: float = 0.5

    def reset(self) -> None:
        self._prev_gray_small = None

    def _compute_roi_flicker(
        self,
        curr_gray_small: np.ndarray,
        prev_gray_small: Optional[np.ndarray],
        bbox_xyxy: Tuple[float, float, float, float],
    ) -> Optional[float]:
        if prev_gray_small is None or prev_gray_small.shape != curr_gray_small.shape:
            return None

        h, w = curr_gray_small.shape[:2]
        x1 = max(0, min(w - 1, int(bbox_xyxy[0] * self._work_scale)))
        y1 = max(0, min(h - 1, int(bbox_xyxy[1] * self._work_scale)))
        x2 = max(x1 + 1, min(w, int(bbox_xyxy[2] * self._work_scale)))
        y2 = max(y1 + 1, min(h, int(bbox_xyxy[3] * self._work_scale)))

        roi_curr = curr_gray_small[y1:y2, x1:x2]
        roi_prev = prev_gray_small[y1:y2, x1:x2]
        if roi_curr.size == 0:
            return None
        return float(np.mean(cv2.absdiff(roi_curr, roi_prev)))

    def _compute_fire_radiometry(
        self,
        frame_bgr: np.ndarray,
        bbox_xyxy: Tuple[float, float, float, float],
    ) -> Tuple[float, float]:
        """Return (ycbcr_fire_pixel_ratio, luminance_p98) inside candidate ROI."""
        h, w = frame_bgr.shape[:2]
        x1 = max(0, min(w - 1, int(bbox_xyxy[0])))
        y1 = max(0, min(h - 1, int(bbox_xyxy[1])))
        x2 = max(x1 + 1, min(w, int(bbox_xyxy[2])))
        y2 = max(y1 + 1, min(h, int(bbox_xyxy[3])))

        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0, 0.0
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        fire_pixels = (y_ch > 150) & (cr_ch > 135) & (cr_ch > cb_ch + 20)
        y_p98 = float(np.percentile(y_ch, 98))
        return float(np.mean(fire_pixels)), y_p98

    def apply(self, detections: List[Detection], frame_bgr: np.ndarray) -> List[Detection]:
        h, w = frame_bgr.shape[:2]
        frame_area = float(max(h * w, 1))

        small_w = max(1, int(w * self._work_scale))
        small_h = max(1, int(h * self._work_scale))
        curr_gray_small = cv2.cvtColor(
            cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )

        if not self.enabled or not detections:
            self._prev_gray_small = curr_gray_small
            return detections

        filtered: List[Detection] = []
        for det in detections:
            area_ratio = det.area / frame_area
            if area_ratio < self.min_box_area_ratio or area_ratio > self.max_box_area_ratio:
                continue

            item = deepcopy(det)
            if item.class_name == "fire" and item.confidence < self.max_conf_for_flicker_check:
                if self.static_flicker_filter:
                    flicker = self._compute_roi_flicker(
                        curr_gray_small, self._prev_gray_small, item.bbox_xyxy
                    )
                    if flicker is not None:
                        item.meta["flicker_energy"] = round(flicker, 3)
                        if flicker < self.min_flicker_energy:
                            item.confidence *= self.flicker_penalty
                            item.meta["penalized_static"] = True

                if self.ycbcr_fire_check or self.incandescent_check:
                    fire_ratio, y_p98 = self._compute_fire_radiometry(frame_bgr, item.bbox_xyxy)
                    item.meta["ycbcr_fire_ratio"] = round(fire_ratio, 3)
                    item.meta["luminance_p98"] = round(y_p98, 1)
                    if self.ycbcr_fire_check and fire_ratio < self.min_fire_pixel_ratio:
                        item.confidence *= self.ycbcr_penalty
                        item.meta["penalized_ycbcr"] = True
                    if self.incandescent_check and y_p98 < self.min_incandescent_y_p98:
                        item.confidence *= self.incandescent_penalty
                        item.meta["penalized_reflective"] = True

            elif item.class_name == "smoke" and item.confidence < self.max_smoke_conf_for_flicker_check:
                if self.static_flicker_filter:
                    flicker = self._compute_roi_flicker(
                        curr_gray_small, self._prev_gray_small, item.bbox_xyxy
                    )
                    if flicker is not None:
                        item.meta["flicker_energy"] = round(flicker, 3)
                        if flicker < self.min_smoke_flicker_energy:
                            item.confidence *= self.flicker_penalty
                            item.meta["penalized_static"] = True

            filtered.append(item)

        self._prev_gray_small = curr_gray_small
        return filtered

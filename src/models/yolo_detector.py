"""Inference wrappers for Ultralytics (YOLOv8/YOLOv11/RT-DETR) and OpenCV baseline."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import os

# Ensure Ultralytics & Matplotlib cache/settings live inside the workspace (.cache/)
# so inference runs cleanly in restricted sandboxes, CI runners, and Docker containers.
_LOCAL_CACHE = Path(__file__).resolve().parents[2] / ".cache"
os.environ.setdefault("YOLO_CONFIG_DIR", str(_LOCAL_CACHE / "ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(_LOCAL_CACHE / "matplotlib"))
os.environ.setdefault("YOLO_OFFLINE", "true")

import cv2
import numpy as np

from .base import BaseDetector, Detection

CANONICAL_NAME_TO_ID = {"fire": 0, "smoke": 1}


def resolve_device(requested: str) -> str:
    """Resolve 'auto' to 'cuda:0' when available, otherwise 'cpu'."""
    if requested != "auto":
        return requested
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except ImportError:
        pass
    return "cpu"


class UltralyticsFireDetector(BaseDetector):
    """Wrapper around Ultralytics YOLO (v8/v11) and RT-DETR models for fire/smoke detection."""

    def __init__(
        self,
        weights_path: str,
        model_name: str = "yolo11s",
        device: str = "auto",
        half: bool = True,
        imgsz: int = 640,
        conf_raw: float = 0.15,
        iou_raw: float = 0.60,
        class_aliases: Optional[Dict[str, str]] = None,
    ) -> None:
        resolved_device = resolve_device(device)
        super().__init__(model_name=model_name, device=resolved_device)

        try:
            from ultralytics import RTDETR, YOLO
        except ImportError as exc:
            raise ImportError(
                "The 'ultralytics' package is required for UltralyticsFireDetector. "
                "Install it via `pip install -r requirements.txt` or run with `--preset opencv_baseline`."
            ) from exc

        weights_file = Path(weights_path)
        if not weights_file.exists():
            raise FileNotFoundError(
                f"Model weights not found at '{weights_path}'. "
                "Download D-Fire/FASDD pretrained weights into `weights/` (see README.md), "
                "pass `--weights <path>`, or run `--preset opencv_baseline` for a weight-free dry run."
            )

        self.weights_path = str(weights_file)
        self.half = bool(half and resolved_device.startswith("cuda"))
        self.imgsz = int(imgsz)
        self.conf_raw = float(conf_raw)
        self.iou_raw = float(iou_raw)
        self.class_aliases = {
            k.lower(): v.lower()
            for k, v in (
                class_aliases
                or {"fire": "fire", "flame": "fire", "flames": "fire", "smoke": "smoke", "fume": "smoke"}
            ).items()
        }

        if "rtdetr" in model_name.lower():
            self.model = RTDETR(self.weights_path)
        else:
            self.model = YOLO(self.weights_path)

    def predict(self, image_bgr: np.ndarray) -> List[Detection]:
        results = self.model.predict(
            source=image_bgr,
            imgsz=self.imgsz,
            conf=self.conf_raw,
            iou=self.iou_raw,
            device=self.device,
            half=self.half,
            verbose=False,
        )
        if not results:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        names_map = result.names or {}
        xyxy_arr = boxes.xyxy.detach().cpu().numpy()
        conf_arr = boxes.conf.detach().cpu().numpy()
        cls_arr = boxes.cls.detach().cpu().numpy().astype(int)

        detections: List[Detection] = []
        for coords, conf, raw_cls_id in zip(xyxy_arr, conf_arr, cls_arr):
            raw_label = str(names_map.get(int(raw_cls_id), str(raw_cls_id))).lower().strip()
            canonical = self.class_aliases.get(raw_label)
            if canonical is None:
                if int(raw_cls_id) in (0, 1):
                    canonical = "fire" if int(raw_cls_id) == 0 else "smoke"
                else:
                    continue

            detections.append(
                Detection(
                    bbox_xyxy=(float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])),
                    confidence=float(conf),
                    class_id=CANONICAL_NAME_TO_ID[canonical],
                    class_name=canonical,
                )
            )
        return detections


class OpenCVBaselineDetector(BaseDetector):
    """Classical YCbCr/HSV chromaticity + motion baseline detector (zero external weights).

    Useful for:
    1. Exp-0 classical baseline comparison (showing why pure color/motion heuristics fail on
       hard negatives like orange hi-vis vests in factory3.mp4 or yellow bollards in phone1/2).
    2. End-to-end pipeline verification & CI dry-runs on CPU-only environments without weights.
    """

    def __init__(self, model_name: str = "opencv_ycbcr_motion", imgsz: int = 640) -> None:
        super().__init__(model_name=model_name, device="cpu")
        self.imgsz = int(imgsz)
        self._prev_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None

    def predict(self, image_bgr: np.ndarray) -> List[Detection]:
        orig_h, orig_w = image_bgr.shape[:2]
        scale = min(self.imgsz / max(orig_w, 1), self.imgsz / max(orig_h, 1), 1.0)
        work_w = max(1, int(round(orig_w * scale)))
        work_h = max(1, int(round(orig_h * scale)))
        small = cv2.resize(image_bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

        # Celik & Demirel (2009) inspired YCbCr + HSV fire color rules
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        fire_mask = (
            (y_ch > 180)
            & (cr_ch > 145)
            & (cb_ch < 120)
            & (cr_ch.astype(np.int16) - cb_ch.astype(np.int16) > 40)
            & (h_ch <= 30)
            & (s_ch >= 110)
            & (v_ch >= 190)
        ).astype(np.uint8) * 255

        # Motion-assisted low-saturation smoke mask (dark or gray-white plume)
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            diff = cv2.absdiff(gray, self._prev_gray)
            motion_mask = (diff > 10).astype(np.uint8)
        else:
            motion_mask = np.zeros_like(gray, dtype=np.uint8)
        self._prev_gray = gray

        smoke_mask = (
            (motion_mask > 0)
            & (s_ch < 55)
            & (v_ch > 30)
            & (v_ch < 220)
        ).astype(np.uint8) * 255

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fire_mask = cv2.morphologyEx(fire_mask, cv2.MORPH_OPEN, kernel)
        fire_mask = cv2.dilate(fire_mask, kernel, iterations=2)
        smoke_mask = cv2.morphologyEx(smoke_mask, cv2.MORPH_OPEN, kernel)
        smoke_mask = cv2.dilate(smoke_mask, kernel, iterations=3)

        detections: List[Detection] = []
        inv_scale = 1.0 / scale
        frame_area = float(work_w * work_h)

        for cls_name, mask, min_area_ratio, base_boost in [
            ("fire", fire_mask, 0.0005, 0.35),
            ("smoke", smoke_mask, 0.0040, 0.22),
        ]:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area < frame_area * min_area_ratio:
                    continue
                x, y, w, h = cv2.boundingRect(cnt)
                fill_ratio = area / max(float(w * h), 1.0)
                roi_v = float(np.mean(v_ch[y : y + h, x : x + w])) / 255.0
                conf = min(0.92, base_boost + 0.35 * fill_ratio + 0.18 * roi_v)
                detections.append(
                    Detection(
                        bbox_xyxy=(
                            x * inv_scale,
                            y * inv_scale,
                            (x + w) * inv_scale,
                            (y + h) * inv_scale,
                        ),
                        confidence=float(conf),
                        class_id=CANONICAL_NAME_TO_ID[cls_name],
                        class_name=cls_name,
                        meta={"source": "opencv_baseline"},
                    )
                )

        return detections


def build_detector(cfg: Dict[str, Any]) -> BaseDetector:
    """Factory that constructs the configured detector backend."""
    model_cfg = cfg["model"]
    backend = str(model_cfg.get("backend", "ultralytics")).lower()

    if backend == "opencv_baseline":
        return OpenCVBaselineDetector(
            model_name=str(model_cfg.get("name", "opencv_ycbcr_motion")),
            imgsz=int(model_cfg.get("imgsz", 640)),
        )

    if backend == "ultralytics":
        return UltralyticsFireDetector(
            weights_path=str(model_cfg["weights"]),
            model_name=str(model_cfg.get("name", "yolo11s")),
            device=str(model_cfg.get("device", "auto")),
            half=bool(model_cfg.get("half", True)),
            imgsz=int(model_cfg.get("imgsz", 640)),
            conf_raw=float(model_cfg.get("conf_raw", 0.15)),
            iou_raw=float(model_cfg.get("iou_raw", 0.60)),
            class_aliases=model_cfg.get("class_aliases"),
        )

    raise ValueError(f"Unsupported model backend: '{backend}'")

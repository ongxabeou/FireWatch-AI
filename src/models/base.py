"""Abstract detector interface and canonical Detection data structure."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class Detection:
    """Single object detection in pixel xyxy coordinates of the original frame."""

    bbox_xyxy: Tuple[float, float, float, float]
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def width(self) -> float:
        return max(0.0, self.bbox_xyxy[2] - self.bbox_xyxy[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox_xyxy[3] - self.bbox_xyxy[1])

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bbox_xyxy": [round(float(v), 2) for v in self.bbox_xyxy],
            "confidence": round(float(self.confidence), 4),
            "class_id": int(self.class_id),
            "class_name": str(self.class_name),
            "track_id": self.track_id,
            "meta": self.meta,
        }


class BaseDetector(ABC):
    """Abstract base class for all fire & smoke detectors."""

    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.model_name = model_name
        self.device = device

    @abstractmethod
    def predict(self, image_bgr: np.ndarray) -> List[Detection]:
        """Run inference on a single BGR frame and return canonical Detections."""

    def warmup(self, imgsz: int = 640, steps: int = 3) -> None:
        """Optional model warmup to stabilize CUDA/cuDNN timings."""
        dummy = np.zeros((imgsz, imgsz, 3), dtype=np.uint8)
        for _ in range(steps):
            self.predict(dummy)

    def reset(self) -> None:
        """Reset any internal temporal state when switching to a new video."""
        return None

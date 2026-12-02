"""Model wrappers and factory for Fire & Smoke detectors."""

from .base import BaseDetector, Detection
from .yolo_detector import (
    OpenCVBaselineDetector,
    UltralyticsFireDetector,
    build_detector,
)

__all__ = [
    "BaseDetector",
    "Detection",
    "UltralyticsFireDetector",
    "OpenCVBaselineDetector",
    "build_detector",
]

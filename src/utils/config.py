"""Configuration loader, preset applicator, and deterministic seed helper."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, Optional
import os
import random

import numpy as np
import yaml


def load_config(config_path: str | Path = "configs/config.yaml") -> Dict[str, Any]:
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid YAML configuration format in: {path}")
    return cfg


def apply_preset(cfg: Dict[str, Any], preset_name: Optional[str]) -> Dict[str, Any]:
    """Return a deep-copied config with a candidate preset applied."""
    updated = deepcopy(cfg)
    if not preset_name:
        return updated

    presets = updated.get("model", {}).get("presets", {})
    if preset_name not in presets:
        available = ", ".join(sorted(presets.keys()))
        raise KeyError(f"Unknown preset '{preset_name}'. Available presets: {available}")

    preset = presets[preset_name]
    for key in ("backend", "name", "weights", "imgsz"):
        if key in preset:
            updated["model"][key] = preset[key]
    if "postprocessing_enabled" in preset:
        updated["postprocessing"]["enabled"] = bool(preset["postprocessing_enabled"])
    return updated


def set_deterministic_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

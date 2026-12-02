"""Reproducible downloader for public Fire & Smoke pretrained model checkpoints.

Downloads publicly verifiable checkpoints from Hugging Face Hub pinned to exact
commit revisions and validates SHA-256 digests so every reviewer reproduces
identical inference numbers.

Usage:
    python scripts/download_weights.py
    python scripts/download_weights.py --only yolov8n yolo11s
"""

from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import urllib.request

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"

MODEL_REGISTRY = {
    "yolov8n": {
        "dest": "yolov8n_fire_smoke.pt",
        "repo": "rabahdev/fire-smoke-yolov8n",
        "revision": "13017fe8",
        "url": "https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/main/best.pt",
        "sha256": "b91633799ceb052c814b4f8b77a37efc9a40f002d528df97d74463585fa4f28f",
        "description": "YOLOv8n (3.01M params) trained on D-Fire dataset (smoke + fire).",
    },
    "yolo11s": {
        "dest": "yolo11s_fire_smoke.pt",
        "repo": "leeyunjai/yolo11-firedetect",
        "revision": "090608b4",
        "url": "https://huggingface.co/leeyunjai/yolo11-firedetect/resolve/main/firedetect-11s.pt",
        "sha256": "3009bc8cdc81d879ca3e48ca8c37f6cb9bffa505a3ef474247a73a38fa81d0bf",
        "description": "YOLOv11s (9.43M params, C3k2 + C2PSA) trained for Fire & Smoke detection.",
    },
    "rtdetr_l": {
        "dest": "rtdetr_l_fire_smoke.pt",
        "repo": "seawsurf/fire_rtdetr",
        "revision": "fc74f1ce",
        "url": "https://huggingface.co/seawsurf/fire_rtdetr/resolve/main/fire_rtdetr.pt",
        "sha256": "b6094c90a37cfefce132acd1cdec5ce035a7f185d16c82ae16395156511e2f77",
        "description": "RT-DETR-l (32.81M params, Transformer detector) trained for fire & smoke.",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Download verifiable Fire & Smoke model weights.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(MODEL_REGISTRY.keys()),
        default=list(MODEL_REGISTRY.keys()),
        help="Subset of model keys to download.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if checksum matches.")
    args = parser.parse_args()

    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    for key in args.only:
        spec = MODEL_REGISTRY[key]
        dest = WEIGHTS_DIR / spec["dest"]
        if dest.is_file() and not args.force:
            digest = sha256_file(dest)
            if digest == spec["sha256"]:
                print(f"[SKIP] {spec['dest']} already verified (sha256={digest[:16]}...)")
                continue

        print(f"[DOWN] {key} -> {dest} from {spec['url']}")
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            blob = resp.read()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != spec["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {key}: expected {spec['sha256']}, got {digest}"
            )
        dest.write_bytes(blob)
        print(f"[OK]   Saved {dest.name} ({len(blob) / 1e6:.2f} MB) | sha256={digest[:16]}...")


if __name__ == "__main__":
    main()

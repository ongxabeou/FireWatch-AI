"""Extract and visualize False Positive (FP) and False Negative (FN) failure cases.

Usage:
    python evaluation/visualize_failures.py \
        --predictions data/outputs/opencv_ycbcr_motion_improved/predictions.json \
        --gt data/ground_truth/annotations.json
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import argparse
import json
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.base import Detection
from src.utils import create_montage, draw_detections, draw_hud, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="[ORBRO Vina] Task A1 — Automated FP / FN Failure Case Extractor & Visualizer"
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--predictions", type=str, required=True, help="Path to predictions.json.")
    parser.add_argument("--gt", type=str, default=None, help="Path to annotations.json (overrides config).")
    parser.add_argument("--target-class", type=str, default="any_hazard", choices=["fire", "smoke", "any_hazard"])
    parser.add_argument("--max-per-video", type=int, default=None, help="Max FP/FN samples per video.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output folder for failure visuals.")
    return parser.parse_args()


def _in_segments(frame_idx: int, segments: List[List[int]]) -> bool:
    return any(s <= frame_idx <= e for s, e in segments)


def _sample_evenly(items: List[Any], max_count: int) -> List[Any]:
    if len(items) <= max_count:
        return items
    indices = np.linspace(0, len(items) - 1, max_count, dtype=int)
    return [items[int(i)] for i in indices]


def _dict_to_detection(d: Dict[str, Any]) -> Detection:
    return Detection(
        bbox_xyxy=tuple(float(v) for v in d["bbox_xyxy"]),
        confidence=float(d["confidence"]),
        class_id=int(d["class_id"]),
        class_name=str(d["class_name"]),
        track_id=d.get("track_id"),
        meta=d.get("meta", {}),
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    pred_path = Path(args.predictions)
    if not pred_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {pred_path}")
    with pred_path.open("r", encoding="utf-8") as f:
        predictions = json.load(f)

    gt_path = Path(args.gt or cfg["paths"]["ground_truth_file"])
    with gt_path.open("r", encoding="utf-8") as f:
        gt_data = json.load(f)

    max_per_video = int(
        args.max_per_video or cfg.get("visualization", {}).get("max_failure_cases_per_video", 12)
    )
    montage_cols = int(cfg.get("visualization", {}).get("failure_montage_cols", 3))

    out_dir = Path(args.output_dir) if args.output_dir else (pred_path.parent / "failure_cases")
    fp_dir = out_dir / "FP"
    fn_dir = out_dir / "FN"
    fp_dir.mkdir(parents=True, exist_ok=True)
    fn_dir.mkdir(parents=True, exist_ok=True)

    gt_videos = gt_data.get("videos", {})
    fp_montage_imgs: List[np.ndarray] = []
    fn_montage_imgs: List[np.ndarray] = []
    manifest: Dict[str, Any] = {
        "run_name": predictions.get("run_name"),
        "target_class": args.target_class,
        "false_positives": [],
        "false_negatives": [],
    }

    for video_name, vpred in predictions.get("videos", {}).items():
        if video_name not in gt_videos:
            continue

        vgt = gt_videos[video_name]
        video_file = Path(vpred["metadata"]["path"])
        if not video_file.is_file():
            video_file = Path(cfg["paths"]["raw_videos_dir"]) / video_name
        if not video_file.is_file():
            print(f"[WARN] Video file missing for visualization: {video_file}")
            continue

        fire_segs = vgt.get("segments", {}).get("fire", [])
        smoke_segs = vgt.get("segments", {}).get("smoke", [])
        distractors = ", ".join(vgt.get("distractors", []))

        fp_records: List[Dict[str, Any]] = []
        fn_records: List[Dict[str, Any]] = []

        for frec in vpred.get("frames", []):
            fidx = int(frec["frame_idx"])
            dets = frec.get("detections", [])

            gt_fire = _in_segments(fidx, fire_segs)
            gt_smoke = _in_segments(fidx, smoke_segs)
            pr_fire = any(d["class_name"] == "fire" for d in dets)
            pr_smoke = any(d["class_name"] == "smoke" for d in dets)

            if args.target_class == "fire":
                gt_pos, pr_pos = gt_fire, pr_fire
            elif args.target_class == "smoke":
                gt_pos, pr_pos = gt_smoke, pr_smoke
            else:
                gt_pos, pr_pos = (gt_fire or gt_smoke), (pr_fire or pr_smoke)

            if not gt_pos and pr_pos:
                fp_records.append(frec)
            elif gt_pos and not pr_pos:
                fn_records.append(frec)

        sampled_fp = _sample_evenly(fp_records, max_per_video)
        sampled_fn = _sample_evenly(fn_records, max_per_video)

        if not sampled_fp and not sampled_fn:
            continue

        cap = cv2.VideoCapture(str(video_file))
        try:
            for kind, records, save_root, montage_buf, manifest_key in [
                ("FP", sampled_fp, fp_dir, fp_montage_imgs, "false_positives"),
                ("FN", sampled_fn, fn_dir, fn_montage_imgs, "false_negatives"),
            ]:
                for frec in records:
                    fidx = int(frec["frame_idx"])
                    ts = float(frec["timestamp_sec"])
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue

                    dets = [_dict_to_detection(d) for d in frec.get("detections", [])]
                    vis = draw_detections(frame, dets)
                    banner = f"FAILURE={kind} ({args.target_class}) | Context: {distractors[:42]}"
                    vis = draw_hud(
                        vis,
                        video_name=video_name,
                        frame_idx=fidx,
                        timestamp_sec=ts,
                        fps_instant=0.0,
                        detections=dets,
                        mode_label=kind,
                        extra_banner=banner,
                    )

                    out_img_path = save_root / f"{Path(video_name).stem}_f{fidx:05d}_{kind}.jpg"
                    cv2.imwrite(str(out_img_path), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
                    montage_buf.append(vis)
                    manifest[manifest_key].append(
                        {
                            "video": video_name,
                            "frame_idx": fidx,
                            "timestamp_sec": ts,
                            "num_detections": len(dets),
                            "distractors_context": vgt.get("distractors", []),
                            "saved_image": str(out_img_path),
                        }
                    )
        finally:
            cap.release()

        print(
            f"  -> {video_name:14s} | total_FP={len(fp_records):4d} (saved {len(sampled_fp):2d}) | "
            f"total_FN={len(fn_records):4d} (saved {len(sampled_fn):2d})"
        )

    fp_montage = create_montage(fp_montage_imgs[:18], cols=montage_cols)
    if fp_montage is not None:
        cv2.imwrite(str(out_dir / "fp_montage.jpg"), fp_montage, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    fn_montage = create_montage(fn_montage_imgs[:18], cols=montage_cols)
    if fn_montage is not None:
        cv2.imwrite(str(out_dir / "fn_montage.jpg"), fn_montage, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    manifest_path = out_dir / "failure_cases_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(
        f"[DONE] Extracted {len(manifest['false_positives'])} FP and "
        f"{len(manifest['false_negatives'])} FN frames -> {out_dir}"
    )


if __name__ == "__main__":
    main()

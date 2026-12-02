"""Quantitative evaluation script for Task A1: Precision, Recall, F1, mAP, FAR, TTD, FPS, VRAM.

Usage:
    # Run inference + evaluation in one reproducible command:
    python evaluation/evaluate.py --config configs/config.yaml --preset yolo11s_improved

    # Evaluate an already saved predictions.json file:
    python evaluation/evaluate.py --predictions data/outputs/opencv_ycbcr_motion_improved/predictions.json
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import argparse
import json
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from main import run_inference_pipeline
from src.postprocessing.heuristics import compute_iou
from src.utils import apply_preset, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="[ORBRO Vina] Task A1 — Quantitative Evaluation & Benchmark Suite"
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--preset", type=str, default=None, help="Candidate model preset from config.yaml.")
    parser.add_argument("--predictions", type=str, default=None, help="Existing predictions.json (skips inference).")
    parser.add_argument("--benchmark", type=str, default=None, help="Optional existing benchmark.json path.")
    parser.add_argument("--gt", type=str, default=None, help="Temporal GT annotations JSON path.")
    parser.add_argument("--weights", type=str, default=None, help="Custom weights override.")
    parser.add_argument("--device", type=str, default=None, help="Device override.")
    parser.add_argument("--stride", type=int, default=None, help="Frame stride override.")
    parser.add_argument("--max-frames", type=int, default=None, help="Cap frames per video.")
    parser.add_argument("--disable-postprocessing", action="store_true", help="Force raw single-frame baseline.")
    parser.add_argument("--run-name", type=str, default=None, help="Output folder name for this run.")
    return parser.parse_args()


def _in_segments(frame_idx: int, segments: List[List[int]]) -> bool:
    for start_f, end_f in segments:
        if start_f <= frame_idx <= end_f:
            return True
    return False


def _safe_prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def compute_all_point_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute PASCAL VOC 2010+ / COCO all-point interpolated Average Precision."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_temporal_metrics(
    predictions: Dict[str, Any],
    gt_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute frame-level Precision/Recall/F1, FAR/min, and Time-to-Detect (TTD)."""
    gt_videos = gt_data.get("videos", {})
    pred_videos = predictions.get("videos", {})

    totals = {
        "fire": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        "smoke": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        "any_hazard": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
    }

    total_normal_sec = 0.0
    total_fp_frames_in_normal = 0
    total_fp_events_in_normal = 0
    ttd_fire_list: List[float] = []
    ttd_smoke_list: List[float] = []
    per_video_report: Dict[str, Any] = {}

    for video_name, vpred in pred_videos.items():
        if video_name not in gt_videos:
            continue

        vgt = gt_videos[video_name]
        fps = float(vpred.get("metadata", {}).get("fps") or vgt.get("fps") or 30.0)
        stride = int(vpred.get("metadata", {}).get("frame_stride", 1))
        sec_per_step = stride / max(fps, 1.0)

        fire_segs = vgt.get("segments", {}).get("fire", [])
        smoke_segs = vgt.get("segments", {}).get("smoke", [])

        v_counts = {
            "fire": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
            "smoke": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
            "any_hazard": {"tp": 0, "fp": 0, "fn": 0, "tn": 0},
        }

        normal_sec = 0.0
        fp_frames_normal = 0
        fp_events_normal = 0
        prev_was_normal_fp = False

        fire_onset = fire_segs[0][0] if fire_segs and fire_segs[0][0] > 0 else None
        smoke_onset = smoke_segs[0][0] if smoke_segs and smoke_segs[0][0] > 0 else None
        first_fire_hit: Optional[int] = None
        first_smoke_hit: Optional[int] = None

        for frec in vpred.get("frames", []):
            fidx = int(frec["frame_idx"])
            dets = frec.get("detections", [])

            gt_fire = _in_segments(fidx, fire_segs)
            gt_smoke = _in_segments(fidx, smoke_segs)
            gt_any = gt_fire or gt_smoke

            pr_fire = any(d["class_name"] == "fire" for d in dets)
            pr_smoke = any(d["class_name"] == "smoke" for d in dets)
            pr_any = pr_fire or pr_smoke

            for cls_key, gt_pos, pr_pos in [
                ("fire", gt_fire, pr_fire),
                ("smoke", gt_smoke, pr_smoke),
                ("any_hazard", gt_any, pr_any),
            ]:
                if gt_pos and pr_pos:
                    v_counts[cls_key]["tp"] += 1
                    totals[cls_key]["tp"] += 1
                elif not gt_pos and pr_pos:
                    v_counts[cls_key]["fp"] += 1
                    totals[cls_key]["fp"] += 1
                elif gt_pos and not pr_pos:
                    v_counts[cls_key]["fn"] += 1
                    totals[cls_key]["fn"] += 1
                else:
                    v_counts[cls_key]["tn"] += 1
                    totals[cls_key]["tn"] += 1

            # False Alarm Rate tracking on purely normal segments
            if not gt_any:
                normal_sec += sec_per_step
                if pr_any:
                    fp_frames_normal += 1
                    if not prev_was_normal_fp:
                        fp_events_normal += 1
                    prev_was_normal_fp = True
                else:
                    prev_was_normal_fp = False
            else:
                prev_was_normal_fp = False

            # Time-to-Detect (TTD) tracking after onset
            if fire_onset is not None and fidx >= fire_onset and pr_fire and first_fire_hit is None:
                first_fire_hit = fidx
            if smoke_onset is not None and fidx >= smoke_onset and pr_smoke and first_smoke_hit is None:
                first_smoke_hit = fidx

        total_normal_sec += normal_sec
        total_fp_frames_in_normal += fp_frames_normal
        total_fp_events_in_normal += fp_events_normal

        ttd_fire_sec = (
            round((first_fire_hit - fire_onset) / fps, 3)
            if (fire_onset is not None and first_fire_hit is not None)
            else None
        )
        ttd_smoke_sec = (
            round((first_smoke_hit - smoke_onset) / fps, 3)
            if (smoke_onset is not None and first_smoke_hit is not None)
            else None
        )
        if ttd_fire_sec is not None:
            ttd_fire_list.append(ttd_fire_sec)
        if ttd_smoke_sec is not None:
            ttd_smoke_list.append(ttd_smoke_sec)

        per_video_report[video_name] = {
            "domain": vgt.get("domain", "unknown"),
            "frames_evaluated": len(vpred.get("frames", [])),
            "fire": _safe_prf(v_counts["fire"]["tp"], v_counts["fire"]["fp"], v_counts["fire"]["fn"]),
            "smoke": _safe_prf(v_counts["smoke"]["tp"], v_counts["smoke"]["fp"], v_counts["smoke"]["fn"]),
            "any_hazard": _safe_prf(
                v_counts["any_hazard"]["tp"], v_counts["any_hazard"]["fp"], v_counts["any_hazard"]["fn"]
            ),
            "normal_duration_sec": round(normal_sec, 2),
            "fp_events_in_normal": fp_events_normal,
            "ttd_fire_sec": ttd_fire_sec,
            "ttd_smoke_sec": ttd_smoke_sec,
        }

    normal_min = total_normal_sec / 60.0
    return {
        "overall_frame_level": {
            "fire": _safe_prf(totals["fire"]["tp"], totals["fire"]["fp"], totals["fire"]["fn"]),
            "smoke": _safe_prf(totals["smoke"]["tp"], totals["smoke"]["fp"], totals["smoke"]["fn"]),
            "any_hazard": _safe_prf(
                totals["any_hazard"]["tp"], totals["any_hazard"]["fp"], totals["any_hazard"]["fn"]
            ),
        },
        "service_kpis": {
            "total_normal_duration_sec": round(total_normal_sec, 2),
            "fp_frames_in_normal": total_fp_frames_in_normal,
            "fp_events_in_normal": total_fp_events_in_normal,
            "far_events_per_min": round(total_fp_events_in_normal / normal_min, 3) if normal_min > 0 else 0.0,
            "mean_ttd_fire_sec": round(float(np.mean(ttd_fire_list)), 3) if ttd_fire_list else None,
            "mean_ttd_smoke_sec": round(float(np.mean(ttd_smoke_list)), 3) if ttd_smoke_list else None,
        },
        "per_video": per_video_report,
    }


def evaluate_box_level_map(
    predictions: Dict[str, Any],
    boxes_gt_dir: Path,
    iou_threshold: float = 0.50,
    smoke_aux_iou: float = 0.30,
) -> Optional[Dict[str, Any]]:
    """Compute Box-level Precision, Recall, AP@IoU, and mAP if spatial box GT exists.

    Expected optional file per video: `data/ground_truth/boxes/<video_stem>.json`:
    {
      "frames": {
        "120": [{"class_name": "fire", "bbox_xyxy": [x1, y1, x2, y2]}, ...]
      }
    }
    """
    if not boxes_gt_dir.exists():
        return None

    gt_files = list(boxes_gt_dir.glob("*.json"))
    if not gt_files:
        return None

    def _eval_class(target_cls: str, iou_thr: float) -> Dict[str, Any]:
        preds_flat: List[Tuple[float, str, int, Tuple[float, float, float, float]]] = []
        gt_lookup: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
        total_gt = 0

        for gt_file in gt_files:
            with gt_file.open("r", encoding="utf-8") as f:
                box_gt = json.load(f)
            video_name = box_gt.get("video_name", f"{gt_file.stem}.mp4")
            vpred = predictions.get("videos", {}).get(video_name)
            if not vpred:
                continue

            pred_by_frame = {int(r["frame_idx"]): r["detections"] for r in vpred.get("frames", [])}
            for fidx_str, gt_boxes in box_gt.get("frames", {}).items():
                fidx = int(fidx_str)
                if fidx not in pred_by_frame:
                    continue
                cls_gts = [
                    {"bbox": tuple(b["bbox_xyxy"]), "matched": False}
                    for b in gt_boxes
                    if b.get("class_name") == target_cls
                ]
                gt_lookup[(video_name, fidx)] = cls_gts
                total_gt += len(cls_gts)

                for det in pred_by_frame.get(fidx, []):
                    if det.get("class_name") == target_cls:
                        preds_flat.append(
                            (float(det["confidence"]), video_name, fidx, tuple(det["bbox_xyxy"]))
                        )

        preds_flat.sort(key=lambda x: x[0], reverse=True)
        tp_flags = np.zeros(len(preds_flat), dtype=np.float64)
        fp_flags = np.zeros(len(preds_flat), dtype=np.float64)

        for idx, (_, vname, fidx, pbox) in enumerate(preds_flat):
            gts = gt_lookup.get((vname, fidx), [])
            best_iou = 0.0
            best_j = -1
            for j, gt_item in enumerate(gts):
                if gt_item["matched"]:
                    continue
                iou = compute_iou(pbox, gt_item["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_j >= 0 and best_iou >= iou_thr:
                gts[best_j]["matched"] = True
                tp_flags[idx] = 1.0
            else:
                fp_flags[idx] = 1.0

        cum_tp = np.cumsum(tp_flags)
        cum_fp = np.cumsum(fp_flags)
        recalls = cum_tp / max(total_gt, 1)
        precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
        ap = compute_all_point_ap(recalls, precisions) if total_gt > 0 else 0.0

        tp_sum = int(np.sum(tp_flags))
        fp_sum = int(np.sum(fp_flags))
        fn_sum = max(0, total_gt - tp_sum)
        summary = _safe_prf(tp_sum, fp_sum, fn_sum)
        summary["ap"] = round(ap, 4)
        summary["iou_threshold"] = iou_thr
        summary["total_gt_boxes"] = total_gt
        return summary

    fire_res = _eval_class("fire", iou_threshold)
    smoke_res = _eval_class("smoke", iou_threshold)
    smoke_aux = _eval_class("smoke", smoke_aux_iou)
    valid_aps = [r["ap"] for r in (fire_res, smoke_res) if r["total_gt_boxes"] > 0]
    map_val = round(float(np.mean(valid_aps)), 4) if valid_aps else 0.0

    return {
        "iou_threshold": iou_threshold,
        "mAP": map_val,
        "fire": fire_res,
        "smoke": smoke_res,
        "smoke_aux_low_iou": smoke_aux,
    }


def format_markdown_summary(report: Dict[str, Any]) -> str:
    """Format evaluation metrics into a copy-paste-ready Markdown summary table."""
    meta = report["experiment"]
    ov = report["temporal_evaluation"]["overall_frame_level"]
    kpi = report["temporal_evaluation"]["service_kpis"]
    box_ev = report.get("box_level_evaluation")
    bench = report.get("benchmark")

    lines = [
        f"# Evaluation Summary — `{meta['run_name']}`",
        "",
        f"- **Model:** `{meta['model_name']}` (`{meta['backend']}` on `{meta['device']}`)",
        f"- **Post-Processing Enabled:** `{meta['postprocessing_enabled']}`",
        "",
        "## 1. Frame-Level Accuracy Metrics (Across All Evaluated ORBRO `a1_fire` Videos)",
        "",
        "| Class | TP | FP | FN | Precision | Recall | F1-Score |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cls_name in ("fire", "smoke", "any_hazard"):
        r = ov[cls_name]
        lines.append(
            f"| **{cls_name}** | {r['tp']} | {r['fp']} | {r['fn']} | "
            f"{r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} |"
        )

    if box_ev:
        lines.extend(
            [
                "",
                f"## 1b. Spatial Bounding-Box Localization Metrics (`mAP@{box_ev['iou_threshold']:.2f}` = `{box_ev['mAP']:.4f}`)",
                "",
                "| Class / Criterion | GT Boxes | TP | FP | FN | Precision | Recall | F1-Score | AP |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for label, key in [
            (f"fire (IoU>={box_ev['fire']['iou_threshold']:.2f})", "fire"),
            (f"smoke (IoU>={box_ev['smoke']['iou_threshold']:.2f})", "smoke"),
            (f"smoke_aux (IoU>={box_ev['smoke_aux_low_iou']['iou_threshold']:.2f})", "smoke_aux_low_iou"),
        ]:
            br = box_ev[key]
            lines.append(
                f"| **{label}** | {br['total_gt_boxes']} | {br['tp']} | {br['fp']} | {br['fn']} | "
                f"{br['precision']:.4f} | {br['recall']:.4f} | {br['f1']:.4f} | {br['ap']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Service-Level CCTV KPIs",
            "",
            f"- **Normal Video Evaluated:** `{kpi['total_normal_duration_sec']}s`",
            f"- **False Alarm Events in Normal Segments:** `{kpi['fp_events_in_normal']}` (`{kpi['far_events_per_min']} events/min`)",
            f"- **Mean Time-to-Detect (Fire):** `{kpi['mean_ttd_fire_sec']}s`",
            f"- **Mean Time-to-Detect (Smoke):** `{kpi['mean_ttd_smoke_sec']}s`",
            "",
            "## 3. Per-Video Breakdown",
            "",
            "| Video | Domain | Frames | Fire P / R / F1 | Smoke P / R / F1 | Normal FP Events | TTD Fire (s) |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for vname, vr in report["temporal_evaluation"]["per_video"].items():
        fr, sr = vr["fire"], vr["smoke"]
        lines.append(
            f"| `{vname}` | {vr['domain']} | {vr['frames_evaluated']} | "
            f"{fr['precision']:.2f} / {fr['recall']:.2f} / {fr['f1']:.2f} | "
            f"{sr['precision']:.2f} / {sr['recall']:.2f} / {sr['f1']:.2f} | "
            f"{vr['fp_events_in_normal']} | {vr['ttd_fire_sec']} |"
        )

    if bench:
        hw = bench["hardware_environment"]
        tp = bench["throughput"]
        mem = bench["memory_and_utilization"]
        proj = bench["reference_hardware_projection"]
        lines.extend(
            [
                "",
                "## 4. Runtime Performance & Resource Telemetry `[MEASURED]`",
                "",
                f"- **Host Hardware:** OS=`{hw['os']}`, CPU=`{hw['cpu_processor']}` ({hw['cpu_logical_threads']} threads), GPU=`{hw['gpu_name']}`, RAM=`{hw['ram_total_gb']} GB`",
                f"- **Inference FPS:** `{tp['inference_fps']}` FPS (`mean={bench['latency_ms']['inference']['mean_ms']} ms`, `p95={bench['latency_ms']['inference']['p95_ms']} ms`)",
                f"- **End-to-End Pipeline FPS:** `{tp['end_to_end_fps']}` FPS (`mean={bench['latency_ms']['end_to_end']['mean_ms']} ms`)",
                f"- **System RAM Peak RSS:** `{mem['ram_peak_rss_mb']} MB` (delta `+{mem['ram_delta_mb']} MB`)",
                f"- **GPU Peak VRAM (PyTorch / NVML):** `{mem['gpu_vram_torch_peak_mb']} MB` / `{mem['gpu_vram_nvml_peak_mb']} MB`",
                f"- **GPU Utilization (Mean / Peak):** `{mem['gpu_util_mean_pct']}%` / `{mem['gpu_util_peak_pct']}%`",
                "",
                f"### Reference Projection ({proj.get('tag', 'ESTIMATED')})",
                f"- **Target:** {proj.get('target_hardware')}",
                f"- **Basis:** {proj.get('basis')}",
            ]
        )
        if "estimated_inference_ms_range" in proj:
            ms_lo, ms_hi = proj["estimated_inference_ms_range"]
            fps_lo, fps_hi = proj["estimated_inference_fps_range"]
            lines.append(
                f"- **Projected Inference Latency / Throughput:** `{ms_lo}–{ms_hi} ms` (`{fps_lo}–{fps_hi} FPS`)"
            )
            lines.append(
                f"- **Projected End-to-End Single-Stream Throughput (Conservative):** `{proj['estimated_e2e_fps_conservative']} FPS`"
            )
        elif "estimated_inference_ms" in proj:
            lines.append(
                f"- **Projected Inference Latency / Throughput:** `{proj['estimated_inference_ms']} ms` (`{proj['estimated_inference_fps']} FPS`)"
            )
            lines.append(
                f"- **Projected End-to-End Single-Stream Throughput:** `{proj['estimated_e2e_fps_single_stream']} FPS`"
            )

    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_preset(cfg, args.preset)

    if args.weights:
        cfg["model"]["weights"] = args.weights
    if args.device:
        cfg["model"]["device"] = args.device
    if args.stride is not None:
        cfg["video"]["frame_stride"] = args.stride
    if args.max_frames is not None:
        cfg["video"]["max_frames"] = args.max_frames
    if args.disable_postprocessing:
        cfg["postprocessing"]["enabled"] = False

    gt_path = Path(args.gt or cfg["paths"]["ground_truth_file"])
    if not gt_path.is_file():
        raise FileNotFoundError(f"Ground truth annotations file not found: {gt_path}")
    with gt_path.open("r", encoding="utf-8") as f:
        gt_data = json.load(f)

    if args.predictions:
        pred_path = Path(args.predictions)
        with pred_path.open("r", encoding="utf-8") as f:
            predictions = json.load(f)
        run_dir = pred_path.parent
        bench_path = Path(args.benchmark) if args.benchmark else (run_dir / "benchmark.json")
        benchmark = None
        if bench_path.is_file():
            with bench_path.open("r", encoding="utf-8") as f:
                benchmark = json.load(f)
    else:
        run_res = run_inference_pipeline(
            cfg=cfg,
            save_video=False,
            run_name=args.run_name,
        )
        predictions = run_res["predictions"]
        benchmark = run_res["benchmark"]
        run_dir = Path(run_res["run_dir"])

    temporal_eval = evaluate_temporal_metrics(predictions, gt_data)
    box_eval = evaluate_box_level_map(
        predictions=predictions,
        boxes_gt_dir=Path(cfg["paths"]["ground_truth_boxes_dir"]),
        iou_threshold=float(cfg["evaluation"].get("iou_threshold", 0.50)),
        smoke_aux_iou=float(cfg["evaluation"].get("smoke_aux_iou_threshold", 0.30)),
    )

    report = {
        "experiment": {
            "run_name": predictions.get("run_name", "unknown"),
            "model_name": predictions.get("model_name", "unknown"),
            "backend": predictions.get("backend", "unknown"),
            "device": predictions.get("device", "unknown"),
            "postprocessing_enabled": predictions.get("postprocessing_enabled", True),
            "ground_truth_file": str(gt_path),
            "iou_threshold": float(cfg["evaluation"].get("iou_threshold", 0.50)),
        },
        "temporal_evaluation": temporal_eval,
        "box_level_evaluation": box_eval,
        "benchmark": benchmark,
    }

    report_json_path = run_dir / "eval_report.json"
    summary_md_path = run_dir / "eval_summary.md"
    with report_json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md_text = format_markdown_summary(report)
    with summary_md_path.open("w", encoding="utf-8") as f:
        f.write(md_text)

    print("\n" + md_text)
    print(f"[DONE] Saved evaluation JSON -> {report_json_path}")
    print(f"       Saved evaluation MD   -> {summary_md_path}")


if __name__ == "__main__":
    main()

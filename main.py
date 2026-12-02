"""Pipeline entrypoint for Fire & Smoke Detection inference and demo generation.

Example usage:
    python main.py --config configs/config.yaml --preset yolo11s_improved --save-video
    python main.py --preset opencv_baseline --stride 5 --max-frames 60
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import argparse
import json
import sys
import time

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import VideoStreamLoader, discover_videos
from src.models import build_detector
from src.postprocessing import PostProcessingPipeline
from src.utils import (
    BenchmarkTracker,
    apply_preset,
    draw_detections,
    draw_hud,
    load_config,
    set_deterministic_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="[ORBRO Vina] Task A1 — Fire & Smoke Detection Inference Pipeline"
    )
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        help="Model preset from config.yaml (yolov8n, yolo11s_raw, yolo11s_improved, rtdetr_l, opencv_baseline).",
    )
    parser.add_argument("--source", type=str, default=None, help="Video file or directory (overrides config).")
    parser.add_argument("--weights", type=str, default=None, help="Custom model weights path (overrides config).")
    parser.add_argument("--device", type=str, default=None, help="Device override ('auto', 'cuda:0', 'cpu').")
    parser.add_argument("--stride", type=int, default=None, help="Frame stride override (1 = every frame).")
    parser.add_argument("--max-frames", type=int, default=None, help="Cap frames per video (useful for quick runs).")
    parser.add_argument("--disable-postprocessing", action="store_true", help="Force raw baseline mode.")
    parser.add_argument("--save-video", action="store_true", help="Export annotated demo videos.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for output predictions & videos.")
    parser.add_argument("--run-name", type=str, default=None, help="Subdirectory tag for this experiment run.")
    return parser.parse_args()


def run_inference_pipeline(
    cfg: Dict[str, Any],
    source_override: Optional[str] = None,
    save_video: bool = False,
    output_dir: Optional[str | Path] = None,
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute end-to-end inference across all target videos and record benchmarks."""
    set_deterministic_seed(int(cfg.get("project", {}).get("seed", 42)))

    source_path = source_override or cfg["paths"]["raw_videos_dir"]
    video_paths = discover_videos(source_path)

    base_out = Path(output_dir or cfg["paths"]["outputs_dir"])
    pp_enabled = bool(cfg.get("postprocessing", {}).get("enabled", True))
    mode_tag = "improved" if pp_enabled else "baseline"
    model_name = str(cfg["model"].get("name", "detector"))
    exp_tag = run_name or f"{model_name}_{mode_tag}"

    run_dir = base_out / exp_tag
    videos_out_dir = run_dir / "videos"
    run_dir.mkdir(parents=True, exist_ok=True)
    if save_video:
        videos_out_dir.mkdir(parents=True, exist_ok=True)

    detector = build_detector(cfg)
    postprocessor = PostProcessingPipeline(cfg)

    eval_cfg = cfg.get("evaluation", {})
    tracker = BenchmarkTracker(
        warmup_frames=int(eval_cfg.get("warmup_frames", 15)),
        gpu_poll_interval_sec=float(eval_cfg.get("gpu_poll_interval_sec", 0.20)),
    )

    video_cfg = cfg.get("video", {})
    draw_hud_flag = bool(cfg.get("visualization", {}).get("draw_hud", True))

    print(
        f"[INFO] Starting run='{exp_tag}' | backend={cfg['model']['backend']} | "
        f"model={model_name} | device={detector.device} | postprocessing={pp_enabled} | "
        f"videos={len(video_paths)}"
    )

    detector.warmup(imgsz=int(cfg["model"].get("imgsz", 640)), steps=2)
    tracker.start()

    all_predictions: Dict[str, Any] = {
        "run_name": exp_tag,
        "model_name": model_name,
        "backend": cfg["model"]["backend"],
        "device": detector.device,
        "postprocessing_enabled": pp_enabled,
        "videos": {},
    }

    try:
        for vpath in video_paths:
            detector.reset()
            postprocessor.reset()

            loader = VideoStreamLoader(
                video_path=vpath,
                target_size=int(video_cfg.get("target_size", 640)),
                keep_aspect_ratio=bool(video_cfg.get("keep_aspect_ratio", True)),
                pad_value=int(video_cfg.get("pad_value", 114)),
                frame_stride=int(video_cfg.get("frame_stride", 1)),
                max_frames=video_cfg.get("max_frames"),
                return_preprocessed=False,
            )
            meta = loader.metadata

            writer: Optional[cv2.VideoWriter] = None
            if save_video:
                out_vid_path = videos_out_dir / f"{vpath.stem}_{mode_tag}.mp4"
                out_fps = cfg.get("visualization", {}).get("output_fps") or (
                    meta.fps / max(1, loader.frame_stride)
                )
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_vid_path), fourcc, float(out_fps), (meta.width, meta.height))

            frame_records: List[Dict[str, Any]] = []
            processed_count = 0

            try:
                for pkt in loader:
                    tracker.sync_cuda()
                    t_inf0 = time.perf_counter()
                    raw_dets = detector.predict(pkt.image_bgr)
                    tracker.sync_cuda()
                    inf_ms = (time.perf_counter() - t_inf0) * 1000.0

                    t_post0 = time.perf_counter()
                    final_dets = postprocessor.process(raw_dets, pkt.image_bgr)
                    post_ms = (time.perf_counter() - t_post0) * 1000.0

                    tracker.record_frame(
                        decode_ms=pkt.decode_ms,
                        preprocess_ms=pkt.preprocess_ms,
                        inference_ms=inf_ms,
                        postprocess_ms=post_ms,
                    )

                    frame_records.append(
                        {
                            "frame_idx": pkt.frame_idx,
                            "timestamp_sec": round(pkt.timestamp_sec, 4),
                            "detections": [d.to_dict() for d in final_dets],
                        }
                    )

                    if writer is not None:
                        vis = draw_detections(pkt.image_bgr, final_dets)
                        if draw_hud_flag:
                            total_ms = max(pkt.decode_ms + inf_ms + post_ms, 0.1)
                            vis = draw_hud(
                                vis,
                                video_name=meta.name,
                                frame_idx=pkt.frame_idx,
                                timestamp_sec=pkt.timestamp_sec,
                                fps_instant=1000.0 / total_ms,
                                detections=final_dets,
                                mode_label=mode_tag.upper(),
                            )
                        writer.write(vis)

                    processed_count += 1
            finally:
                if writer is not None:
                    writer.release()

            fire_frames = sum(
                1 for r in frame_records if any(d["class_name"] == "fire" for d in r["detections"])
            )
            smoke_frames = sum(
                1 for r in frame_records if any(d["class_name"] == "smoke" for d in r["detections"])
            )
            print(
                f"  -> {meta.name:14s} | {meta.width}x{meta.height} ({meta.orientation:9s}) | "
                f"processed={processed_count:4d} frames | fire_hits={fire_frames:4d} | smoke_hits={smoke_frames:4d}"
            )

            all_predictions["videos"][meta.name] = {
                "metadata": {
                    "path": meta.path,
                    "width": meta.width,
                    "height": meta.height,
                    "fps": meta.fps,
                    "total_frames": meta.total_frames,
                    "codec": meta.codec,
                    "frame_stride": loader.frame_stride,
                },
                "frames": frame_records,
            }
    finally:
        tracker.stop()

    benchmark_summary = tracker.summarize(
        model_name=model_name,
        ref_cfg=eval_cfg.get("reference_hardware"),
    )

    pred_path = run_dir / "predictions.json"
    bench_path = run_dir / "benchmark.json"
    with pred_path.open("w", encoding="utf-8") as f:
        json.dump(all_predictions, f, indent=2, ensure_ascii=False)
    BenchmarkTracker.save_json(benchmark_summary, bench_path)

    print(
        f"[DONE] Saved predictions -> {pred_path}\n"
        f"       Saved benchmark   -> {bench_path}\n"
        f"       Inference FPS={benchmark_summary['throughput']['inference_fps']:.2f} | "
        f"End-to-End FPS={benchmark_summary['throughput']['end_to_end_fps']:.2f} | "
        f"Peak RAM={benchmark_summary['memory_and_utilization']['ram_peak_rss_mb']:.1f} MB | "
        f"Peak GPU VRAM={benchmark_summary['memory_and_utilization']['gpu_vram_torch_peak_mb']:.1f} MB"
    )

    return {
        "run_dir": str(run_dir),
        "predictions_path": str(pred_path),
        "benchmark_path": str(bench_path),
        "predictions": all_predictions,
        "benchmark": benchmark_summary,
    }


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

    save_video = bool(args.save_video or cfg.get("visualization", {}).get("save_video", False))
    run_inference_pipeline(
        cfg=cfg,
        source_override=args.source,
        save_video=save_video,
        output_dir=args.output_dir,
        run_name=args.run_name,
    )


if __name__ == "__main__":
    main()

# Evaluation Summary — `exp2_yolo11s_raw`

- **Model:** `yolo11s` (`ultralytics` on `cpu`)
- **Post-Processing Enabled:** `False`

## 1. Frame-Level Accuracy Metrics (Across All Evaluated ORBRO `a1_fire` Videos)

| Class | TP | FP | FN | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire** | 1231 | 142 | 182 | 0.8966 | 0.8712 | 0.8837 |
| **smoke** | 145 | 2 | 1463 | 0.9864 | 0.0902 | 0.1652 |
| **any_hazard** | 1315 | 116 | 308 | 0.9189 | 0.8102 | 0.8612 |

## 1b. Spatial Bounding-Box Localization Metrics (`mAP@0.50` = `0.6271`)

| Class / Criterion | GT Boxes | TP | FP | FN | Precision | Recall | F1-Score | AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire (IoU>=0.50)** | 36 | 27 | 16 | 9 | 0.6279 | 0.7500 | 0.6835 | 0.6658 |
| **smoke (IoU>=0.50)** | 20 | 12 | 2 | 8 | 0.8571 | 0.6000 | 0.7059 | 0.5885 |
| **smoke_aux (IoU>=0.30)** | 20 | 12 | 2 | 8 | 0.8571 | 0.6000 | 0.7059 | 0.5885 |

## 2. Service-Level CCTV KPIs

- **Normal Video Evaluated:** `41.13s`
- **False Alarm Events in Normal Segments:** `23` (`33.553 events/min`)
- **Mean Time-to-Detect (Fire):** `0.448s`
- **Mean Time-to-Detect (Smoke):** `2.0s`

## 3. Per-Video Breakdown

| Video | Domain | Frames | Fire P / R / F1 | Smoke P / R / F1 | Normal FP Events | TTD Fire (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `factory1.mp4` | fixed_cctv_warehouse | 39 | 1.00 / 0.83 / 0.90 | 1.00 / 0.46 / 0.63 | 0 | 0.625 |
| `factory2.mp4` | fixed_cctv_factory | 39 | 1.00 / 0.90 / 0.95 | 1.00 / 0.89 / 0.94 | 0 | 0.542 |
| `factory3.mp4` | fixed_cctv_warehouse | 73 | 0.35 / 1.00 / 0.51 | 0.94 / 0.75 / 0.83 | 2 | 0.125 |
| `phone1.mp4` | handheld_outdoor_portrait | 314 | 0.94 / 0.96 / 0.95 | 1.00 / 0.06 / 0.11 | 0 | None |
| `phone2.mp4` | handheld_garage_portrait | 556 | 1.00 / 0.89 / 0.94 | 1.00 / 0.04 / 0.08 | 0 | None |
| `phone3.mp4` | handheld_outdoor_portrait | 658 | 0.83 / 0.80 / 0.81 | 0.92 / 0.02 / 0.05 | 21 | 0.5 |
| `phone4.mp4` | handheld_outdoor_portrait_smoke_only | 172 | 0.00 / 0.00 / 0.00 | 1.00 / 0.23 / 0.38 | 0 | None |

## 4. Runtime Performance & Resource Telemetry `[MEASURED]`

- **Host Hardware:** OS=`Windows-11-10.0.26300-SP0`, CPU=`11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz` (8 threads), GPU=`None (CPU-only)`, RAM=`15.73 GB`
- **Inference FPS:** `5.13` FPS (`mean=195.085 ms`, `p95=291.525 ms`)
- **End-to-End Pipeline FPS:** `4.7` FPS (`mean=212.739 ms`)
- **System RAM Peak RSS:** `568.76 MB` (delta `+135.88 MB`)
- **GPU Peak VRAM (PyTorch / NVML):** `0.0 MB` / `0.0 MB`
- **GPU Utilization (Mean / Peak):** `None%` / `None%`

### Reference Projection (ESTIMATED — Roofline Projection (from Published T4 TRT FP16 Reference))
- **Target:** Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti (12GB)
- **Basis:** Local host is CPU-only; anchored on Ultralytics published T4 TRT FP16 latency for yolo11s (2.50 ms @ 640px) scaled to RTX 3080 Ti via Roofline model (+2.0 ms NVDEC/post-process overhead).
- **Projected Inference Latency / Throughput:** `0.9–1.32 ms` (`755.7–1111.4 FPS`)
- **Projected End-to-End Single-Stream Throughput (Conservative):** `300.9 FPS`

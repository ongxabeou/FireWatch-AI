# Evaluation Summary — `exp3_yolo11s_improved`

- **Model:** `yolo11s` (`ultralytics` on `cpu`)
- **Post-Processing Enabled:** `True`

## 1. Frame-Level Accuracy Metrics (Across All Evaluated ORBRO `a1_fire` Videos)

| Class | TP | FP | FN | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire** | 1292 | 68 | 121 | 0.9500 | 0.9144 | 0.9318 |
| **smoke** | 201 | 3 | 1407 | 0.9853 | 0.1250 | 0.2219 |
| **any_hazard** | 1395 | 48 | 228 | 0.9667 | 0.8595 | 0.9100 |

## 1b. Spatial Bounding-Box Localization Metrics (`mAP@0.50` = `0.5501`)

| Class / Criterion | GT Boxes | TP | FP | FN | Precision | Recall | F1-Score | AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire (IoU>=0.50)** | 36 | 20 | 15 | 16 | 0.5714 | 0.5556 | 0.5634 | 0.5002 |
| **smoke (IoU>=0.50)** | 20 | 12 | 1 | 8 | 0.9231 | 0.6000 | 0.7273 | 0.6000 |
| **smoke_aux (IoU>=0.30)** | 20 | 12 | 1 | 8 | 0.9231 | 0.6000 | 0.7273 | 0.6000 |

## 2. Service-Level CCTV KPIs

- **Normal Video Evaluated:** `41.13s`
- **False Alarm Events in Normal Segments:** `7` (`10.212 events/min`)
- **Mean Time-to-Detect (Fire):** `0.708s`
- **Mean Time-to-Detect (Smoke):** `2.0s`

## 3. Per-Video Breakdown

| Video | Domain | Frames | Fire P / R / F1 | Smoke P / R / F1 | Normal FP Events | TTD Fire (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `factory1.mp4` | fixed_cctv_warehouse | 39 | 1.00 / 0.74 / 0.85 | 1.00 / 0.46 / 0.63 | 0 | 1.25 |
| `factory2.mp4` | fixed_cctv_factory | 39 | 1.00 / 0.85 / 0.92 | 1.00 / 0.89 / 0.94 | 0 | 0.75 |
| `factory3.mp4` | fixed_cctv_warehouse | 73 | 0.89 / 0.94 / 0.92 | 1.00 / 0.80 / 0.89 | 1 | 0.333 |
| `phone1.mp4` | handheld_outdoor_portrait | 314 | 0.93 / 1.00 / 0.96 | 1.00 / 0.07 / 0.13 | 0 | None |
| `phone2.mp4` | handheld_garage_portrait | 556 | 1.00 / 0.94 / 0.97 | 1.00 / 0.08 / 0.16 | 0 | None |
| `phone3.mp4` | handheld_outdoor_portrait | 658 | 0.91 / 0.85 / 0.88 | 0.86 / 0.04 / 0.07 | 6 | 0.5 |
| `phone4.mp4` | handheld_outdoor_portrait_smoke_only | 172 | 0.00 / 0.00 / 0.00 | 1.00 / 0.35 / 0.52 | 0 | None |

## 4. Runtime Performance & Resource Telemetry `[MEASURED]`

- **Host Hardware:** OS=`Windows-11-10.0.26300-SP0`, CPU=`11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz` (8 threads), GPU=`None (CPU-only)`, RAM=`15.73 GB`
- **Inference FPS:** `4.61` FPS (`mean=216.695 ms`, `p95=332.436 ms`)
- **End-to-End Pipeline FPS:** `4.15` FPS (`mean=241.21 ms`)
- **System RAM Peak RSS:** `575.48 MB` (delta `+142.3 MB`)
- **GPU Peak VRAM (PyTorch / NVML):** `0.0 MB` / `0.0 MB`
- **GPU Utilization (Mean / Peak):** `None%` / `None%`

### Reference Projection (ESTIMATED — Roofline Projection (from Published T4 TRT FP16 Reference))
- **Target:** Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti (12GB)
- **Basis:** Local host is CPU-only; anchored on Ultralytics published T4 TRT FP16 latency for yolo11s (2.50 ms @ 640px) scaled to RTX 3080 Ti via Roofline model (+2.0 ms NVDEC/post-process overhead).
- **Projected Inference Latency / Throughput:** `0.9–1.32 ms` (`755.7–1111.4 FPS`)
- **Projected End-to-End Single-Stream Throughput (Conservative):** `300.9 FPS`

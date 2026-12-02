# Evaluation Summary — `exp1_yolov8n_baseline`

- **Model:** `yolov8n` (`ultralytics` on `cpu`)
- **Post-Processing Enabled:** `False`

## 1. Frame-Level Accuracy Metrics (Across All Evaluated ORBRO `a1_fire` Videos)

| Class | TP | FP | FN | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire** | 207 | 5 | 1206 | 0.9764 | 0.1465 | 0.2548 |
| **smoke** | 62 | 65 | 1546 | 0.4882 | 0.0386 | 0.0715 |
| **any_hazard** | 226 | 67 | 1397 | 0.7713 | 0.1392 | 0.2359 |

## 1b. Spatial Bounding-Box Localization Metrics (`mAP@0.50` = `0.3616`)

| Class / Criterion | GT Boxes | TP | FP | FN | Precision | Recall | F1-Score | AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire (IoU>=0.50)** | 36 | 11 | 4 | 25 | 0.7333 | 0.3056 | 0.4314 | 0.2937 |
| **smoke (IoU>=0.50)** | 20 | 10 | 9 | 10 | 0.5263 | 0.5000 | 0.5128 | 0.4295 |
| **smoke_aux (IoU>=0.30)** | 20 | 10 | 9 | 10 | 0.5263 | 0.5000 | 0.5128 | 0.4295 |

## 2. Service-Level CCTV KPIs

- **Normal Video Evaluated:** `41.13s`
- **False Alarm Events in Normal Segments:** `9` (`13.129 events/min`)
- **Mean Time-to-Detect (Fire):** `3.344s`
- **Mean Time-to-Detect (Smoke):** `10.835s`

## 3. Per-Video Breakdown

| Video | Domain | Frames | Fire P / R / F1 | Smoke P / R / F1 | Normal FP Events | TTD Fire (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `factory1.mp4` | fixed_cctv_warehouse | 39 | 1.00 / 0.57 / 0.72 | 1.00 / 0.32 / 0.49 | 0 | 2.083 |
| `factory2.mp4` | fixed_cctv_factory | 39 | 1.00 / 0.75 / 0.86 | 1.00 / 0.61 / 0.76 | 0 | 1.167 |
| `factory3.mp4` | fixed_cctv_warehouse | 73 | 0.90 / 1.00 / 0.95 | 0.27 / 1.00 / 0.43 | 1 | 0.125 |
| `phone1.mp4` | handheld_outdoor_portrait | 314 | 1.00 / 0.37 / 0.55 | 0.00 / 0.00 / 0.00 | 0 | None |
| `phone2.mp4` | handheld_garage_portrait | 556 | 1.00 / 0.05 / 0.09 | 1.00 / 0.01 / 0.01 | 0 | None |
| `phone3.mp4` | handheld_outdoor_portrait | 658 | 0.90 / 0.05 / 0.10 | 0.14 / 0.00 / 0.01 | 8 | 10.002 |
| `phone4.mp4` | handheld_outdoor_portrait_smoke_only | 172 | 0.00 / 0.00 / 0.00 | 1.00 / 0.06 / 0.12 | 0 | None |

## 4. Runtime Performance & Resource Telemetry `[MEASURED]`

- **Host Hardware:** OS=`Windows-11-10.0.26300-SP0`, CPU=`11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz` (8 threads), GPU=`None (CPU-only)`, RAM=`15.73 GB`
- **Inference FPS:** `11.71` FPS (`mean=85.384 ms`, `p95=129.72 ms`)
- **End-to-End Pipeline FPS:** `9.78` FPS (`mean=102.291 ms`)
- **System RAM Peak RSS:** `468.85 MB` (delta `+130.6 MB`)
- **GPU Peak VRAM (PyTorch / NVML):** `0.0 MB` / `0.0 MB`
- **GPU Utilization (Mean / Peak):** `None%` / `None%`

### Reference Projection (ESTIMATED — Roofline Projection (from Published T4 TRT FP16 Reference))
- **Target:** Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti (12GB)
- **Basis:** Local host is CPU-only; anchored on Ultralytics published T4 TRT FP16 latency for yolov8n (1.47 ms @ 640px) scaled to RTX 3080 Ti via Roofline model (+2.0 ms NVDEC/post-process overhead).
- **Projected Inference Latency / Throughput:** `0.64–0.94 ms` (`1062.7–1562.8 FPS`)
- **Projected End-to-End Single-Stream Throughput (Conservative):** `340.0 FPS`

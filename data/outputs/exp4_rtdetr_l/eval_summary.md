# Evaluation Summary — `exp4_rtdetr_l`

- **Model:** `rtdetr-l` (`ultralytics` on `cpu`)
- **Post-Processing Enabled:** `False`

## 1. Frame-Level Accuracy Metrics (Across All Evaluated ORBRO `a1_fire` Videos)

| Class | TP | FP | FN | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire** | 454 | 18 | 17 | 0.9619 | 0.9639 | 0.9629 |
| **smoke** | 69 | 1 | 469 | 0.9857 | 0.1283 | 0.2270 |
| **any_hazard** | 491 | 11 | 52 | 0.9781 | 0.9042 | 0.9397 |

## 1b. Spatial Bounding-Box Localization Metrics (`mAP@0.50` = `0.7698`)

| Class / Criterion | GT Boxes | TP | FP | FN | Precision | Recall | F1-Score | AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire (IoU>=0.50)** | 36 | 33 | 26 | 3 | 0.5593 | 0.9167 | 0.6947 | 0.8529 |
| **smoke (IoU>=0.50)** | 20 | 14 | 2 | 6 | 0.8750 | 0.7000 | 0.7778 | 0.6867 |
| **smoke_aux (IoU>=0.30)** | 20 | 14 | 2 | 6 | 0.8750 | 0.7000 | 0.7778 | 0.6867 |

## 2. Service-Level CCTV KPIs

- **Normal Video Evaluated:** `41.75s`
- **False Alarm Events in Normal Segments:** `5` (`7.185 events/min`)
- **Mean Time-to-Detect (Fire):** `0.459s`
- **Mean Time-to-Detect (Smoke):** `5.563s`

## 3. Per-Video Breakdown

| Video | Domain | Frames | Fire P / R / F1 | Smoke P / R / F1 | Normal FP Events | TTD Fire (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `factory1.mp4` | fixed_cctv_warehouse | 13 | 1.00 / 1.00 / 1.00 | 1.00 / 0.56 / 0.71 | 0 | 0.417 |
| `factory2.mp4` | fixed_cctv_factory | 13 | 1.00 / 1.00 / 1.00 | 1.00 / 0.89 / 0.94 | 0 | 0.542 |
| `factory3.mp4` | fixed_cctv_warehouse | 25 | 0.86 / 1.00 / 0.92 | 1.00 / 0.71 / 0.83 | 0 | 0.542 |
| `phone1.mp4` | handheld_outdoor_portrait | 105 | 0.93 / 0.99 / 0.96 | 0.00 / 0.00 / 0.00 | 0 | None |
| `phone2.mp4` | handheld_garage_portrait | 186 | 1.00 / 0.98 / 0.99 | 1.00 / 0.09 / 0.16 | 0 | None |
| `phone3.mp4` | handheld_outdoor_portrait | 220 | 0.94 / 0.92 / 0.93 | 0.90 / 0.05 / 0.10 | 5 | 0.333 |
| `phone4.mp4` | handheld_outdoor_portrait_smoke_only | 58 | 0.00 / 0.00 / 0.00 | 1.00 / 0.45 / 0.62 | 0 | None |

## 4. Runtime Performance & Resource Telemetry `[MEASURED]`

- **Host Hardware:** OS=`Windows-11-10.0.26300-SP0`, CPU=`11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz` (8 threads), GPU=`None (CPU-only)`, RAM=`15.73 GB`
- **Inference FPS:** `0.97` FPS (`mean=1032.729 ms`, `p95=1580.431 ms`)
- **End-to-End Pipeline FPS:** `0.95` FPS (`mean=1055.712 ms`)
- **System RAM Peak RSS:** `766.24 MB` (delta `+119.19 MB`)
- **GPU Peak VRAM (PyTorch / NVML):** `0.0 MB` / `0.0 MB`
- **GPU Utilization (Mean / Peak):** `None%` / `None%`

### Reference Projection (ESTIMATED — Roofline Projection (from Published T4 TRT FP16 Reference))
- **Target:** Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti (12GB)
- **Basis:** Local host is CPU-only; anchored on Ultralytics published T4 TRT FP16 latency for rtdetr-l (9.80 ms @ 640px) scaled to RTX 3080 Ti via Roofline model (+2.0 ms NVDEC/post-process overhead).
- **Projected Inference Latency / Throughput:** `2.74–4.03 ms` (`248.0–364.7 FPS`)
- **Projected End-to-End Single-Stream Throughput (Conservative):** `165.8 FPS`

# Evaluation Summary — `exp0_opencv_baseline`

- **Model:** `opencv_ycbcr_motion` (`opencv_baseline` on `cpu`)
- **Post-Processing Enabled:** `False`

## 1. Frame-Level Accuracy Metrics (Across All Evaluated ORBRO `a1_fire` Videos)

| Class | TP | FP | FN | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire** | 1287 | 71 | 126 | 0.9477 | 0.9108 | 0.9289 |
| **smoke** | 1386 | 174 | 222 | 0.8885 | 0.8619 | 0.8750 |
| **any_hazard** | 1613 | 159 | 10 | 0.9103 | 0.9938 | 0.9502 |

## 1b. Spatial Bounding-Box Localization Metrics (`mAP@0.50` = `0.0065`)

| Class / Criterion | GT Boxes | TP | FP | FN | Precision | Recall | F1-Score | AP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **fire (IoU>=0.50)** | 36 | 2 | 119 | 34 | 0.0165 | 0.0556 | 0.0255 | 0.0009 |
| **smoke (IoU>=0.50)** | 20 | 6 | 203 | 14 | 0.0287 | 0.3000 | 0.0524 | 0.0120 |
| **smoke_aux (IoU>=0.30)** | 20 | 15 | 194 | 5 | 0.0718 | 0.7500 | 0.1310 | 0.0554 |

## 2. Service-Level CCTV KPIs

- **Normal Video Evaluated:** `41.13s`
- **False Alarm Events in Normal Segments:** `7` (`10.212 events/min`)
- **Mean Time-to-Detect (Fire):** `0.823s`
- **Mean Time-to-Detect (Smoke):** `0.583s`

## 3. Per-Video Breakdown

| Video | Domain | Frames | Fire P / R / F1 | Smoke P / R / F1 | Normal FP Events | TTD Fire (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `factory1.mp4` | fixed_cctv_warehouse | 39 | 1.00 / 0.61 / 0.76 | 1.00 / 0.68 / 0.81 | 0 | 1.875 |
| `factory2.mp4` | fixed_cctv_factory | 39 | 1.00 / 0.30 / 0.46 | 0.97 / 1.00 / 0.98 | 1 | 0.958 |
| `factory3.mp4` | fixed_cctv_warehouse | 73 | 0.78 / 1.00 / 0.88 | 0.56 / 0.95 / 0.70 | 1 | 0.125 |
| `phone1.mp4` | handheld_outdoor_portrait | 314 | 0.92 / 0.92 / 0.92 | 1.00 / 0.78 / 0.87 | 0 | None |
| `phone2.mp4` | handheld_garage_portrait | 556 | 1.00 / 1.00 / 1.00 | 1.00 / 0.75 / 0.86 | 0 | None |
| `phone3.mp4` | handheld_outdoor_portrait | 658 | 0.97 / 0.84 / 0.90 | 0.75 / 0.99 / 0.86 | 5 | 0.333 |
| `phone4.mp4` | handheld_outdoor_portrait_smoke_only | 172 | 0.00 / 0.00 / 0.00 | 1.00 / 0.99 / 1.00 | 0 | None |

## 4. Runtime Performance & Resource Telemetry `[MEASURED]`

- **Host Hardware:** OS=`Windows-11-10.0.26300-SP0`, CPU=`11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz` (8 threads), GPU=`None (CPU-only)`, RAM=`15.73 GB`
- **Inference FPS:** `108.65` FPS (`mean=9.204 ms`, `p95=13.438 ms`)
- **End-to-End Pipeline FPS:** `42.15` FPS (`mean=23.725 ms`)
- **System RAM Peak RSS:** `312.05 MB` (delta `+136.61 MB`)
- **GPU Peak VRAM (PyTorch / NVML):** `0.0 MB` / `0.0 MB`
- **GPU Utilization (Mean / Peak):** `None%` / `None%`

### Reference Projection (NOT_APPLICABLE)
- **Target:** Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti (12GB)
- **Basis:** Model 'opencv_ycbcr_motion' runs on CPU backend (classical OpenCV); GPU Roofline projection omitted.

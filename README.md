# FireWatch-AI — Real-Time Fire & Smoke Detection Pipeline

> **[ORBRO Vina] AI Engineer Test A (2026.11) — Task A1: Improving Fire & Smoke Detection Performance**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch 2.2](https://img.shields.io/badge/PyTorch-2.2-ee4c2c.svg)](https://pytorch.org/)
[![OpenCV 4.10](https://img.shields.io/badge/OpenCV-4.10-green.svg)](https://opencv.org/)
[![Reproducible](https://img.shields.io/badge/Benchmark-Reproducible-brightgreen.svg)](#3-tái-lập-kết-quả-nhanh-trong-12-câu-lệnh-reproducible-quickstart)

---

## English Executive Summary

This repository contains the modular, production-ready engineering implementation and technical documentation for **[ORBRO Vina] AI Engineer Test A (2026.11)**, focused on **Task A1: Improving Fire and Smoke Detection Performance**.

Based on a systematic survey of all 18 sample videos in `Video_AI.zip`, **Task A1 (`a1_fire`)** was chosen as the most well-defined and operationally realistic benchmark, covering **7 videos (9,239 frames, 314.23s)** across fixed industrial warehouse CCTV (`factory1–3.mp4`, 1920×1080 H.264) and handheld field recordings (`phone1–4.mp4`, 1080×1920 HEVC). Our solution pairs **YOLOv11s** (selected over YOLOv8n and RT-DETR-l) with a lightweight, configurable post-processing pipeline—**Class-Aware Soft-NMS**, **Static-Distractor Flicker & YCbCr Chromaticity Filtering**, **Dual-Threshold Hysteresis**, and **K-of-N Temporal Persistence with EMA Confidence Smoothing**—to eliminate false alarms from static orange/yellow industrial distractors (hi-vis vests, safety bollards, license plates) while improving recall on thin low-contrast smoke and wind-flickering flames. All inference, accuracy evaluation (Precision, Recall, F1, mAP@0.5, FAR/min, Time-to-Detect), hardware telemetry (FPS, GPU VRAM, GPU Utilization, System RAM, RTX 3080 Ti Roofline projection), and FP/FN failure-case extraction are fully reproducible via 1–2 CLI commands.

---

## 1. Cấu Trúc Dự Án (Project Structure)

```text
ORBRO-Vina/
├── configs/
│   └── config.yaml                 # Cấu hình tập trung: paths, model presets, thresholds, post-processing, hardware
├── data/
│   ├── raw_videos/                 # 7 video gốc từ ORBRO Video_AI/a1_fire/ (factory1-3, phone1-4)
│   ├── ground_truth/
│   │   ├── annotations.json        # Nhãn GT phân đoạn sự kiện (fire/smoke) cho toàn bộ 7 video
│   │   └── boxes/                  # (Tùy chọn) Nhãn Bounding-Box JSON để đo thêm mAP@0.50 & Recall_smoke@0.30
│   └── outputs/                    # Lưu predictions.json, benchmark.json, eval_summary.md, demo video & failure cases
├── docs/                           # Bộ 5 tài liệu kỹ thuật chuẩn mực
│   ├── PROJECT_OVERVIEW.md         # Phân tích bài toán A1, khảo sát 18 video, kiến trúc pipeline, so sánh 3 model
│   ├── EVALUATION_METRICS.md       # Quy chuẩn GT, công thức P/R/F1/mAP/FAR/TTD/FPS/VRAM, quy đổi RTX 3080 Ti
│   ├── IMPROVEMENT_STRATEGY.md     # Chiến lược cải thiện & bảng phân tích trade-off chi phí / độ trễ / độ chính xác
│   ├── AI_LOG_TEMPLATE.md          # Nhật ký sử dụng AI (5+ hội thoại + xác thực thủ công) & AI Retrospective (300-500 từ)
│   └── REFERENCES.md               # Danh mục nguồn trích dẫn công khai (Paper, GitHub, Dataset, Hardware Specs)
├── src/
│   ├── __init__.py
│   ├── dataset.py                  # VideoStreamLoader (H.264/HEVC), aspect-aware letterbox preprocessing
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py                 # Interface BaseDetector & Detection dataclass
│   │   └── yolo_detector.py        # UltralyticsFireDetector (YOLOv8/YOLOv11/RT-DETR) + OpenCVBaselineDetector
│   ├── postprocessing/
│   │   ├── __init__.py
│   │   ├── heuristics.py           # Class-Aware Soft-NMS, Static-Distractor Flicker & YCbCr Filter
│   │   ├── temporal_filter.py      # Dual-Threshold Hysteresis, K-of-N Temporal Persistence & EMA Smoothing
│   │   └── pipeline.py             # Composable PostProcessingPipeline (bật/tắt Baseline vs Improved)
│   └── utils/
│       ├── __init__.py
│       ├── benchmark.py            # Đo FPS, Latency P95/P99, Peak VRAM (PyTorch/NVML), GPU Util%, RAM RSS, RTX 3080 Ti projection
│       ├── config.py               # Load YAML, apply model presets, deterministic seeding
│       └── visualization.py        # Vẽ bounding box, HUD trạng thái cảnh báo, ghép ảnh montage FP/FN
├── evaluation/
│   ├── __init__.py
│   ├── evaluate.py                 # Script đánh giá tổng hợp Precision, Recall, F1, mAP, FAR, TTD, FPS, VRAM
│   └── visualize_failures.py       # Tự động trích xuất và xuất montage ảnh các ca lỗi FP / FN
├── main.py                         # Entrypoint chạy inference & xuất video demo
├── requirements.txt                # Danh sách dependencies cố định phiên bản (pinned versions)
├── README.md                       # Tài liệu hướng dẫn cài đặt & tái lập kết quả
└── requirement.md                  # Đề bài gốc của ORBRO Vina
```

---

## 2. Cài Đặt Môi Trường (Environment Setup)

### Yêu cầu hệ thống khuyến nghị
- **OS:** Windows 10/11 hoặc Ubuntu 20.04/22.04
- **Python:** `3.10` hoặc `3.11` *(đã kiểm thử trên Python 3.11.15)*
- **GPU (Khuyến nghị):** NVIDIA GPU hỗ trợ CUDA 11.8 / 12.1 (cấu hình chuẩn tham chiếu: Intel Core i9 Gen 12 + RTX 3080 Ti 12GB). Hệ thống vẫn chạy đầy đủ ở chế độ CPU-only fallback.

### Bước 1: Clone repository, tạo môi trường ảo & cài đặt dependencies
```bash
git clone https://github.com/ongxabeou/FireWatch-AI.git
cd FireWatch-AI

python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```
> **Lưu ý cho máy có NVIDIA GPU:** Để sử dụng PyTorch CUDA thay vì bản CPU, cài PyTorch khớp phiên bản CUDA trước:
> ```bash
> pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
> ```

### Bước 2: Chuẩn bị Dữ liệu & Model Weights
- **Dữ liệu video ORBRO:** 7 video thuộc `Video_AI.zip -> Video_AI/a1_fire/` đã được đặt sẵn trong `data/raw_videos/` (`factory1–3.mp4`, `phone1–4.mp4`).
- **Pretrained Fire/Smoke Weights (khi chạy Ultralytics YOLO/RT-DETR):**
  Đặt file trọng số đã fine-tune trên D-Fire / FASDD (2 lớp `fire`, `smoke`) vào thư mục `weights/`:
  - `weights/yolov8n_fire_smoke.pt` *(Baseline)*
  - `weights/yolo11s_fire_smoke.pt` *(Proposed)*
  - `weights/rtdetr_l_fire_smoke.pt` *(Optional Transformer candidate)*
  *(Hoặc truyền đường dẫn bất kỳ qua tham số `--weights path/to/best.pt`).*

---

## 3. Tái Lập Kết Quả Nhanh Trong 1–2 Câu Lệnh (Reproducible Quickstart)

### Cách A: Chạy toàn bộ suy luận + đánh giá + trích xuất lỗi với mô hình Đề xuất (`YOLOv11s`)
```bash
# Lệnh 1: Chạy suy luận & đo lường đầy đủ (Precision, Recall, F1, FAR, TTD, FPS, VRAM, RAM)
python evaluation/evaluate.py --config configs/config.yaml --preset yolo11s_improved --weights weights/yolo11s_fire_smoke.pt

# Lệnh 2: Tự động trích xuất ảnh và montage các trường hợp lỗi False Positive (FP) & False Negative (FN)
python evaluation/visualize_failures.py --predictions data/outputs/yolo11s_improved/predictions.json
```

### Cách B: So sánh đối chứng Baseline vs. Improved (Ablation Study)
```bash
# 1. Baseline (YOLOv8n đơn khung hình, không post-processing)
python evaluation/evaluate.py --preset yolov8n --weights weights/yolov8n_fire_smoke.pt

# 2. YOLOv11s đơn khung hình (chưa bật temporal/heuristic filter)
python evaluation/evaluate.py --preset yolo11s_raw --weights weights/yolo11s_fire_smoke.pt

# 3. YOLOv11s + Full Post-Processing (Soft-NMS + Static Flicker Filter + K-of-N Hysteresis)
python evaluation/evaluate.py --preset yolo11s_improved --weights weights/yolo11s_fire_smoke.pt
```

### Cách C: Kiểm thử nhanh không cần tải Weights / Không cần GPU (Zero-Weight Verification)
Cho phép người chấm kiểm chứng ngay tính chạy được (end-to-end reproducibility) trên bất kỳ máy CPU nào bằng bộ phát hiện cổ điển `opencv_baseline`:
```bash
# Lệnh 1: Chạy suy luận + đánh giá định lượng trên 7 video ORBRO (stride=5 để chạy nhanh)
python evaluation/evaluate.py --preset opencv_baseline --stride 5 --run-name demo_opencv_improved

# Lệnh 2: Xuất ảnh & montage các ca lỗi FP/FN
python evaluation/visualize_failures.py --predictions data/outputs/demo_opencv_improved/predictions.json
```

### Xuất Video Demo có Bounding Box & HUD Cảnh Báo
```bash
python main.py --preset yolo11s_improved --weights weights/yolo11s_fire_smoke.pt --save-video
# Video kết quả được lưu tại: data/outputs/yolo11s_improved/videos/
```

---

## 4. Đầu Ra Của Quy Trình Đo Lường (Benchmark Artifacts)

Sau mỗi lần chạy `evaluation/evaluate.py` và `evaluation/visualize_failures.py`, thư mục `data/outputs/<run_name>/` tự động lưu đầy đủ bằng chứng kiểm chứng:

| Tệp đầu ra | Nội dung |
| :--- | :--- |
| `predictions.json` | Dự đoán từng frame (`bbox_xyxy`, `confidence`, `class_name`, `track_id`, metadata flicker/hits). |
| `benchmark.json` | Toàn bộ thông số phần cứng thực đo (`[MEASURED]`): Inference FPS, End-to-End FPS, Latency (mean/P95/P99), Peak RAM RSS, PyTorch/NVML Peak GPU VRAM, GPU Util %, và bảng dự phóng Roofline sang RTX 3080 Ti (`[ESTIMATED]`). |
| `eval_report.json` | Kết quả định lượng chi tiết: Frame-level TP/FP/FN/Precision/Recall/F1, FAR (events/min), Mean Time-to-Detect (TTD), per-video breakdown, và Box-level mAP@0.50 (nếu có GT boxes). |
| `eval_summary.md` | Bảng tổng hợp Markdown sẵn sàng đưa vào báo cáo. |
| `failure_cases/FP/` & `FN/` | Ảnh chụp chi tiết từng frame lỗi kèm HUD giải thích ngữ cảnh nhiễu. |
| `failure_cases/fp_montage.jpg` & `fn_montage.jpg` | Ảnh lưới tổng hợp trực quan các ca False Positive và False Negative tiêu biểu. |

---

## 5. Tài Liệu Dự Án Chi Tiết (`docs/`)

Toàn bộ phân tích kỹ thuật, căn cứ chọn mô hình, công thức đo lường, chiến lược cải thiện, nhật ký AI và nguồn trích dẫn được trình bày chi tiết tại:
1. [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md) — Khảo sát dữ liệu ORBRO, chọn bài toán A1, kiến trúc pipeline, so sánh YOLOv8n vs YOLOv11s vs RT-DETR-l.
2. [`docs/EVALUATION_METRICS.md`](docs/EVALUATION_METRICS.md) — Quy chuẩn GT, IoU/Confidence threshold, công thức tính & mô hình quy đổi hiệu năng RTX 3080 Ti.
3. [`docs/IMPROVEMENT_STRATEGY.md`](docs/IMPROVEMENT_STRATEGY.md) — Chiến lược hậu xử lý & fine-tuning, bảng đánh đổi Chi phí / Thời gian / Độ trễ / Độ chính xác.
4. [`docs/AI_LOG_TEMPLATE.md`](docs/AI_LOG_TEMPLATE.md) — Nhật ký sử dụng AI (5+ hội thoại chính + xác thực thủ công) và AI Retrospective (300–500 từ).
5. [`docs/REFERENCES.md`](docs/REFERENCES.md) — Danh sách đầy đủ nguồn công khai kèm URL và ngày truy cập.

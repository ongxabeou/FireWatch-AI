# FireWatch-AI — Real-Time Fire & Smoke Detection Pipeline

> **[ORBRO Vina] AI Engineer Test A (2026.11) — Task A1: Improving Fire & Smoke Detection Performance**
>
> 📄 **Báo cáo kỹ thuật chính thức (Mục 4 & 5.A1):** Xem trực tiếp tại **[`REPORT.md`](REPORT.md)**

[![Python 3.11](https://img.shields.io/badge/Python-3.11.15-blue.svg)](https://www.python.org/)
[![PyTorch 2.2](https://img.shields.io/badge/PyTorch-2.2.2-ee4c2c.svg)](https://pytorch.org/)
[![OpenCV 4.10](https://img.shields.io/badge/OpenCV-4.10.0-green.svg)](https://opencv.org/)
[![Reproducible](https://img.shields.io/badge/Benchmark-Reproducible-brightgreen.svg)](#3-tái-lập-kết-quả-nhanh-reproducible-quickstart)

---

## English Executive Summary

This repository contains the modular, production-ready engineering implementation, automated benchmarking suite, and technical report (**[`REPORT.md`](REPORT.md)**) for **[ORBRO Vina] AI Engineer Test A (2026.11)**, addressing **Task A1: Improving Fire and Smoke Detection Performance**.

Across all 7 videos (`9,239 frames`, `314.23s`) in `Video_AI/a1_fire/`—spanning fixed 1080p warehouse CCTV (`factory1–3.mp4`, H.264, 24 FPS) and handheld portrait field recordings (`phone1–4.mp4`, HEVC, 30 FPS)—we benchmarked **YOLOv8n** (`3.01M` params), **YOLOv11s** (`9.43M` params), and **RT-DETR-l** (`32.81M` params) alongside a classical **OpenCV YCbCr+Motion** baseline in an isolated `.venv`. Our proposed **`YOLOv11s` + 4-Stage Post-Processing Pipeline** (*Class-Aware Soft-NMS, Incandescent/YCbCr/Flicker Heuristics, Dual-Threshold Hysteresis, and Stride-Aware K-of-N Temporal Persistence with `static_streak` De-Confirmation*) **cuts normal-segment false alarm events by `69.6%` (`23 → 7` events, `33.55 → 10.21/min`)**, boosts `factory3.mp4` orange-vest trap Fire Precision from **`0.35 → 0.89`**, improves `phone4.mp4` low-contrast smoke Recall by **`+52.2%` (`0.23 → 0.35`, `0` fire FPs)**, and raises overall **Fire F1 to `0.9318`** (`~300.9 FPS` conservative single-stream projection on `Core i9 Gen 12 + RTX 3080 Ti`).

![Ablation Metrics Summary](docs/assets/ablation_metrics_chart.png)

---

## 1. Cấu Trúc Dự Án (Project Structure)

```text
FireWatch-AI/
├── REPORT.md                       # Báo cáo kỹ thuật chính thức (Mục 4 & 5.A1, kèm English Abstract)
├── README.md                       # Hướng dẫn cài đặt môi trường (.venv), cấu trúc & tái lập kết quả
├── requirement.md                  # Đề bài gốc của ORBRO Vina
├── requirements.txt                # Danh sách dependencies cố định phiên bản (pinned versions)
├── main.py                         # Entrypoint chạy suy luận & xuất video demo có HUD cảnh báo
├── configs/
│   └── config.yaml                 # Cấu hình tập trung: paths, model presets, thresholds, heuristics, hardware
├── scripts/
│   └── download_weights.py         # Tải tự động & kiểm chứng SHA-256 cho 3 trọng số công khai (YOLOv8n/11s/RT-DETR-l)
├── data/
│   ├── raw_videos/                 # Đặt 7 video gốc từ Video_AI/a1_fire/ (factory1-3, phone1-4)
│   ├── ground_truth/
│   │   ├── annotations.json        # Nhãn GT phân đoạn sự kiện (fire/smoke) đã rà soát thủ công cho 7 video
│   │   └── boxes/                  # 50 keyframes Spatial Bounding-Box GT (36 fire + 20 smoke boxes) đo mAP@0.50
│   └── outputs/                    # Lưu benchmark.json, eval_report.json, eval_summary.md & failure cases
├── docs/
│   ├── assets/                     # Biểu đồ thực nghiệm & ảnh đối chiếu trực quan trước/sau cải thiện
│   ├── PROJECT_OVERVIEW.md         # Khảo sát 18 video, kiến trúc hệ thống, phân tích 3 mô hình ứng viên
│   ├── EVALUATION_METRICS.md       # Quy chuẩn GT kép, công thức P/R/F1/mAP/FAR/TTD & Roofline RTX 3080 Ti
│   ├── IMPROVEMENT_STRATEGY.md     # Chiến lược hậu xử lý & bảng đánh đổi Chi phí / Thời gian / Hiệu quả
│   ├── AI_LOG_TEMPLATE.md          # Nhật ký sử dụng AI (6 hội thoại + kiểm chứng thực tế) & AI Retrospective
│   └── REFERENCES.md               # Danh mục 19 nguồn trích dẫn công khai (Papers, Checkpoints, Datasets, Specs)
├── src/
│   ├── dataset.py                  # VideoStreamLoader (H.264/HEVC), aspect-aware letterbox preprocessing
│   ├── models/                     # BaseDetector, UltralyticsFireDetector (YOLOv8/11/RT-DETR) & OpenCVBaseline
│   ├── postprocessing/             # Soft-NMS, Incandescent/Flicker/YCbCr Heuristics, K-of-N Hysteresis + EMA
│   └── utils/                      # BenchmarkTracker (FPS, P95/P99, VRAM, RAM, Roofline), Config & HUD Visualizer
└── evaluation/
    ├── evaluate.py                 # Đánh giá tổng hợp Frame-level & Box-level (P, R, F1, mAP@0.50, FAR, TTD, FPS)
    └── visualize_failures.py       # Tự động trích xuất ảnh & ghép lưới montage các ca lỗi FP / FN
```

---

## 2. Cài Đặt Môi Trường Tái Lập (`.venv` Setup)

### Môi trường đã kiểm thử thực tế (`[MEASURED]`)
- **OS:** Windows 11 (`10.0.26300`, 64-bit) *(tương thích đầy đủ Ubuntu 20.04/22.04)*
- **CPU / RAM:** `11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz` (4 cores / 8 threads), `15.73 GB RAM`
- **Python:** `3.11.15` (cô lập hoàn toàn trong `.venv`)

### Bước 1: Tạo `.venv` riêng cho dự án & cài đặt thư viện
```powershell
git clone https://github.com/ongxabeou/FireWatch-AI.git
cd FireWatch-AI

python -m venv .venv

# Kích hoạt môi trường ảo trên Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# (Hoặc trên Linux/macOS: source .venv/bin/activate)

pip install -r requirements.txt
```
> **Lưu ý cho máy có NVIDIA GPU:** Để chạy với CUDA FP16 thay vì bản CPU, cài đặt wheel PyTorch tương ứng trước khi chạy:
> ```bash
> pip install torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cu121
> ```

### Bước 2: Chuẩn bị Video & Tải tự động Model Weights (có kiểm chứng `SHA-256`)
1. Giải nén 7 video trong `Video_AI.zip -> Video_AI/a1_fire/*.mp4` vào thư mục `data/raw_videos/`.
2. Chạy lệnh tải tự động 3 bộ trọng số công khai (`YOLOv8n`, `YOLOv11s`, `RT-DETR-l`) về `weights/`:
```powershell
python scripts/download_weights.py
```

---

## 3. Tái Lập Kết Quả Nhanh (Reproducible Quickstart)

### Chạy mô hình đề xuất (`Exp-3: YOLOv11s + Full Post-Processing`) & Xuất ảnh lỗi FP/FN
```powershell
# Lệnh 1: Suy luận + đo lường toàn diện trên cả 7 video (stride=5 ~ 5-6 FPS chuẩn giám sát CCTV)
python evaluation/evaluate.py --preset yolo11s_improved --stride 5 --run-name exp3_yolo11s_improved

# Lệnh 2: Tự động trích xuất ảnh chi tiết và ghép lưới montage các ca lỗi FP / FN
python evaluation/visualize_failures.py --predictions data/outputs/exp3_yolo11s_improved/predictions.json
```

### Tái lập trọn bộ 5 thực nghiệm đối chứng (Ablation & Model Comparison)
```powershell
# Exp-0: Classical OpenCV YCbCr + Motion Baseline
python evaluation/evaluate.py --preset opencv_baseline --disable-postprocessing --stride 5 --run-name exp0_opencv_baseline

# Exp-1: Candidate 1 — YOLOv8n Single-Frame Baseline (3.01M params)
python evaluation/evaluate.py --preset yolov8n --stride 5 --run-name exp1_yolov8n_baseline

# Exp-2: Candidate 2 — YOLOv11s Raw Single-Frame (9.43M params, trước cải thiện)
python evaluation/evaluate.py --preset yolo11s_raw --stride 5 --run-name exp2_yolo11s_raw

# Exp-3: Proposed — YOLOv11s + 4-Stage Post-Processing (sau cải thiện)
python evaluation/evaluate.py --preset yolo11s_improved --stride 5 --run-name exp3_yolo11s_improved

# Exp-4: Candidate 3 — RT-DETR-l Transformer Comparator (32.81M params)
python evaluation/evaluate.py --preset rtdetr_l --disable-postprocessing --stride 15 --run-name exp4_rtdetr_l
```

### Xuất Video Demo có Bounding Box, Track ID & HUD Cảnh Báo
```powershell
python main.py --preset yolo11s_improved --source data/raw_videos/factory3.mp4 --stride 3 --save-video --run-name demo_factory3_yolo11s_improved
```

---

## 4. Tóm Tắt Kết Quả Thực Đo Trên Máy Test (`[MEASURED]`)

| Thực nghiệm | Fire F1 | Smoke F1 | Any-Hazard F1 | Box `mAP@0.50` | Normal FAR (`/min`) | CPU Inf. FPS | Peak RAM |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Exp-0: OpenCV Baseline`** | `0.9289`* | `0.8750`* | `0.9502`* | `0.0065` | `10.21` (`7` ev) | `108.65` | `312.1 MB` |
| **`Exp-1: YOLOv8n Baseline`** | `0.2548` | `0.0715` | `0.2359` | `0.3616` | `13.13` (`9` ev) | `11.71` | `468.9 MB` |
| **`Exp-2: YOLOv11s Raw`** | `0.8837` | `0.1652` | `0.8612` | `0.6271` | `33.55` (`23` ev) | `5.13` | `568.8 MB` |
| **`Exp-3: YOLOv11s Improved`** | **`0.9318`** | `0.2219` | **`0.9100`** | `0.5501` | **`10.21` (`-69.6%`)** | `4.61` | `575.5 MB` |
| **`Exp-4: RT-DETR-l`** | `0.9629` | `0.2270` | `0.9397` | `0.7698` | `7.19` (`5` ev) | `0.97` | `766.2 MB` |

---

## 5. Danh Mục Tài Liệu Nộp Bài (Submission Index)

1. **[`REPORT.md`](REPORT.md)** — Báo cáo kỹ thuật chính (Mục 4 & 5.A1, kèm English Abstract, bảng kết quả & hình ảnh lỗi).
2. **[`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md)** — Phân tích chi tiết 18 video mẫu và kiến trúc pipeline 5 tầng.
3. **[`docs/EVALUATION_METRICS.md`](docs/EVALUATION_METRICS.md)** — Tiêu chuẩn Ground Truth kép, công thức đo & mô hình quy đổi RTX 3080 Ti.
4. **[`docs/IMPROVEMENT_STRATEGY.md`](docs/IMPROVEMENT_STRATEGY.md)** — Chiến lược hậu xử lý vật lý/thời gian & kế hoạch cải thiện tiếp theo.
5. **[`docs/AI_LOG_TEMPLATE.md`](docs/AI_LOG_TEMPLATE.md)** — Nhật ký 6 hội thoại AI chính, nội dung tự kiểm chứng & AI Retrospective (~425 từ).
6. **[`docs/REFERENCES.md`](docs/REFERENCES.md)** — Danh sách nguồn trích dẫn công khai kèm URL, mã `SHA-256` và ngày truy cập.

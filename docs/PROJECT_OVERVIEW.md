# Project Overview — [ORBRO Vina] AI Engineer Test A (Task A1: Fire & Smoke Detection)

---

## English Abstract / Executive Summary

> *(Required by ORBRO Vina Test A guidelines for Vietnamese technical reports)*

This project addresses **Task A1: Improving Fire and Smoke Detection Performance** for the **[ORBRO Vina] AI Engineer Test A (2026.11)**. Following a systematic empirical survey of all 18 sample videos supplied in `Video_AI.zip` across tasks A1, A2, and A3, **Task A1 (`a1_fire`)** was selected as the optimal, most well-scoped, and production-representative problem. The A1 dataset comprises **7 real and industrial videos (9,239 frames, 314.23 seconds total)** spanning two distinct operational domains: (1) **Fixed Industrial Warehouse CCTV** (`factory1–3.mp4`, 1920×1080 landscape, H.264, 24 FPS) featuring clear normal-to-smoke-to-fire progression and challenging safety-equipment distractors (high-visibility orange/yellow vests, glossy concrete floor reflections), and (2) **Handheld Outdoor/Garage Field Tests** (`phone1–4.mp4`, 1080×1920 portrait, HEVC, 30 FPS) containing wind-blown flickering flames, early-stage match ignition, low-contrast pure white/gray smoldering smoke (`phone4.mp4`), and severe color distractors (yellow-black safety bollards, yellow license plates).

To overcome the primary failure modes of single-frame detectors—namely transient **False Positives (FP)** on orange/yellow industrial attire and bollards, and **False Negatives (FN)** on small ignition flames and translucent early smoke—we propose a modular real-time detection pipeline built around **YOLOv11s** (selected over YOLOv8n and RT-DETR-l after speed-accuracy-VRAM trade-off analysis) augmented with a four-stage post-processing engine: (i) **Class-Specific Dual-Threshold Hysteresis**, (ii) **K-of-N Temporal Persistence & EMA Confidence Smoothing**, (iii) **Static-Distractor Flicker/Motion-Energy Heuristic Filtering**, and (iv) **Class-Aware Soft-NMS**. The repository is engineered for strict end-to-end reproducibility, automated benchmarking (Precision, Recall, F1, mAP@0.5, FAR/min, Time-to-Detect, FPS, GPU VRAM, GPU Utilization, and System RAM), and automated FP/FN failure-case visualization.

---

## 1. Khảo Sát Dữ Liệu Tổng Thể & Lý Do Chọn Bài Toán A1

### 1.1. So sánh khả thi 4 lựa chọn từ bộ dữ liệu `Video_AI.zip`

Qua quá trình giải nén, trích xuất metadata kỹ thuật (độ phân giải, FPS, số frame, codec, độ sáng trung bình) và kiểm tra trực quan (keyframe contact sheets) toàn bộ 18 video trong `Video_AI.zip`, dưới đây là bảng đánh giá khách quan 4 bài toán:

| Bài toán | Dữ liệu trong `Video_AI.zip` | Đặc thù quan sát được | Đánh giá tính khả thi & tiêu chuẩn dịch vụ | Kết luận |
| :--- | :--- | :--- | :--- | :---: |
| **A1. Fire & Smoke Detection** | **7 video** (`factory1–3`, `phone1–4`) — 9,239 frames, 314.23s | Phân tách rõ 2 domain thực tế: CCTV kho xưởng (có chuyển pha Normal → Smoke → Fire) và camera cầm tay ngoài trời (lửa nhỏ, gió tạt, chỉ có khói trắng, nhiều nhiễu màu vàng/cam). | **Rất cao:** Định nghĩa sự kiện rõ ràng, dễ xây dựng GT nhất quán, bộc lộ nhiều bài toán FP/FN kinh điển sát với hệ thống cảnh báo CCTV thực tế. | **ĐƯỢC CHỌN** |
| **A2. Action Detection** | **9 video** (`chair`, `door`, `factory1–2`, `far`, `fight_1–2`, `garden`, `kids`) — 5,157 frames | Hỗn hợp nhiều hành vi rời rạc (té ngã, đánh nhau trong CCTV hồng ngoại B&W, lớp học trẻ em, cháy kho). Đối tượng ở `far.mp4` và `kids.mp4` rất nhỏ, ranh giới hành vi khó thống nhất 1 nhãn duy nhất. | **Trung bình:** Không đồng nhất taxonomy hành vi; khó tối ưu sâu một pipeline duy nhất mà không chia nhỏ nhiều model. | Không chọn |
| **A3. Re-ID** | **2 video** (`cctv3.mp4`, `square.mp4`) — 5,777 frames, 398s | `cctv3` là quầy thu ngân che khuất nặng; `square.mp4` quay từ trên cao (người chỉ cao ~15–25 px), không đủ đặc trưng ngoại hình để làm appearance Re-ID; thiếu cặp multi-camera chuẩn. | **Thấp–Trung bình:** Dữ liệu single-camera, `square.mp4` gần như chỉ đo được motion tracking hơn là Re-ID đúng nghĩa. | Không chọn |
| **A4. Rare Class Augmentation** | Không có sẵn trong `Video_AI.zip` | Phải tự tìm dataset ngoài (VD: xe nâng) và chạy huấn luyện few-shot để chứng minh hiệu quả. | **Trung bình:** Không khai thác trực tiếp kho video thực tế do ORBRO cung cấp. | Không chọn |

**Quyết định:** Chọn **Bài toán A1 — Cải thiện hiệu suất phát hiện hỏa hoạn (Fire & Smoke Detection)** vì tận dụng tối đa dữ liệu mẫu của ORBRO, có biên độ cải thiện kỹ thuật sâu sắc (temporal smoothing, heuristic chống nhiễu vật thể tĩnh màu cam/vàng, xử lý khói mỏng), và đảm bảo đo lường định lượng minh bạch, dễ tái lập.

---

### 1.2. Phân tích chi tiết đặc thù dữ liệu đầu vào (`a1_fire`)

| STT | Tên file | Độ phân giải | FPS | Số Frame | Thời lượng (s) | Dung lượng | Codec | Độ sáng TB (0–255) | Domain & Đặc thù hiện trường (Visual Analysis) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | `factory1.mp4` | 1920×1080 | 24.00 | 193 | 8.04 | 2.28 MB | H.264 | 95.0 | **CCTV cố định (Kho hàng):** 0–2.0s bình thường (công nhân áo phản quang vàng); ~2.2s bốc khói đen chân kệ pallet; 3.4–8.0s lửa lớn + khói dày + phản xạ ánh lửa xuống sàn bóng. |
| 2 | `factory2.mp4` | 1920×1080 | 24.00 | 193 | 8.04 | 2.69 MB | H.264 | 89.1 | **CCTV cố định (Nhà máy):** 0–2.0s công nhân đi ngang kệ gỗ; ~2.2s khói xám đen bốc lên sau pallet; 4.5–8.0s lửa cháy bùng phủ kín pallet và khói đen tràn trần. |
| 3 | `factory3.mp4` | 1920×1080 | 24.00 | 361 | 15.04 | 4.32 MB | H.264 | 104.7 | **CCTV cố định (Kho hàng — Bẫy FP nặng):** 0–10.7s **không cháy**, công nhân mặc **áo bảo hộ màu cam sáng + mũ vàng** bị ngã và nằm bất động (bẫy FP cực mạnh cho detector theo màu); ~11.0–15.0s bùng phát lửa lớn + khói đen bên cạnh pallet. |
| 4 | `phone1.mp4` | 1080×1920 | 30.00 | 1,568 | 52.27 | 20.19 MB | HEVC | 156.0 | **Cầm tay dọc (Sân xưởng):** Đám cháy giấy trên nền xi măng sáng, lửa chập chờn theo gió rồi tàn dần thành tro; nền có **cọc tiêu sọc vàng-đen** và vạch sơn vàng (nhiễu FP màu). |
| 5 | `phone2.mp4` | 1080×1920 | 30.00 | 2,779 | 92.65 | 35.65 MB | HEVC | 142.7 | **Cầm tay dọc (Cửa kho):** Thùng carton cháy âm ỉ sinh khói trắng/xám (~0–20s), sau đó bùng lửa lớn bị gió thổi nằm ngang (~25–92s); bối cảnh có cọc vàng-đen, đầu xe tải, rung lắc camera. |
| 6 | `phone3.mp4` | 1080×1920 | 30.00 | 3,287 | 109.58 | 42.10 MB | HEVC | 164.0 | **Cầm tay dọc (Châm lửa khởi phát):** Đốm lửa mồi cực nhỏ ban đầu (~10s), cháy âm ỉ bên trong thùng giấy kín, lửa tăng dần về cuối (~60–109s); nền sau có **biển số xe ô tô màu vàng Hàn Quốc (`사 9693`)**. |
| 7 | `phone4.mp4` | 1080×1920 | 29.99 | 858 | 28.61 | 11.12 MB | HEVC | 160.7 | **Cầm tay dọc (Chỉ có khói — Bẫy FN nặng):** Tro tàn sau cháy, **hoàn toàn không có ngọn lửa**, chỉ có dải **khói trắng/xám rất mỏng** trên nền bê tông xám có độ tương phản cực thấp. |

**Tổng hợp 4 thách thức kỹ thuật cốt lõi rút ra từ dữ liệu ORBRO:**
1. **Chênh lệch tỷ lệ khung hình & kích thước đối tượng:** 3 video landscape 16:9 (CCTV góc rộng — đốm cháy khởi phát chỉ chiếm <0.3% diện tích ảnh) vs 4 video portrait 9:16 (HEVC cầm tay — cận cảnh, rung lắc).
2. **Nhiễu màu sắc công nghiệp tĩnh (Hard Negatives gây FP):** Áo bảo hộ màu cam (`factory3`), áo phản quang vàng (`factory1`, `factory2`), cọc tiêu sọc vàng-đen (`phone1`, `phone2`), biển số vàng (`phone3`), phản xạ sàn bóng (`factory1`).
3. **Khói mỏng tương phản thấp & lửa chập chờn (Hard Positives gây FN):** Khói trắng mỏng hòa lẫn nền bê tông xám (`phone4`), lửa mồi nhỏ bị che khuất một phần trong thùng giấy (`phone3`), lửa bị gió tạt đứt quãng (`phone1`, `phone2`).
4. **Tính liên tục theo thời gian (Temporal Dynamics):** Trong thực tế vận hành CCTV, báo động giả kéo dài 1–2 frame (flickering FP) gây phiền toái nghiêm trọng, nhưng trễ cảnh báo (Time-to-Detect) quá 1–2 giây lại gây nguy cơ mất an toàn cháy nổ.

---

## 2. Kiến Trúc Giải Pháp Tổng Thể (End-to-End Pipeline)

Hệ thống được thiết kế theo kiến trúc module hóa tách biệt rõ 5 tầng xử lý, cho phép bật/tắt từng thành phần qua `configs/config.yaml` để thực hiện kiểm chứng **Ablation Study (Baseline vs. Improved)** minh bạch:

```mermaid
flowchart LR
    A["1. Video Input<br/>(CCTV 16:9 / Phone 9:16)"] --> B["2. Preprocessing<br/>(Aspect-Aware Letterbox,<br/>RGB Norm, Stride/ROI)"]
    B --> C["3. Model Inference<br/>(YOLOv11s Fire/Smoke<br/>FP16 / ONNX / PyTorch)"]
    C --> D["4. Post-Processing & Heuristics<br/>• Class-Aware Soft-NMS<br/>• Static-Distractor Flicker Filter<br/>• Dual-Threshold Hysteresis<br/>• K-of-N Temporal Persistence + EMA"]
    D --> E["5. Output & Benchmark<br/>• Alert Stream & Annotated Video<br/>• Precision/Recall/mAP/FAR/TTD<br/>• FPS / VRAM / RAM Telemetry<br/>• Automated FP/FN Failure Dump"]
```

### Chi tiết các tầng trong Pipeline:
1. **Tầng Input & Preprocessing (`src/dataset.py`):**
   - Hỗ trợ đọc đồng bộ cả H.264 và HEVC (H.265), giữ nguyên metadata gốc (FPS, resolution, orientation).
   - Áp dụng **Aspect-Ratio-Preserving Letterbox Resize** (kích thước mặc định `640×640`, hỗ trợ `960×960` cho CCTV nhỏ) nhằm tránh méo hình đặc biệt trên video dọc `1080×1920` của nhóm `phone1–4`.
2. **Tầng Model Inference (`src/models/`):**
   - Tách biệt interface `BaseDetector` giúp hoán đổi mượt mà giữa các mô hình ứng viên (`YOLOv8n`, `YOLOv11s`, `RT-DETR-l`) và cả bộ `OpenCVBaselineDetector` (dùng để chạy smoke-test/so sánh phương pháp cổ điển không cần GPU/weights).
   - Chuẩn hóa đầu ra thành danh sách `Detection(bbox_xyxy, confidence, class_id, class_name)` với 2 lớp chuẩn: `0: fire`, `1: smoke`.
3. **Tầng Post-Processing & Heuristics (`src/postprocessing/`):**
   - **Class-Aware NMS / Soft-NMS:** Xử lý độc lập `fire` và `smoke` vì lửa và khói thường chồng lấn không gian mạnh (như `factory1–3`), không được triệt tiêu lẫn nhau.
   - **Static-Distractor Flicker / Motion-Energy Filter (`heuristics.py`):** Theo dõi biến thiên độ chói (luminance temporal variance) và năng lượng chuyển động nội tại trong vùng ROI ứng viên qua các frame liên tiếp; giảm trọng số hoặc loại bỏ các đối tượng màu cam/vàng hoàn toàn tĩnh (cọc tiêu `phone1/2`, áo bảo hộ người nằm bất động `factory3`, biển số `phone3`).
   - **Dual-Threshold Hysteresis + K-of-N Temporal Persistence (`temporal_filter.py`):** Duy trì tracker nhẹ dựa trên IoU + bộ đệm trượt $N$ frame; chỉ phát cảnh báo khi đối tượng tồn tại tối thiểu $K/N$ frame (hoặc vượt ngưỡng `conf_high` fast-path), đồng thời làm mượt điểm tin cậy bằng EMA để chống chập chờn FN khi gió tạt lửa.
4. **Tầng Evaluation & Telemetry (`src/utils/benchmark.py`, `evaluation/`):**
   - Đo thời gian tách biệt từng pha: `decode_ms`, `preprocess_ms`, `inference_ms`, `postprocess_ms` → tính cả **Inference FPS** lẫn **End-to-End FPS**.
   - Ghi nhận Peak GPU VRAM (`torch.cuda.max_memory_allocated` + `pynvml`), GPU Utilization (%), System RAM RSS (`psutil`).
   - Tự động đối chiếu với Ground Truth và xuất ảnh cắt các ca lỗi **FP / FN** (`evaluation/visualize_failures.py`).

---

## 3. So Sánh 3 Mô Hình Ứng Viên & Căn Cứ Lựa Chọn

Dựa trên đặc thù bài toán giám sát cháy nổ thời gian thực (yêu cầu đồng thời: độ nhạy cao với đốm lửa/khói nhỏ ở xa, ít báo động giả theo màu, và đạt ≥30 FPS ở độ phân giải Full HD để xử lý đa luồng CCTV), nhóm đánh giá 3 kiến trúc tiêu biểu (nguồn công khai từ Ultralytics & Baidu PaddleDetection):

| Tiêu chí kỹ thuật | Ứng viên 1: **YOLOv8n** *(Baseline)* | Ứng viên 2: **YOLOv11s** *(Đề xuất chính)* | Ứng viên 3: **RT-DETR-l** *(Transformer Candidate)* |
| :--- | :---: | :---: | :---: |
| **Kiến trúc cốt lõi** | Anchor-free CNN (C2f backbone + PANet neck) | Anchor-free CNN + **C3k2** + **C2PSA** (Spatial Attention) | Hybrid Encoder + Deformable Transformer Decoder (NMS-free) |
| **Số tham số (Params)** | ~3.2M | ~9.4M | ~32.0M |
| **Chi phí tính toán (GFLOPs @ 640)** | ~8.7 GFLOPs | ~21.5 GFLOPs | ~110.0 GFLOPs |
| **COCO mAP@50-95 (tham chiếu công khai)** | 37.3% | 47.0% | 53.0% |
| **Tốc độ TensorRT FP16 (tham chiếu T4/3080Ti)** | Cực nhanh (~1.5 ms / >400 FPS trên 3080 Ti) | Rất nhanh (~2.5 ms / ~250–350 FPS trên 3080 Ti) | Trung bình (~9–12 ms / ~80–110 FPS trên 3080 Ti) |
| **GPU VRAM suy luận (Batch=1, FP16)** | ~0.5 – 0.8 GB | ~1.0 – 1.4 GB | ~2.5 – 3.5 GB |
| **Khả năng phát hiện lửa nhỏ & khói mờ** | Hạn chế — dễ bỏ sót khói mỏng (`phone4`) và lửa mồi nhỏ (`phone3`, `factory1` t=3s) | **Tốt** — khối `C2PSA` tăng cường chú ý không gian cho vùng khói mờ, biên không rõ ràng | **Rất tốt** — cơ chế self-attention toàn cục phân biệt ngữ cảnh áo bảo hộ/cọc tiêu với lửa thật tốt nhất |
| **Khả năng mở rộng đa luồng CCTV** | Rất cao (16–32 camera / RTX 3080 Ti) | **Cao (8–16 camera / RTX 3080 Ti)** | Thấp (2–4 camera / RTX 3080 Ti), tốn VRAM |
| **Độ chín hệ sinh thái & Pretrained D-Fire/FASDD** | Rất phổ biến, nhiều weights mở | Tương thích hoàn toàn Ultralytics API, fine-tune nhanh | Ít weights fire/smoke mở sẵn, fine-tune nặng hơn |

### Căn cứ lựa chọn cuối cùng: **YOLOv11s + Temporal/Heuristic Post-Processing**
1. **Tại sao không dừng ở YOLOv8n?** YOLOv8n tuy cực nhẹ nhưng dung lượng biểu diễn hạn chế (3.2M params, không có cơ chế attention không gian), dễ phát sinh FN ở khói trắng tương phản thấp (`phone4.mp4`) và lửa khởi phát nhỏ ở góc rộng (`factory1.mp4`), đồng thời dễ nhầm màu cam/vàng. Do đó, **YOLOv8n được giữ làm Baseline** để đối chiếu.
2. **Tại sao chọn YOLOv11s thay vì RT-DETR-l cho phương án triển khai chính?**
   - **YOLOv11s** tích hợp khối **C2PSA (Cross Stage Partial with Spatial Attention)** giúp cải thiện rõ rệt khả năng tập trung vào đặc trưng kết cấu/mờ của khói và đốm lửa nhỏ so với YOLOv8n (+9.7 mAP trên COCO benchmark công khai), nhưng chi phí tính toán chỉ bằng **~1/5 so với RT-DETR-l** (21.5 vs 110 GFLOPs).
   - Những điểm yếu cố hữu về ngữ cảnh toàn cục của CNN (dễ nhận nhầm cọc tiêu vàng hoặc áo cam nằm yên) được bù đắp hiệu quả với chi phí gần như bằng 0 (<1.5 ms/frame trên CPU) thông qua tầng **Temporal Persistence + Static-Distractor Flicker Filter**, mang lại tỷ lệ *Hiệu năng / Chi phí (Accuracy-per-Compute)* tối ưu nhất cho hệ thống giám sát CCTV đa kênh của ORBRO.
   - **RT-DETR-l** vẫn được tích hợp sẵn cấu hình trong `configs/config.yaml` để làm ứng viên so sánh hoặc đóng vai trò **Stage-2 Verifier (Cascade Architecture)** khi cần độ chính xác cực đại cho hệ thống cảnh báo ít kênh.

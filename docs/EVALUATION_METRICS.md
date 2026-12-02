# Evaluation Metrics & Benchmarking Protocol — Task A1 (Fire & Smoke Detection)

Tài liệu này quy định chuẩn mực đo lường định lượng cho bài toán **A1: Fire & Smoke Detection**, đảm bảo mọi chỉ số (Precision, Recall, F1, mAP, FAR, TTD, FPS, GPU VRAM, GPU Utilization, RAM) đều **xác minh được, không mơ hồ và có thể tái lập 100%** thông qua script [`evaluation/evaluate.py`](file:///d:/projects/ORBRO-Vina/evaluation/evaluate.py).

---

## 1. Quy Chuẩn Ground Truth (GT) & Ngưỡng Đánh Giá

Vì dữ liệu video thực tế (`a1_fire`) vừa phục vụ cảnh báo sự kiện theo thời gian (CCTV alerting) vừa cần định vị không gian (bounding box), hệ thống quy định **2 cấp độ Ground Truth song song**:

### 1.1. Cấp độ 1 — Frame-level & Event-level Temporal GT *(Bắt buộc cho toàn bộ 7 video)*
- **Định dạng lưu trữ:** `data/ground_truth/annotations.json`
- **Cấu trúc:** Với mỗi video, gán nhãn các khoảng khung hình `(start_frame, end_frame)` (hoặc giây `[start_sec, end_sec]`) cho từng lớp (`fire`, `smoke`):
  - **Normal segment:** Không có lửa và không có khói nhìn thấy được bằng mắt thường (VD: `factory3.mp4` từ `0.0s` đến `10.8s` dù có công nhân áo cam nằm trên sàn).
  - **Smoke onset:** Frame đầu tiên xuất hiện đám khói có thể phân biệt rõ khỏi nền.
  - **Fire onset:** Frame đầu tiên xuất hiện ngọn lửa sáng nhìn thấy trực tiếp (không tính phản xạ ánh lửa lên sàn/tường).
- **Quy tắc khớp Frame-level:**
  - Tại frame $t$ và lớp $c \in \{\text{fire}, \text{smoke}\}$:
    - **TP (True Positive):** GT có lớp $c$ tại frame $t$ VÀ mô hình có ít nhất 1 dự đoán lớp $c$ vượt ngưỡng hoạt động (sau post-processing).
    - **FP (False Positive):** GT **không** có lớp $c$ tại frame $t$ NHƯNG mô hình phát sinh dự đoán lớp $c$.
    - **FN (False Negative):** GT có lớp $c$ tại frame $t$ NHƯNG mô hình không dự đoán ra lớp $c$.
    - **TN (True Negative):** Cả GT và mô hình đều không có lớp $c$ tại frame $t$.

### 1.2. Cấp độ 2 — Spatial Bounding-Box GT *(Đo Localization Precision/Recall & mAP)*
- **Định dạng lưu trữ:** `data/ground_truth/boxes/<video_stem>.json` (hoặc YOLO txt chuẩn hóa `[class_id, cx, cy, w, h]` trên các keyframes lấy mẫu đều 1 FPS — ~314 keyframes trên 7 video).
- **Tiêu chuẩn IoU Threshold:**
  $$\text{IoU}(B_p, B_{gt}) = \frac{\text{Area}(B_p \cap B_{gt})}{\text{Area}(B_p \cup B_{gt})}$$
  - **Chuẩn chính (`IoU >= 0.50`):** Áp dụng cho cả `fire` và `smoke` theo chuẩn PASCAL VOC / COCO `AP@50` để so sánh công bằng với tài liệu công khai.
  - **Chuẩn phụ cho khói (`IoU >= 0.30`, báo cáo riêng `Recall_smoke@0.3`):** Do khói là vật thể vô định hình (amorphous), biên mờ và liên tục khuếch tán (đặc biệt ở `phone4.mp4`), nhiều nghiên cứu về Fire/Smoke Detection (như D-Fire, FASDD) bổ sung ngưỡng IoU 0.30 để đánh giá chính xác khả năng khoanh vùng khói mà không phạt quá nặng sai lệch biên mờ.
- **Quy tắc ghép cặp (Greedy 1-to-1 Matching):**
  - Sắp xếp các dự đoán trong mỗi frame theo `confidence` giảm dần; mỗi box GT chỉ được ghép tối đa với 1 dự đoán có cùng `class_id` và `IoU >= iou_threshold` lớn nhất. Các dự đoán dư thừa trùng lên cùng một GT bị tính là **FP**.

### 1.3. Tiêu chuẩn Confidence Threshold
| Chế độ | Ngưỡng `fire` | Ngưỡng `smoke` | Ghi chú |
| :--- | :---: | :---: | :--- |
| **Baseline (Single-frame)** | `0.25` | `0.25` | Ngưỡng mặc định phổ biến của Ultralytics YOLO; đo thêm đường cong PR sweep `conf ∈ [0.10, 0.90]` bước `0.05`. |
| **Improved (Dual-Threshold Hysteresis)** | `conf_high = 0.45`<br>`conf_low = 0.25` | `conf_high = 0.35`<br>`conf_low = 0.18` | `conf_high` kích hoạt nhanh sự kiện mới; `conf_low` duy trì track đang cháy/khói qua các frame gió tạt hoặc khói mỏng. |

---

## 2. Công Thức Tính Toán Các Chỉ Số Hiệu Năng

### 2.1. Chỉ số Độ Chính Xác (Accuracy Metrics)
Với từng lớp $c \in \{\text{fire}, \text{smoke}\}$ và tổng hợp mức sự kiện (`any_hazard = fire OR smoke`):

1. **Precision (Độ chính xác dự đoán — phản ánh khả năng chống báo động giả):**
   $$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$$

2. **Recall (Độ nhạy — phản ánh khả năng không bỏ sót cháy/khói):**
   $$\text{Recall}_c = \frac{TP_c}{TP_c + FN_c}$$

3. **F1-Score (Trung bình điều hòa Precision & Recall):**
   $$F_{1,c} = \frac{2 \cdot \text{Precision}_c \cdot \text{Recall}_c}{\text{Precision}_c + \text{Recall}_c}$$

4. **Average Precision (AP) & mAP@0.50 (tính theo tích phân toàn điểm — All-Point Interpolation, chuẩn COCO/PASCAL VOC 2010+):**
   $$\text{AP}_c = \sum_{k} (R_k - R_{k-1}) \cdot \max_{j \ge k} P_j, \qquad \text{mAP}@0.50 = \frac{1}{|C|} \sum_{c \in C} \text{AP}_c$$

5. **Chỉ số đặc thù vận hành CCTV thực tế (Service-Level KPIs):**
   - **False Alarm Rate (FAR / phút):** Số frame (hoặc số đợt cảnh báo độc lập) báo động giả trên mỗi phút video bình thường (Normal):
     $$\text{FAR}_{\text{event/min}} = \frac{\text{Số đợt cảnh báo giả trong đoạn Normal}}{\text{Tổng thời lượng đoạn Normal (phút)}}$$
   - **Time-to-Detect (TTD — Độ trễ phát hiện sớm, đơn vị giây):** Khoảng thời gian từ frame khởi phát thực tế $t_{\text{onset}}^{\text{GT}}$ đến frame đầu tiên hệ thống phát cảnh báo xác nhận $t_{\text{alert}}^{\text{pred}}$:
     $$\text{TTD} = \frac{t_{\text{alert}}^{\text{pred}} - t_{\text{onset}}^{\text{GT}}}{\text{FPS}_{\text{video}}}$$
     *(Mục tiêu dịch vụ thực tế: $\text{TTD} \le 1.0\text{s}$ cho cháy bùng và $\le 2.0\text{s}$ cho khói khởi phát).*

---

### 2.2. Chỉ số Hiệu Năng Hệ Thống (System & Resource Metrics)

Mọi phép đo đều thực hiện sau **warm-up** (mặc định 20 frames) để loại bỏ overhead khởi tạo CUDA context / cuDNN autotuner:

1. **Throughput (FPS) & Latency (ms/frame):**
   - **Inference-only FPS:** Chỉ tính thời gian forward pass của mô hình (đồng bộ `torch.cuda.synchronize()` trước và sau forward trên GPU):
     $$\text{FPS}_{\text{inf}} = \frac{N_{\text{frames}}}{\sum_{i=1}^{N} t_{\text{inf}, i}}$$
   - **End-to-End Pipeline FPS:** Tính toàn bộ chuỗi `Video Decode + Preprocess + Model Inference + Post-processing` (không tính ghi file video demo ra đĩa trừ khi bật cờ `--save-video`):
     $$\text{FPS}_{\text{e2e}} = \frac{N_{\text{frames}}}{T_{\text{total, wall}}}$$
   - Báo cáo thêm **Mean Latency**, **P95 Latency**, và **P99 Latency (ms)** để đánh giá độ ổn định thời gian thực (jitter).

2. **GPU VRAM Footprint (MB):**
   - **PyTorch Peak Allocated VRAM:** `torch.cuda.max_memory_allocated() / 1024**2` (reset bằng `torch.cuda.reset_peak_memory_stats()` trước mỗi run).
   - **Total Process GPU Memory (NVML):** Đọc qua `pynvml.nvmlDeviceGetComputeRunningProcesses()` (bao gồm cả CUDA context + TensorRT/cuDNN workspace — sát với dung lượng chiếm dụng thực tế khi triển khai nhiều container).

3. **GPU Utilization (%):**
   - Lấy mẫu nền (background polling thread, chu kỳ 200 ms) qua `pynvml.nvmlDeviceGetUtilizationRates().gpu`, báo cáo **Mean GPU Util (%)** và **Peak GPU Util (%)**.

4. **System RAM Footprint (MB) & CPU Utilization (%):**
   - Đo bằng `psutil.Process(os.getpid()).memory_info().rss / 1024**2` (Peak RSS và Delta RSS so với trước khi load model).
   - Đo CPU Utilization trung bình qua `psutil.Process().cpu_percent()`.

---

## 3. Quy Chuẩn Báo Cáo Môi Trường & Phương Pháp Quy Đổi Cấu Hình Chuẩn

### 3.1. Khai báo môi trường đo thực tế
Mọi lần chạy script `main.py` và `evaluation/evaluate.py` tự động xuất block `hardware_environment` vào báo cáo JSON, bao gồm:
- CPU model, số nhân/luồng
- GPU model, VRAM tổng, GPU Driver version, CUDA / cuDNN version (hoặc `CPU-only` nếu máy không có GPU rời)
- Tổng RAM hệ thống, OS version, Python / PyTorch / OpenCV / Ultralytics versions.

### 3.2. Phương pháp ước lượng hiệu năng trên cấu hình chuẩn ORBRO
Đề bài khuyến khích dự phóng hiệu năng trên cấu hình chuẩn:
- **CPU:** Intel Core i9 Gen 12th (VD: i9-12900K, 16 cores / 24 threads)
- **GPU:** **NVIDIA GeForce RTX 3080 Ti (12 GB GDDR6X)**
  - Kiến trúc Ampere (GA102), **10,240 CUDA cores**, 320 Tensor Cores (Gen 3)
  - Sức mạnh tính toán công khai: **34.1 TFLOPS (FP32)** | **~136.4 TFLOPS (FP16 Dense Tensor Core)**
  - Băng thông bộ nhớ: **912.4 GB/s** | Hỗ trợ phần cứng **NVDEC Gen 5** (giải mã trực tiếp H.264 & HEVC 1080p ở >300 FPS).

#### Công thức quy đổi có căn cứ (Roofline-Aware Scaling Model)
Để tránh ước lượng cảm tính, script `src/utils/benchmark.py` sử dụng mô hình quy đổi theo **Roofline Model** chia tách rõ 2 phần:

$$T_{\text{e2e}}^{\text{ref}} = T_{\text{cpu\_io}}^{\text{ref}} + T_{\text{gpu\_inf}}^{\text{ref}} + T_{\text{post}}^{\text{ref}}$$

1. **Khi máy đo thực tế có NVIDIA GPU (cùng họ precision FP16/FP32):**
   - Tác vụ suy luận CNN nhỏ như YOLOv8n/YOLOv11s ở `batch=1` chịu giới hạn hỗn hợp giữa **Memory Bandwidth** ($\alpha \approx 0.65$) và **Compute TFLOPS** ($1 - \alpha \approx 0.35$) cộng thêm **kernel launch overhead cố định** ($t_0 \approx 0.45\text{ ms}$):
     $$T_{\text{gpu\_inf}}^{\text{ref}} = t_0 + (T_{\text{gpu\_inf}}^{\text{local}} - t_0) \cdot \left[\alpha \frac{\text{BW}_{\text{local}}}{\text{BW}_{\text{3080Ti}}} + (1 - \alpha) \frac{\text{TFLOPS}_{\text{local}}}{\text{TFLOPS}_{\text{3080Ti}}}\right]$$
   - Tỉ lệ hệ số quy đổi tham chiếu từ các GPU phổ biến sang RTX 3080 Ti (dựa trên thông số kỹ thuật chính thức của NVIDIA):
     | GPU đo thực tế | FP32 TFLOPS | Memory BW (GB/s) | Hệ số tốc độ ước tính sang RTX 3080 Ti (Batch=1) |
     | :--- | :---: | :---: | :---: |
     | **NVIDIA T4 (Colab/Cloud)** | 8.1 | 300 GB/s | **~3.1× – 3.5× nhanh hơn** |
     | **RTX 3060 (12GB)** | 12.7 | 360 GB/s | **~2.3× – 2.6× nhanh hơn** |
     | **RTX 4060 Laptop** | 15.6 | 256 GB/s | **~2.4× – 2.8× nhanh hơn** |
     | **RTX 3080 Ti (Reference)** | **34.1** | **912 GB/s** | **1.0× (Chuẩn gốc)** |

2. **Khi máy đo thực tế chạy CPU-only:**
   - **Không nhân hệ số tuyến tính đơn thuần từ CPU sang GPU** (vì dễ gây sai số lớn). Thay vào đó:
     - Báo cáo trung thực 100% số liệu đo thực tế trên CPU local.
     - Trích dẫn trực tiếp số liệu benchmark công khai chuẩn hóa của Ultralytics trên **NVIDIA T4 TensorRT FP16** (YOLOv8n: `1.47 ms`, YOLOv11s: `2.5 ms` @ 640×640), sau đó quy đổi từ T4 sang RTX 3080 Ti theo công thức Roofline ở trên (có xét đến `kernel_launch_overhead` ~0.5 ms và chi phí decode/preprocess ~1.5–2.5 ms trên i9-12th), đưa ra **khoảng dự phóng bảo thủ (Conservative Interval)** thay vì một con số duy nhất.

> **Nguyên tắc minh bạch:** Mọi con số dự phóng cho RTX 3080 Ti luôn được gắn nhãn rõ `[ESTIMATED — Roofline Projection]` và tách biệt hoàn toàn khỏi số liệu đo thực tế `[MEASURED]`.

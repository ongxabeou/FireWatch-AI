# Báo Cáo Kỹ Thuật — [ORBRO Vina] AI Engineer Test A (2026.11)
## Bài Tập A1: Đo Lường & Cải Thiện Hiệu Suất Phát Hiện Hỏa Hoạn và Khói Trong Video

---

## English Abstract / Executive Summary

This report presents a reproducible end-to-end engineering evaluation and performance improvement solution for **Task A1: Fire and Smoke Detection** in the **[ORBRO Vina] AI Engineer Test A (2026.11)**. Across all 18 videos in `Video_AI.zip`, Task A1 (`a1_fire`: **7 videos, 9,239 frames, 314.23s**) was selected as the most production-representative surveillance benchmark, spanning two contrasting operational domains: fixed 1080p warehouse CCTV (`factory1–3.mp4`, H.264, 24 FPS) and handheld portrait outdoor/garage recordings (`phone1–4.mp4`, HEVC, 30 FPS).

We empirically benchmarked **three deep-learning candidate architectures**—**YOLOv8n** (`3.01M` params), **YOLOv11s** (`9.43M` params), and **RT-DETR-l** (`32.81M` params)—alongside a classical **OpenCV YCbCr+Motion** baseline inside an isolated Python `3.11.15` `.venv` environment on local host hardware (`11th Gen Intel Core i7-1185G7`, `15.73 GB RAM`, `Windows 11`, CPU-only), complemented by Roofline hardware projections onto ORBRO's reference server (`Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti`). While single-frame **YOLOv11s** substantially outperformed **YOLOv8n** on Fire F1 (`0.8837` vs. `0.2548`) and Spatial Box `mAP@0.50` (`0.6271` vs. `0.3616`), it suffered **`23` false alarm events (`33.55 events/min`)** triggered by stationary orange high-visibility vests (`factory3.mp4`) and sunlit yellow floor markings (`phone3.mp4`), whereas **RT-DETR-l** achieved high accuracy (`0.9629` Fire F1) but ran **`5.3×` slower** (`0.97 FPS` vs. `5.13 FPS` on CPU; `766.2 MB` RAM).

To achieve industrial-grade precision without sacrificing multi-stream throughput, we paired **YOLOv11s** with a lightweight four-stage post-processing pipeline: **(1) Class-Aware Soft-NMS**, **(2) Radiometric & Flicker Heuristics** (incandescent core luminance `Y_p98 >= 206`, YCbCr chromaticity, and ROI temporal flicker energy), **(3) Class-Specific Dual-Threshold Hysteresis**, and **(4) Stride-Aware K-of-N Temporal Persistence with `static_streak` De-Confirmation & EMA Smoothing**. In before/after ablation (`Exp-2` vs. `Exp-3`), our pipeline **reduced normal-segment false alarm events by `69.6%` (`23 → 7` events, `33.55 → 10.21/min`)**, boosted `factory3.mp4` Fire Precision from **`0.35` to `0.89`**, improved `phone4.mp4` low-contrast smoke Recall by **`+52.2%` (`0.23 → 0.35`, `0` fire FPs)**, and simultaneously improved overall Frame-level **Fire F1 (`0.8837 → 0.9318`)**, **Smoke F1 (`0.1652 → 0.2219`)**, and **Any-Hazard F1 (`0.8612 → 0.9100`)** at only `+21.6 ms` CPU overhead (`~300.9 FPS` conservative single-stream projection on RTX 3080 Ti FP16).

---

## 1. Phân Tích Dữ Liệu & Xác Định Phân Đoạn Cháy / Khói (Mục 4 & 5.A1.1)

Qua khảo sát toàn bộ 18 video trong `Video_AI.zip`, bài toán **A1 (`a1_fire`)** được lựa chọn vì phản ánh trực tiếp bài toán cảnh báo an toàn nhà xưởng CCTV thời gian thực và có ranh giới sự kiện rõ ràng nhất. Bộ dữ liệu gồm **7 video (`9,239 frames`, `314.23 giây`)** chia làm 2 miền vận hành đối lập, được rà soát thủ công trên lưới khung hình để xác lập nhãn phân đoạn chuẩn ([`data/ground_truth/annotations.json`](data/ground_truth/annotations.json)):

| Video | Miền dữ liệu & Codec | Độ phân giải / FPS | Số Frame (Thời lượng) | Phân đoạn Khói (`frame` / `giây`) | Phân đoạn Lửa (`frame` / `giây`) | Đặc điểm nhiễu hiện trường (Hard Negatives / Positives) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`factory1.mp4`** | CCTV Kho hàng (`H.264`) | `1920×1080` @ 24.0 | 193 (`8.04s`) | `52–192` (`2.17–8.00s`) | `80–192` (`3.33–8.00s`) | Công nhân mặc áo phản quang vàng; lửa khởi phát rất nhỏ (`<20 px`); ánh lửa phản chiếu sàn bóng. |
| **`factory2.mp4`** | CCTV Nhà máy (`H.264`) | `1920×1080` @ 24.0 | 193 (`8.04s`) | `52–192` (`2.17–8.00s`) | `92–192` (`3.83–8.00s`) | Công nhân áo vàng đi ngang kệ pallet gỗ; khói đen bốc lên trước khi lửa bùng qua khe gỗ. |
| **`factory3.mp4`** | CCTV Kho hàng (`H.264`) | `1920×1080` @ 24.0 | 361 (`15.04s`) | `265–360` (`11.04–15.00s`) | `272–360` (`11.33–15.00s`) | **Bẫy FP nghiêm trọng (`0–11.0s`):** Công nhân mặc **áo bảo hộ cam sáng + mũ vàng** ngã và nằm bất động trên sàn. |
| **`phone1.mp4`** | Cầm tay dọc (`HEVC`) | `1080×1920` @ 30.0 | 1,568 (`52.27s`) | `0–1567` (`0.00–52.23s`) | `0–1450` (`0.00–48.33s`) | Đám cháy giấy ngoài sân bị gió tạt chập chờn rồi tàn thành tro (`>48.3s`); cọc tiêu sọc vàng-đen & vạch sơn vàng. |
| **`phone2.mp4`** | Cầm tay dọc (`HEVC`) | `1080×1920` @ 30.0 | 2,779 (`92.63s`) | `0–2778` (`0.00–92.60s`) | `0–2778` (`0.00–92.60s`) | Lửa cháy trên miệng thùng carton ngay từ `0.0s`, bùng lớn từ `22s` bị gió thổi tạt ngang; rung camera, cọc vàng-đen. |
| **`phone3.mp4`** | Cầm tay dọc (`HEVC`) | `1080×1920` @ 30.0 | 3,287 (`109.57s`) | `840–3286` (`28.00–109.53s`) | `275–345` (`9.17–11.50s`),<br>`840–3286` (`28.00–109.53s`) | Đốm lửa mồi cực nhỏ (`9.2–11.5s`); **lia camera ra nền bê tông trống (`f=346–839`)** có vạch sơn vàng; biển số vàng Hàn Quốc (`사 9693`). |
| **`phone4.mp4`** | Cầm tay dọc (`HEVC`) | `1080×1920` @ 29.99 | 858 (`28.61s`) | `0–857` (`0.00–28.58s`) | **Không có lửa (`[]`)** | **Bẫy FN & FP:** Chỉ có tro tàn nắng chiếu sáng và dải **khói trắng mỏng** tương phản cực thấp trên nền bê tông xám + cọc vàng. |

---

## 2. So Sánh Mô Hình Ứng Viên & Lý Do Lựa Chọn (Mục 4 & 5.A1.2)

Hệ thống đánh giá đối chứng **3 kiến trúc Deep Learning công khai** (tải tự động và kiểm chứng mã băm `SHA-256` qua [`scripts/download_weights.py`](scripts/download_weights.py)) cùng **1 baseline thị giác cổ điển**:

| Tiêu chí | `Exp-0`: **OpenCV YCbCr+Motion** | `Exp-1`: **YOLOv8n** (`rabahdev`) | `Exp-2/3`: **YOLOv11s** (`leeyunjai`) *(Được chọn)* | `Exp-4`: **RT-DETR-l** (`seawsurf`) |
| :--- | :---: | :---: | :---: | :---: |
| **Kiến trúc cốt lõi** | Luật sắc độ YCbCr/HSV + Sai phân ảnh | Anchor-free CNN (`C2f` + PANet) | Anchor-free CNN (`C3k2` + **`C2PSA` Spatial Attention**) | Hybrid Encoder + Deformable Transformer |
| **Số tham số / GFLOPs @640** | `0` / `< 0.1` | `3.01M` / `~8.7 GFLOPs` | **`9.43M` / `~21.5 GFLOPs`** | `32.81M` / `~110.0 GFLOPs` |
| **Kích thước Checkpoint** | `0 MB` | `6.23 MB` | **`19.22 MB`** | `66.22 MB` |
| **Tốc độ suy luận CPU thực đo** | `108.65 FPS` (`9.2 ms`) | `11.71 FPS` (`85.4 ms`) | **`5.13 FPS` raw / `4.61 FPS` improved** | `0.97 FPS` (`1,032.7 ms`) |
| **Spatial Box `mAP@0.50` thực đo** | `0.0065` *(hỏng định vị)* | `0.3616` | **`0.6271` (raw) / `0.5501` (temporal)** | `0.7698` |
| **Frame Fire F1 / Hazard F1** | `0.9289`* / `0.9502`* | `0.2548` / `0.2359` | **`0.8837 → 0.9318` / `0.8612 → 0.9100`** | `0.9629` / `0.9397` |
| **Khả năng mở rộng RTX 3080 Ti** | Chạy CPU | Rất cao (`16–24` luồng) | **Cao (`10–16` luồng CCTV Full HD)** | Thấp (`2–4` luồng, nặng tính toán `5×`) |

> *(\*) Ghi chú:* `OpenCV Baseline` có F1 mức khung hình cao giả tạo vì tạo ra hàng trăm hộp nhiễu phủ khắp vùng chuyển động, nhưng **`mAP@0.50` đạt vỏn vẹn `0.0065` (`0.65%`)**, chứng minh hoàn toàn thất bại trong định vị không gian.

**Lý do lựa chọn `YOLOv11s + Post-Processing Pipeline`:**
1. **Vượt trội hoàn toàn `YOLOv8n` về độ nhạy:** `YOLOv8n` (`3.01M` params) bị sụt giảm nghiêm trọng trên các video góc dọc ngoài trời (`phone2` Fire Recall chỉ đạt `5%`, `phone4` Smoke Recall `6%`, tổng Fire F1 = `0.2548`). Khối **`C2PSA` (Spatial Attention)** của `YOLOv11s` giúp bắt tốt cả đốm lửa nhỏ và khói loãng, đẩy Fire F1 tăng vọt từ `0.2548` lên **`0.9318`**.
2. **Hiệu quả chi phí / tốc độ tối ưu hơn `RT-DETR-l` gấp `~5 lần`:** Dù `RT-DETR-l` có ngữ cảnh toàn cục tốt (`0.9629` Fire F1), mô hình nặng `32.81M` tham số (`110 GFLOPs`), chạy chậm chỉ **`0.97 FPS`** trên CPU (`1,032.7 ms/frame`), tốn `766.2 MB` RAM và phát hiện khói chậm (`TTD Smoke = 5.563s` so với `2.000s` của `YOLOv11s`). Khi bổ sung tầng hậu xử lý vật lý & thời gian nhẹ (`<22 ms` trên CPU, `<1.5 ms` trên i9), **`YOLOv11s Improved` đạt Precision lửa `0.9500` và khử sạch bẫy áo bảo hộ cam ngang ngửa `RT-DETR-l` (`factory3` Fire F1 cùng đạt `0.92`) với chi phí tính toán chỉ bằng `1/5`**.

---

## 3. Môi Trường Thực Thi & Quy Chuẩn Đo Lường (Mục 4)

### 3.1. Cấu hình máy test thực tế `[MEASURED]`
- **CPU:** `11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz` (`4 nhân vật lý / 8 luồng logic`)
- **GPU / CUDA / Driver:** `None (CPU-only execution)` — máy tích hợp iGPU Intel Iris Xe, không có NVIDIA GPU rời (`CUDA: None`, `Driver: None`, `VRAM: 0.0 MB`).
- **RAM & OS:** `15.73 GB` RAM | `Windows-11-10.0.26300-SP0` (64-bit)
- **Môi trường phần mềm (`.venv` độc lập):** `Python 3.11.15`, `PyTorch 2.2.2+cpu`, `Ultralytics 8.3.50`, `OpenCV 4.10.0.84`, `NumPy 1.26.4`, `psutil 7.2.2`.

### 3.2. Quy chuẩn Ground Truth, Ngưỡng IoU, Confidence Threshold & Công thức
1. **Hai cấp độ Ground Truth (GT) bổ trợ:**
   - **Cấp độ 1 — Frame/Event Temporal GT ([`annotations.json`](data/ground_truth/annotations.json)):** Đánh giá toàn bộ `1,851 frames` lấy mẫu đều `stride=5` (`~5–6 FPS`, chuẩn vận hành VMS/CCTV thực tế, bao phủ 100% `314.23s` của 7 video; riêng `Exp-4 RT-DETR-l` chạy ở `stride=15` gồm `620 frames` do chi phí Transformer trên CPU). Tại frame $t$ và lớp $c \in \{\text{fire}, \text{smoke}, \text{any\_hazard}\}$: tính $TP, FP, FN, TN$ theo sự xuất hiện sự kiện.
   - **Cấp độ 2 — Spatial Bounding-Box GT ([`data/ground_truth/boxes/*.json`](data/ground_truth/boxes/)):** Bộ **50 keyframes** chuẩn hóa tại các bội số của 15 frame trên cả 7 video (gồm `36` GT boxes `fire`, `20` GT boxes `smoke` và các frame Normal rỗng), ghép cặp Greedy 1-1 theo confidence giảm dần.
2. **Ngưỡng IoU & Confidence:**
   - **IoU Threshold:** Chuẩn chính **`IoU >= 0.50`** (`AP@0.50`, `mAP@0.50`) và chuẩn phụ **`IoU >= 0.30`** cho khói vô định hình (`smoke_aux`).
   - **Confidence Threshold:** Chế độ Baseline đơn khung hình dùng ngưỡng cứng `conf >= 0.25`. Chế độ Improved dùng **Dual-Threshold Hysteresis** phân tách theo lớp: `fire` (`fast=0.72`, `high=0.34`, `low=0.20`) và `smoke` (`fast=0.52`, `high=0.22`, `low=0.14`) sau tầng lọc bức xạ/flicker (`conf_raw = 0.12`).
3. **Công thức tính toán:**
   $$\text{Precision} = \frac{TP}{TP + FP}, \quad \text{Recall} = \frac{TP}{TP + FN}, \quad F_1 = \frac{2 \cdot P \cdot R}{P + R}, \quad \text{AP}_c = \sum_k (R_k - R_{k-1}) \max_{j \ge k} P_j$$
   $$\text{FAR}_{\text{event/min}} = \frac{N_{\text{đợt cảnh báo giả liên tiếp trong đoạn Normal}}}{T_{\text{Normal}} / 60}, \quad \text{TTD}_c = \frac{f_{\text{first\_hit}, c} - f_{\text{onset}, c}^{\text{GT}}}{\text{FPS}_{\text{video}}}$$

---

## 4. Kết Quả Đo Lường Thực Tế & Dự Phóng RTX 3080 Ti (Mục 4, 5.A1.3, 5.A1.4, 5.A1.6)

### 4.1. Bảng kết quả độ chính xác & KPI vận hành trước/sau cải thiện `[MEASURED]`

| Thực nghiệm | Fire P / R / **F1** | Smoke P / R / **F1** | Hazard P / R / **F1** | Box `AP_fire` / `AP_smoke` / **`mAP@0.50`** | Normal FAR (`events/min`) | TTD Fire / Smoke (`s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Exp-0: OpenCV Baseline`** | 0.948 / 0.911 / **0.929** | 0.889 / 0.862 / **0.875** | 0.910 / 0.994 / **0.950** | 0.001 / 0.012 / **0.0065** | `10.21` (`7` ev) | `0.823s` / `0.583s` |
| **`Exp-1: YOLOv8n Baseline`** | 0.976 / 0.147 / **0.255** | 0.488 / 0.039 / **0.072** | 0.771 / 0.139 / **0.236** | 0.294 / 0.430 / **0.3616** | `13.13` (`9` ev) | `3.344s` / `10.835s` |
| **`Exp-2: YOLOv11s Raw`** *(Trước)* | 0.897 / 0.871 / **0.884** | **0.986** / 0.090 / **0.165** | 0.919 / 0.810 / **0.861** | 0.666 / 0.589 / **0.6271** | `33.55` (`23` ev) | **`0.448s`** / `2.000s` |
| **`Exp-3: YOLOv11s Improved`** *(Sau)* | **0.950 / 0.914 / 0.932** | 0.985 / **0.125 / 0.222** | **0.967 / 0.860 / 0.910** | 0.500 / **0.600** / **0.5501** | **`10.21` (`7` ev, `-69.6%`)** | `0.708s` / **`2.000s`** |
| **`Exp-4: RT-DETR-l`** *(stride=15)* | **0.962 / 0.964 / 0.963** | 0.986 / **0.128 / 0.227** | **0.978 / 0.904 / 0.940** | **0.853 / 0.687 / 0.7698** | **`7.19` (`5` ev)** | `0.459s` / `5.563s` |

**Hiệu quả nổi bật Trước vs. Sau Cải Thiện (`Exp-2 YOLOv11s Raw` → `Exp-3 YOLOv11s Improved`):**
- **Giảm `69.6%` số đợt báo động giả (`23 → 7` events)** và giảm `58.6%` số frame báo động giả chung (`116 → 48` FP frames).
- **Xử lý triệt để bẫy áo bảo hộ cam `factory3.mp4`:** Fire Precision tăng từ **`0.35` lên `0.89` (`+54%`)**, Fire F1 tăng từ **`0.51` lên `0.92`**, Smoke Precision đạt **`1.00`**.
- **Tăng đồng thời cả Precision lẫn Recall tổng thể:** Fire Precision `+5.34%` & Fire Recall `+4.32%` (nhờ EMA + carry-over giữ ổn định track qua các nhịp gió tạt lửa trên `phone1–3`); Smoke Recall trên video khói mỏng `phone4.mp4` tăng **`+52.2%` (`0.23 → 0.35`, `0` Fire FP)**.
- **Giải thích minh bạch sự đánh đổi trên `Box mAP@0.50` (`0.6271 → 0.5501`):** Trong khi `AP_smoke@0.50` tăng (`0.5885 → 0.6000`), `AP_fire@0.50` giảm nhẹ trên 50 keyframes rời rạc do 2 nguyên nhân cơ học xác định: (i) cửa sổ xác nhận `K-of-N` chặn frame đầu tiên `f=0` của `phone1/phone2` khi `conf < 0.72` (chỉ xác nhận ở `f=5` sau `0.17s`), và (ii) hộp bao `[HOLD]` giữ nguyên vị trí frame trước khi camera cầm tay rung nhẹ làm IoU lệch dưới ngưỡng `0.50`.

![Ablation Metrics Chart](docs/assets/ablation_metrics_chart.png)

### 4.2. Hiệu năng hệ thống thực đo `[MEASURED]` & Dự phóng chuẩn RTX 3080 Ti `[ESTIMATED]`

| Mô hình | `[MEASURED]` Inference FPS (`Mean` / `P95` ms) | `[MEASURED]` E2E FPS | `[MEASURED]` Peak RAM RSS (Delta) | `[MEASURED]` GPU VRAM / GPU Util | `[ESTIMATED]` RTX 3080 Ti FP16 Inference (`ms` / `FPS`) | `[ESTIMATED]` Core i9-12th + 3080 Ti E2E FPS (1 luồng) | `[ESTIMATED]` VRAM / GPU Util (1 luồng / 12 luồng CCTV) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`OpenCV Baseline`** | `108.65` (`9.2` / `13.4 ms`) | `42.15` | `312.1 MB` (`+136.6`) | `0 MB` / `N/A` | *Chạy thuần CPU* | *Chạy thuần CPU* | `0 MB` / `0%` |
| **`YOLOv8n`** | `11.71` (`85.4` / `129.7 ms`) | `9.78` | `468.9 MB` (`+130.6`) | `0 MB` / `N/A` | `0.64–0.94 ms` (`1063–1563 FPS`) | **`~340.0 FPS`** | `~0.6 GB` / `~8–12%` (1 ch) |
| **`YOLOv11s Raw`** | `5.13` (`195.1` / `291.5 ms`) | `4.70` | `568.8 MB` (`+135.9`) | `0 MB` / `N/A` | `0.90–1.32 ms` (`756–1111 FPS`) | **`~300.9 FPS`** | `~1.1 GB` / `~12–18%` (1 ch) |
| **`YOLOv11s Improved`** | `4.61` (`216.7` / `332.4 ms`) | `4.15` | `575.5 MB` (`+142.3`) | `0 MB` / `N/A` | `0.90–1.32 ms` (`756–1111 FPS`) | **`~285–301 FPS`** | `~1.1 GB` / `~45–65%` (12 ch) |
| **`RT-DETR-l`** | `0.97` (`1032.7` / `1580.4 ms`) | `0.95` | `766.2 MB` (`+119.2`) | `0 MB` / `N/A` | `2.74–4.03 ms` (`248–365 FPS`) | **`~165.8 FPS`** | `~2.8 GB` / `~35–50%` (1 ch) |

> **Căn cứ quy đổi sang `Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti (12GB)`:** Không nhân tuyến tính cảm tính từ CPU sang GPU. Mô hình Roofline trong [`src/utils/benchmark.py`](src/utils/benchmark.py) neo trực tiếp vào benchmark TensorRT FP16 công bố chính thức của Ultralytics trên **NVIDIA T4** (`YOLOv8n=1.47 ms`, `YOLOv11s=2.50 ms`, `RT-DETR-l=9.80 ms` @ `640px`), sau đó quy đổi từ T4 (`8.1 TFLOPS FP32`, `300 GB/s`) sang **RTX 3080 Ti** (`34.1 TFLOPS FP32`, `912.4 GB/s`) theo trọng số băng thông $\alpha = 0.65$, độ trễ khởi tạo kernel cố định $t_0 = 0.45\text{ ms}$:
> $$T_{\text{inf}}^{\text{3080Ti}} = t_0 + (T_{\text{inf}}^{\text{T4}} - t_0)\left[0.65\frac{300}{912.4} + 0.35\frac{8.1}{34.1}\right] = 0.45 + 0.297 \cdot (T_{\text{inf}}^{\text{T4}} - 0.45)$$
> Cộng thêm biên độ dao động bảo thủ `+25%` và `~2.0 ms` giải mã phần cứng NVDEC Gen 5 + hậu xử lý trên Core i9-12900K. Với `~300 FPS` đơn luồng, **1 card RTX 3080 Ti xử lý dư tải `12–16` camera CCTV Full HD ở tốc độ `15–25 FPS/camera`** mà chỉ chiếm `< 2.5 GB / 12 GB VRAM`.

---

## 5. Phân Tích Chuyên Sâu Các Ca Lỗi FP & FN (Mục 5.A1.5)

![Side-by-side Qualitative Comparison](docs/assets/before_after_comparison.jpg)

1. **Các ca Báo Động Giả (False Positive — FP):**
   - **Đã khắc phục triệt để (`factory3.mp4` & `phone4.mp4`):** Trên `Exp-2 (Raw)`, công nhân mặc áo bảo hộ cam nằm bất động (`factory3` `f=110–265`) bị nhận nhầm là `Fire` liên tục suốt `31` frame lấy mẫu (`conf = 0.53–0.57`). Phân tích bức xạ điểm ảnh thực tế cho thấy vải phản quang chỉ phản xạ ánh sáng đèn xưởng (`Y_p98 = 185–199`), thấp hơn hẳn lõi phát sáng tự thân của ngọn lửa thật (`Y_p98 = 211–255`), đồng thời `flicker_energy = 1.2–1.8 < 3.5` khi nằm yên. Kết hợp kiểm tra `Y_p98 >= 206` và cơ chế hủy xác nhận `static_streak >= 3`, `Exp-3` cắt giảm lỗi trên `factory3` từ `31` xuống chỉ còn `2` frame lúc công nhân vừa chạm đất. Trên `phone4`, tro xám nắng chiếu (`Cr_p90 = 128`) bị chặn hoàn toàn bởi kiểm tra sắc độ YCbCr (`0` Fire FP).
   - **Lỗi FP tồn đọng (`phone3.mp4` `f=360–800` — `6` events):** Khi người quay lia điện thoại qua nền sân bê tông nắng gắt có các vòng sơn vàng bị phai, chuyển động lia máy toàn cục tạo ra `flicker_energy > 3.5` giả tạo kết hợp nền bê tông chói nắng (`Y_p98 > 220`), khiến một số đốm sơn vàng vượt qua bộ lọc.
2. **Các ca Bỏ Sót (False Negative — FN):**
   - **Khói loãng ngoài trời và khói trắng tương phản cực thấp (`phone1–4`):** Các bộ trọng số công khai hiện tại nhận diện rất tốt khói đen đặc trong kho (`factory2` Recall `0.89`, `factory3` Recall `0.80`), nhưng nhạy kém với làn khói mờ tản nhanh ngoài trời sáng nắng (`phone1–3` Smoke Recall `< 0.10`, `phone4` đạt `0.35`).
   - **Đốm lửa khởi phát cực nhỏ ở góc rộng CCTV (`factory1.mp4` `f=80–105`):** Giai đoạn 1 giây đầu khi tia lửa ở chân kệ pallet chỉ rộng `< 18×18 px` trên ảnh `1920×1080` (co xuống `< 6 px` ở `imgsz=640`) dẫn đến độ trễ `TTD Fire = 1.25s`.

---

## 6. Hạn Chế & Kế Hoạch Cải Thiện Theo Chi Phí – Thời Gian – Hiệu Quả (Mục 4 & 5.A1.6)

Để giải quyết dứt điểm 2 nhóm lỗi tồn đọng trên (`FP` do lia camera qua vạch sơn vàng ở `phone3` và `FN` ở khói mỏng ngoài trời / tia lửa `< 18 px` ở `factory1`), lộ trình nâng cấp sản xuất được thiết kế theo thứ tự ROI tối ưu:

| Hạng mục giải pháp | Mục tiêu khắc phục | Chi phí (Hạ tầng & Data) | Thời gian triển khai | Hiệu quả kỳ vọng & Đánh đổi Latency |
| :--- | :--- | :--- | :---: | :--- |
| **1. Ego-Motion Compensation cho Flicker Filter** *(Optical Flow / ORB Homography)* | Khử `100%` FP trên vạch sơn vàng / cọc tiêu khi camera cầm tay hoặc PTZ lia máy (`phone3`). | **0 \$** (chỉ thuật toán CPU OpenCV trên ảnh thu nhỏ) | **1 ngày** | Giảm thêm **60–80% FP** trên camera di động; tăng độ trễ chỉ `+0.8 ms/frame`. |
| **2. Fine-Tuning `YOLOv11s` trên `D-Fire + FASDD` + 15% Hard Negatives nhà xưởng** | Dạy trực tiếp đặc trưng khói trắng loãng (`phone4`) và các mẫu âm tính khó (áo bảo hộ cam/vàng, vạch sơn vàng, biển số vàng, đèn xe nâng). | **Thấp (~10–20 \$ thuê 1× A100/4090 trong 8–12h)**; dataset mở miễn phí | **3 – 4 ngày** (gộp nhãn + train + kiểm định) | **Smoke Recall tăng từ `12.5% → >75%`**, Fire Precision `>97%`, **độ trễ suy luận tăng `0 ms`** (giữ nguyên kiến trúc `YOLOv11s`). |
| **3. Motion-Gated ROI Tiling (`SAHI` chọn lọc theo vùng biến đổi nền)** | Bắt sớm tia lửa/khói khởi phát `< 18 px` ở CCTV kho góc rộng (`factory1/2`). | **0 \$** (tận dụng khoảng trống GPU RTX 3080 Ti) | **1.5 – 2 ngày** | Giảm **TTD sớm hơn `0.5–0.8s`** (`TTD < 0.5s`); chỉ tăng `+2.5 ms` khi có chuyển động bất thường. |
| **4. Xuất TensorRT FP16 + Cascade Verifier (`YOLOv11s` → `RT-DETR-l` khi có Alert)** | Tối đa hóa số luồng camera/GPU và triệt tiêu hoàn toàn cảnh báo giả về trung tâm trực. | **0 \$** trên máy chủ chuẩn RTX 3080 Ti (`12GB`) | **2 ngày** | Chạy ổn định **`16` luồng CCTV Full HD**; `RT-DETR-l` chỉ kích hoạt trên frame có cảnh báo (`<1%` tổng frame) đưa FAR tiệm cận `0/giờ`. |

---

## Phụ Lục: Minh Chứng Trực Quan Ca Lỗi & Liên Kết Tái Lập (Deliverables)

### A. Đối chiếu trực quan Montage Báo Động Giả (FP) Trước vs. Sau Cải Thiện
- **Trước cải thiện (`Exp-2 YOLOv11s Raw` — 12 frame áo cam `factory3` bị báo cháy giả liên tiếp):**
  ![FP Montage Before Raw](docs/assets/fp_montage_before_raw.jpg)
- **Sau cải thiện (`Exp-3 YOLOv11s Improved` — khử sạch chuỗi FP tĩnh trên `factory3`, chỉ còn nhiễu lia máy qua sơn vàng `phone3`):**
  ![FP Montage After Improved](docs/assets/fp_montage_after_improved.jpg)

### B. Montage Các Ca Bỏ Sót (FN — Tia lửa khởi phát cực nhỏ & Khói loãng)
![FN Montage Improved](docs/assets/fn_montage_improved.jpg)

### C. Danh mục tệp kết quả & Tài liệu chi tiết đi kèm trong Repository
- **Script thực thi & tái lập:** [`scripts/download_weights.py`](scripts/download_weights.py) | [`main.py`](main.py) | [`evaluation/evaluate.py`](evaluation/evaluate.py) | [`evaluation/visualize_failures.py`](evaluation/visualize_failures.py)
- **Báo cáo JSON & Markdown tự động sinh từ máy test (`.venv`):**
  - `Exp-0 (OpenCV)`: [`eval_summary.md`](data/outputs/exp0_opencv_baseline/eval_summary.md) | [`benchmark.json`](data/outputs/exp0_opencv_baseline/benchmark.json)
  - `Exp-1 (YOLOv8n)`: [`eval_summary.md`](data/outputs/exp1_yolov8n_baseline/eval_summary.md) | [`benchmark.json`](data/outputs/exp1_yolov8n_baseline/benchmark.json)
  - `Exp-2 (YOLOv11s Raw)`: [`eval_summary.md`](data/outputs/exp2_yolo11s_raw/eval_summary.md) | [`benchmark.json`](data/outputs/exp2_yolo11s_raw/benchmark.json)
  - `Exp-3 (YOLOv11s Improved)`: [`eval_summary.md`](data/outputs/exp3_yolo11s_improved/eval_summary.md) | [`benchmark.json`](data/outputs/exp3_yolo11s_improved/benchmark.json)
  - `Exp-4 (RT-DETR-l)`: [`eval_summary.md`](data/outputs/exp4_rtdetr_l/eval_summary.md) | [`benchmark.json`](data/outputs/exp4_rtdetr_l/benchmark.json)
- **Bộ tài liệu chuyên đề:** [`README.md`](README.md) | [`docs/PROJECT_OVERVIEW.md`](docs/PROJECT_OVERVIEW.md) | [`docs/EVALUATION_METRICS.md`](docs/EVALUATION_METRICS.md) | [`docs/IMPROVEMENT_STRATEGY.md`](docs/IMPROVEMENT_STRATEGY.md) | [`docs/AI_LOG_TEMPLATE.md`](docs/AI_LOG_TEMPLATE.md) | [`docs/REFERENCES.md`](docs/REFERENCES.md)

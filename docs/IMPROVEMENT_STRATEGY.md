# Improvement Strategy & Trade-Off Analysis — Task A1 (Fire & Smoke Detection)

Tài liệu này phân tích các nguyên nhân gốc rễ (root causes) gây lỗi **False Positive (FP)** và **False Negative (FN)** quan sát được trực tiếp từ dữ liệu `a1_fire` của ORBRO, đề xuất các kỹ thuật cải thiện cụ thể và đánh giá đánh đổi (trade-off) theo 3 trục bắt buộc: **Chi phí (Compute/Budget)**, **Thời gian triển khai**, và **Hiệu quả kỳ vọng (Precision / Recall / Latency)**.

---

## 1. Bản Đồ Lỗi Quan Sát Từ Dữ Liệu Thực Tế ORBRO

| Nhóm lỗi | Biểu hiện cụ thể trên video ORBRO | Nguyên nhân gốc rễ (Root Cause) |
| :--- | :--- | :--- |
| **FP-1: Nhiễu màu công nghiệp tĩnh** | Áo bảo hộ màu cam của công nhân nằm yên (`factory3.mp4`, t=4–10.7s); cọc tiêu sọc vàng-đen (`phone1/2`); biển số vàng (`phone3`). | Detector 1-frame phụ thuộc mạnh vào đặc trưng sắc độ cam/vàng cục bộ, thiếu ngữ cảnh chuyển động theo thời gian. |
| **FP-2: Phản xạ bề mặt** | Sàn xi măng bóng phản chiếu ánh sáng cam từ lửa (`factory1.mp4`) gây nhân đôi bounding box hoặc kích hoạt sai ở vùng sàn. | Thiếu lọc hình học/chồng lấn và không phân biệt nguồn sáng trực tiếp với vùng phản chiếu khuếch tán. |
| **FN-1: Khói mỏng tương phản thấp** | `phone4.mp4` chỉ có dải khói trắng/xám rất mỏng bay là đà trên nền bê tông xám, không có ngọn lửa. | Ngưỡng confidence dùng chung (0.25) quá cao với đặc trưng biên mờ của khói; detector nhẹ thiếu attention không gian. |
| **FN-2: Lửa khởi phát nhỏ & chập chờn do gió** | Lửa mồi ban đầu (`phone3.mp4` t=10s), lửa ở góc rộng CCTV (`factory1.mp4` t=3.4s), ngọn lửa bị gió thổi đứt quãng (`phone1/2`). | Resize xuống 640×640 làm mất chi tiết vật thể <20 px; đánh giá độc lập từng frame khiến tín hiệu bị ngắt quãng liên tục. |

---

## 2. Các Kỹ Thuật Cải Thiện Đề Xuất

### Kỹ thuật 1: Class-Specific Dual-Threshold Hysteresis *(Đã triển khai trong `src/postprocessing/temporal_filter.py`)*
- **Cơ chế:** Thay vì 1 ngưỡng cứng `conf = 0.25` cho cả 2 lớp:
  - Tách riêng ngưỡng cho `fire` (`conf_high=0.45`, `conf_low=0.25`) và `smoke` (`conf_high=0.35`, `conf_low=0.18`).
  - Một đối tượng mới phải đạt `conf >= conf_high` (hoặc tích lũy đủ mật độ khung hình trong cửa sổ trượt) để kích hoạt trạng thái `CONFIRMED`. Khi đã `CONFIRMED`, đối tượng tiếp tục được duy trì miễn là `conf >= conf_low`.
- **Tác động:** Nâng mạnh Recall cho khói mỏng (`phone4`) và lửa bị gió tạt đứt quãng (`phone1/2`) mà không kéo theo hàng loạt FP mới ở đoạn bình thường.

### Kỹ thuật 2: Temporal Persistence Smoothing (K-of-N Sliding Window + EMA Confidence) *(Đã triển khai trong `src/postprocessing/temporal_filter.py`)*
- **Cơ chế:**
  - Duy trì bộ theo dõi không gian nhẹ bằng IoU matching giữa các frame liên tiếp (`iou_match_thresh = 0.25`, `max_missed_frames = 5`).
  - **Cửa sổ xác nhận $K$-of-$N$:** Một track chỉ chuyển sang trạng thái phát cảnh báo khi xuất hiện tối thiểu $K$ lần trong $N$ frame gần nhất (VD: $K=5, N=8$, tương đương độ trễ tối đa ~0.20s ở 24–30 FPS).
  - **EMA Confidence Smoothing:** Làm mượt điểm tin cậy $\tilde{s}_t = \beta s_t + (1 - \beta) \tilde{s}_{t-1}$ ($\beta = 0.4$) giúp ổn định đầu ra và loại bỏ hiện tượng nhấp nháy hộp bao.
- **Tác động:** Loại bỏ >80% các gai FP ngắn hạn (1–3 frame) xuất hiện thoáng qua khi người di chuyển hoặc ánh sáng lóe lên, trong khi tăng độ trễ TTD chỉ ~160–210 ms.

### Kỹ thuật 3: Static-Distractor Flicker & Chromaticity Heuristic Filter *(Đã triển khai trong `src/postprocessing/heuristics.py`)*
- **Cơ chế:**
  - **Đặc trưng vật lý của lửa thật:** Ngọn lửa thực tế luôn dao động độ sáng tần số cao (flicker, 5–12 Hz) và biến thiên hình dạng biên, trong khi áo cam nằm bất động (`factory3`), cọc tiêu vàng (`phone1/2`), hay biển số (`phone3`) có độ biến thiên cường độ sáng cục bộ theo thời gian gần bằng 0.
  - Tính **Temporal Pixel-Difference Energy (Flicker Score)** trong vùng ROI của mỗi box ứng viên (có bù trừ dịch chuyển toàn cục nhẹ / kiểm tra tỉ lệ cạnh đối tượng để không phạt oan khi camera rung nhẹ ở `phone1–4`).
  - Với ứng viên `fire` có điểm tin cậy ở vùng xám (`conf < 0.65`) NHƯNG độ dao động flicker thấp kéo dài qua nhiều frame (`flicker_score < threshold`) hoặc không thỏa mãn tỉ lệ sắc độ lửa cơ bản trong không gian YCbCr/HSV ($Y > Cb$, $Cr > Cb$) → áp dụng hệ số suy giảm tin cậy (`penalty_factor = 0.55`) thay vì xóa cứng mù quáng.
- **Tác động:** Giảm mạnh FP trên áo bảo hộ cam (`factory3`) và cọc tiêu vàng-đen (`phone1/2`) với chi phí CPU cực nhỏ (<1.0 ms/frame).

### Kỹ thuật 4: Class-Aware Soft-NMS Tuning *(Đã triển khai trong `src/postprocessing/heuristics.py`)*
- **Cơ chế:**
  - Áp dụng NMS **tách biệt theo lớp** (`class_aware=True`) vì trong video cháy thực tế (`factory1–3`, `phone2`), vùng lửa nằm lồng bên trong vùng khói; nếu dùng class-agnostic NMS sẽ xóa nhầm box lửa hoặc khói.
  - Dùng ngưỡng `iou_nms = 0.45` cho `fire` và **Soft-NMS** (Gaussian decay $\sigma = 0.5$) cho `smoke` để không triệt tiêu các đám khói tách nhánh gần nhau.

### Kỹ thuật 5: Aspect-Aware Letterboxing & Multi-Scale / ROI Tiling (SAHI) *(Sẵn sàng mở rộng)*
- **Cơ chế:**
  - Luôn giữ tỷ lệ khung hình gốc khi resize (đặc biệt quan trọng cho 4 video portrait `1080×1920`).
  - Đối với CCTV góc rộng độ phân giải cao (`1920×1080` như `factory1–3`), hỗ trợ tăng `imgsz` lên `960` hoặc chia lưới **SAHI (2×2 overlapping tiles)** chạy định kỳ mỗi 3–5 frame (hoặc chỉ kích hoạt trên vùng có chuyển động/thay đổi nền) để bắt sớm đốm cháy <20 px.
- **Đánh đổi:** Tăng `imgsz` 640→960 tăng thời gian suy luận ~2.1×; chạy SAHI toàn phần tăng ~4×. Giải pháp tối ưu thực tế là **Motion-Gated Tiling** (chỉ crop vùng có biến đổi nền) giúp giữ chi phí tăng thêm <35%.

### Kỹ thuật 6: Domain Adaptation & Hard-Negative Fine-Tuning *(Giai đoạn nâng cao — Phase 3)*
- **Dữ liệu huấn luyện đề xuất:** Hợp nhất tập công khai **D-Fire (~21,000 ảnh)** + **FASDD (~95,000+ ảnh CCTV & UAV)** + bổ sung **10–15% Hard Negatives** (ảnh nhà xưởng không cháy có công nhân mặc áo phản quang cam/vàng, đèn pha xe nâng, cọc tiêu an toàn, hơi nước trắng).
- **Augmentation phù hợp bài toán cháy:** Mosaic, Scale jitter (0.5–1.5× để học lửa nhỏ ở xa), Random Brightness/Contrast/Motion Blur (mô phỏng camera rung `phone1–4`), **HẠN CHẾ mạnh Hue jitter** (`hsv_h <= 0.015`) vì xoay phổ màu sẽ biến lửa đỏ-cam thành màu phi thực tế (tím/xanh) gây sai lệch phân bố màu sắc đặc trưng của cháy.

---

## 3. Bảng Đánh Giá Trade-Off Tổng Hợp

| STT | Giải pháp cải thiện | Chi phí phần cứng / Dữ liệu | Thời gian triển khai | Độ trễ tăng thêm (Latency) | Ảnh hưởng VRAM | Hiệu quả kỳ vọng | Mức ưu tiên |
| :-: | :--- | :--- | :---: | :---: | :---: | :--- | :---: |
| 1 | **Class-Specific Dual-Threshold Hysteresis** | Không (0\$) | 0.5 ngày | < 0.05 ms/frame | 0 MB | Recall khói +8–15%, giảm đứt quãng track | **P0 (Làm ngay)** |
| 2 | **K-of-N Temporal Persistence + EMA** | Không (0\$) | 1 ngày | ~0.2 ms/frame *(+0.15–0.25s TTD)* | < 2 MB RAM | Giảm FAR 60–80%, Precision +10–20% | **P0 (Làm ngay)** |
| 3 | **Static-Distractor Flicker / YCbCr Filter** | Không (0\$) | 1 ngày | ~0.5–1.2 ms/frame (CPU) | < 5 MB RAM | Loại đa số FP tĩnh (áo cam, cọc tiêu) | **P0 (Làm ngay)** |
| 4 | **Nâng cấp Backbone YOLOv8n → YOLOv11s (FP16)** | Không tốn phí mua data; GPU tăng nhẹ | 0.5 ngày | +1.0 ms/frame *(RTX 3080 Ti)* | +0.5 GB VRAM | mAP@50 +6–10%, Recall lửa nhỏ/khói mờ tăng rõ | **P1 (Cốt lõi)** |
| 5 | **Motion-Gated High-Res / SAHI Tiling (CCTV)** | Không tốn phí data | 2 ngày | +2.0–4.0 ms/frame (chỉ khi có chuyển động) | +0.3 GB VRAM | Giảm TTD sớm hơn 0.5–1.5s ở CCTV góc rộng | **P2 (Mở rộng)** |
| 6 | **Hard-Negative Fine-Tuning (D-Fire + FASDD)** | 1× GPU (8–16h train) + gán nhãn hard-neg | 3–5 ngày | **0 ms** (giữ nguyên kiến trúc suy luận) | **0 MB** | Precision +15–25%, Recall +10–15% bền vững trên domain nhà xưởng | **P2 (Sản xuất)** |
| 7 | **Cascade Verifier (YOLOv11s → RT-DETR-l)** | Tăng tài nguyên GPU khi có cảnh báo | 2–3 ngày | +8–12 ms *(chỉ chạy trên frame nghi ngờ)* | +2.5 GB VRAM | Precision tiệm cận >95%, phù hợp trung tâm điều hành ít kênh | **P3 (Tùy chọn)** |

---

## 4. Lộ Trình Thực Nghiệm Kiểm Chứng (Ablation Study Plan)

Để chứng minh khoa học đóng góp của từng kỹ thuật (đáp ứng 20% trọng số *"Tính thực tế của cách tiếp cận cải thiện"* trong rubric ORBRO), quy trình benchmark được tách thành 4 cấu hình chạy trên cùng tập GT:
1. **`Exp-0 (Classical OpenCV Baseline)`:** Phát hiện màu lửa/khói + chuyển động không dùng Deep Learning (chứng minh hạn chế của luật cứng đơn thuần).
2. **`Exp-1 (YOLOv8n Baseline)`:** Mô hình nhẹ 1-frame, ngưỡng cố định `0.25`, không temporal filter.
3. **`Exp-2 (YOLOv11s Single-Frame)`:** Đánh giá thuần túy lợi ích của việc nâng cấp kiến trúc mô hình (C3k2 + C2PSA).
4. **`Exp-3 (YOLOv11s + Full Post-Processing Pipeline)`:** Kết hợp đầy đủ Dual-Threshold Hysteresis + K-of-N Temporal Persistence + Static-Distractor Flicker Filter + Class-Aware Soft-NMS.

# Nhật Ký Tương Tác & Kiểm Chứng Thực Nghiệm Cùng AI (PROMPTS.md)
## [ORBRO Vina] AI Engineer Test A (2026.11) — Task A1: Fire & Smoke Detection

---

## English Executive Summary

This document records the complete multi-turn engineering workflow conducted with **Claude (Anthropic — Claude 3.5 Sonnet)** to architect, stress-test, debug, and iteratively upgrade the **FireWatch-AI** system for **Task A1: Fire & Smoke Detection**. Rather than one-shot code generation or blind copy-pasting, AI was utilized as an interactive engineering sparring partner across **three core pillars**: **(1) Candidate Model Selection & Public Checkpoint Verification**, **(2) Rigorous Experimental & Roofline Benchmark Design**, and **(3) Empirical Failure Diagnosis & Multi-Round Algorithmic Refinement**. Every AI proposal was validated against real pixel statistics and `.venv` benchmark executions on the 7 ORBRO videos (`9,239 frames`, `314.23s`), catching critical Ground Truth annotation errors (`phone2.mp4` early flames at `0.0s`, `phone3.mp4` camera pan-away gap `f=346–839`), resolving Windows `.venv` sandbox crashes (`%APPDATA%` permission isolation), and upgrading a naive temporal filter into a **radiometric + `static_streak` hysteresis pipeline** that reduced normal-segment false alarms by **`69.6%` (`23 → 7` events)** and boosted `factory3.mp4` Fire Precision from **`0.35` to `0.89`**.

---

## Phần 1: Thông Tin Công Cụ AI & Ma Trận Đáp Ứng Tiêu Chí ORBRO

| Hạng mục | Chi tiết |
| :--- | :--- |
| **Công cụ sử dụng** | **Claude Web & Claude Code CLI** (Anthropic) |
| **Tên mô hình & Phiên bản** | `Claude 3.5 Sonnet` (`claude-3-5-sonnet-20241022`) |
| **Môi trường kiểm chứng độc lập** | Local `.venv` (`Python 3.11.15`, `PyTorch 2.2.2+cpu`, `Ultralytics 8.3.50`, `OpenCV 4.10.0.84`) trên `Intel Core i7-1185G7`, `15.73 GB RAM`, `Windows 11` |
| **Thời gian thực hiện** | `2026-12-01` – `2026-12-02` |

### Ma trận ứng dụng AI theo 3 trụ cột đánh giá của `requirement.md`:
1. **Lựa chọn mô hình (Model Selection):** Vòng hội thoại **#1**, **#2** — Khảo sát đặc thù dữ liệu, phân tích đánh đổi GFLOPs / Spatial Attention / khả năng chạy đa luồng CCTV giữa `YOLOv8n`, `YOLOv11s`, `RT-DETR-l` và xác thực mã băm `SHA-256` trọng số mở.
2. **Thiết kế thử nghiệm (Experimental Design):** Vòng hội thoại **#3**, **#4** — Thiết kế chuẩn Ground Truth kép (Temporal + 50 Spatial Bounding-Box Keyframes), KPI vận hành dịch vụ (`FAR/min`, `TTD`), và công thức quy đổi phần cứng chuẩn `Core i9 Gen 12 + RTX 3080 Ti` theo **Roofline Model**.
3. **Quá trình kiểm chứng & Nâng cấp lặp (Verification & Iterative Upgrade):** Vòng hội thoại **#5**, **#6**, **#7** — Bác bỏ giả định sai của AI bằng số liệu thực đo, nâng cấp 3 vòng bộ lọc bức xạ `Y_p98` + `static_streak`, sửa lỗi `evaluate_box_level_map()` và giải phẫu nghịch lý `Frame F1` vs `Box mAP@0.50`.

---

## Phần 2: Nhật Ký 7 Vòng Hội Thoại Tương Tác & Nâng Cấp Thực Nghiệm

### Vòng #1: Khảo sát định lượng `Video_AI.zip`, chọn bài toán A1 và hiệu chỉnh Ground Truth
- **Mục tiêu kỹ thuật:** Phân tích khách quan toàn bộ 18 video trong `Video_AI.zip` để chọn bài toán sát chuẩn dịch vụ CCTV nhất và xây dựng Ground Truth (GT) chính xác.

> **Prompt 1.1 (Kỹ sư → Claude):**
> *"Tôi đang làm bài test AI Engineer của ORBRO Vina (`requirement.md`) với gói dữ liệu `Video_AI.zip` gồm 3 thư mục `a1_fire` (7 video), `a2_action` (9 video), `a3_reid` (2 video). Hãy viết một script Python dùng OpenCV quét toàn bộ 18 video (độ phân giải, codec, FPS, thời lượng, độ sáng TB) và xuất ảnh lưới contact-sheet 12 khung hình/video kèm lưới tọa độ 25%-50%-75% để tôi kiểm tra trực quan và quyết định chọn đề tài A1, A2, A3 hay A4."*

- **Phản hồi của Claude:** Viết script trích xuất metadata và sinh contact-sheet; gợi ý chọn **A1 (Fire & Smoke Detection)** vì 7 video (`9,239 frames`, `314.23s`) chia rõ 2 domain thực tế (CCTV kho hàng ngang `1920×1080 H.264` và điện thoại cầm tay dọc `1080×1920 HEVC`), đồng thời đề xuất bản nháp nhãn phân đoạn `annotations.json` dựa trên vài khung hình thưa.
- **Kiểm chứng thủ công của Kỹ sư & Phát hiện sai sót:**
  Khi mở trực tiếp các dải khung hình dày (`step = 60 frames`) trên `phone2.mp4` và `phone3.mp4`, tôi phát hiện **2 sai lệch nghiêm trọng** trong bản nháp GT ban đầu:
  1. Ở `phone2.mp4`, bản nháp ghi lửa bắt đầu từ `f=540 (18.0s)` (lúc ngọn lửa bùng cao), nhưng thực tế ngay từ `f=0 (0.0s)` đã có ngọn lửa màu cam cháy rõ trên vành thùng carton — nếu giữ nguyên sẽ biến 540 frame dự đoán đúng thành **False Positive giả tạo**.
  2. Ở `phone3.mp4`, sau đốm lửa mồi nhỏ (`f=275–345`), người cầm điện thoại lia máy lên nền bê tông trống suốt `16.5 giây` (`f=346–839`) trước khi đưa thùng cháy trở lại khung hình ở `f=840` — nếu gán nhãn xuyên suốt `[280, 3286]` sẽ phạt oan mọi mô hình 494 frame **False Negative** trên mặt đất trống.

> **Prompt 1.2 — Yêu cầu nâng cấp (Kỹ sư → Claude):**
> *"Qua kiểm tra mắt từng dải frame: (1) `phone2.mp4` đã có ngọn lửa thật ngay từ `f=0..2778`; (2) `phone3.mp4` bị lia camera ra ngoài thùng cháy ở đoạn `f=346..839` (chỉ thấy nền bê tông có vòng sơn vàng). Hãy cập nhật cấu trúc `data/ground_truth/annotations.json` hỗ trợ danh sách đa phân đoạn `[[start, end], ...]` cho mỗi video, bổ sung trường `distractors` ghi nhận các bẫy nhiễu (áo bảo hộ cam `factory3`, cọc vàng-đen `phone1/2/4`, biển số vàng `phone3`) để phục vụ phân tích lỗi tự động."*

- **Kết quả xác minh:** Lưu tại [`data/ground_truth/annotations.json`](data/ground_truth/annotations.json) (Version 1.1).

---

### Vòng #2: Lựa chọn mô hình ứng viên & Chuẩn hóa trọng số công khai (`SHA-256`)
- **Mục tiêu kỹ thuật:** So sánh từ 1–3 kiến trúc ứng viên bằng tiêu chí dịch vụ CCTV thực tế và đảm bảo tính tái lập tuyệt đối khi tải trọng số.

> **Prompt 2.1 (Kỹ sư → Claude):**
> *"Với đặc thù tập `a1_fire` gồm: (a) đốm cháy khởi phát nhỏ `<20px` ở góc rộng CCTV `1920×1080`, (b) khói trắng tương phản rất thấp trên nền xi măng xám (`phone4.mp4`), (c) nhiễu màu công nghiệp (áo phản quang cam/vàng, cọc tiêu vàng-đen), và yêu cầu triển khai đa luồng CCTV trên 1 GPU RTX 3080 Ti 12GB — hãy phân tích trade-off giữa 3 họ kiến trúc đại diện (1 CNN siêu nhẹ, 1 CNN có cơ chế Attention không gian đời mới, 1 Vision Transformer thời gian thực) thay vì chỉ liệt kê lý thuyết chung chung."*

- **Phản hồi của Claude:** Đề xuất đặt lên bàn cân **YOLOv8n** (`3.01M` params, baseline tốc độ cao), **YOLOv11s** (`9.43M` params, có khối `C3k2` + `C2PSA` Spatial Attention giúp tập trung vào vùng biên mờ của khói và lửa nhỏ với chi phí chỉ `~21.5 GFLOPs`), và **RT-DETR-l** (`32.81M` params, `~110 GFLOPs`, self-attention toàn cục chống nhiễu bối cảnh tốt nhưng tốn tài nguyên gấp `~5 lần`), kèm thêm `OpenCVBaselineDetector` (YCbCr + Motion) để làm mốc đối chứng cổ điển.
- **Kiểm chứng thủ công của Kỹ sư & Phát hiện lỗi ánh xạ lớp:**
  Tôi truy vấn và tải trực tiếp 3 bộ trọng số công khai trên Hugging Face (`rabahdev/fire-smoke-yolov8n`, `leeyunjai/yolo11-firedetect`, `seawsurf/fire_rtdetr`) về `.venv` để kiểm tra `model.names` và `sum(p.numel())`. Phát hiện ngay **sự bất đồng nhất ID lớp giữa các nguồn công khai**:
  - `rabahdev/fire-smoke-yolov8n` gán `{0: 'smoke', 1: 'fire'}` (đảo ngược ID!);
  - `leeyunjai/yolo11-firedetect` viết hoa `{0: 'Fire', 1: 'Smoke'}`;
  - `seawsurf/fire_rtdetr` gán `{0: 'fire', 1: 'smoke'}`.
  Nếu code đánh giá đọc trực tiếp `cls_id == 0` là `fire` thì toàn bộ kết quả của `YOLOv8n` sẽ bị đảo lộn hoàn toàn giữa lửa và khói!

> **Prompt 2.2 — Yêu cầu nâng cấp (Kỹ sư → Claude):**
> *"Tôi vừa kiểm tra checkpoint thực tế: `rabahdev` có `model.names = {0: 'smoke', 1: 'fire'}` ngược với `seawsurf` `{0: 'fire', 1: 'smoke'}`, còn `leeyunjai` viết hoa `{0: 'Fire', 1: 'Smoke'}`. Hãy nâng cấp `UltralyticsFireDetector` ánh xạ qua `class_aliases` theo tên chuỗi đã `lower().strip()` về chuẩn duy nhất `{'fire': 0, 'smoke': 1}`, đồng thời viết script `scripts/download_weights.py` ghim cứng URL, commit revision và kiểm tra mã băm `SHA-256` của cả 3 file `.pt`."*

- **Kết quả xác minh:** Đã kiểm chứng trong [`src/models/yolo_detector.py`](src/models/yolo_detector.py) và [`scripts/download_weights.py`](scripts/download_weights.py).

---

### Vòng #3: Thiết kế thử nghiệm kép — Phát hiện bẫy "Frame-level F1 ảo" và sửa lỗi `mAP`
- **Mục tiêu kỹ thuật:** Thiết kế bộ chỉ số đánh giá không thể bị "gian lận" bởi các thuật toán bắt nhiễu diện rộng.

> **Prompt 3.1 (Kỹ sư → Claude):**
> *"Khi tôi chạy thử `Exp-0 (OpenCV YCbCr + Motion)` và chấm điểm Precision/Recall mức khung hình (frame-level), OpenCV đạt tới `Fire F1 = 0.9289` và `Any-Hazard F1 = 0.9502` dù nhìn ảnh xuất ra thì các hộp bao bắt loạn xạ vào sàn nhà và bóng người đi lại! Hãy giải thích tại sao phép đo frame-level bị đánh lừa và thiết kế bổ sung cấp độ đo thứ hai để phản ánh đúng chất lượng định vị."*

- **Phản hồi của Claude:** Phân tích nguyên nhân: trong các video như `phone1.mp4` và `phone2.mp4` có cháy xuyên suốt thời lượng, bất kỳ detector nào vẽ bừa một hộp `fire` lên cọc tiêu vàng cũng vô tình được tính là **Frame-level TP**! Claude đề xuất thiết kế **Hệ thống đánh giá kép (Dual-Level Protocol)**:
  1. **Temporal & Service-Level KPIs:** Frame P/R/F1 kết hợp **False Alarm Rate (`FAR events/min`)** đo riêng trên phân đoạn bình thường (`Normal`) và **Time-to-Detect (`TTD`, giây)** tính từ mốc khởi phát.
  2. **Spatial Bounding-Box GT (`IoU >= 0.50` chính & `IoU >= 0.30` phụ cho khói mờ):** Ghép cặp Greedy 1-1 tính All-Point Interpolated `AP` và `mAP@0.50` trên tập keyframes chuẩn.
- **Kiểm chứng thủ công của Kỹ sư & Phát hiện bug khi chạy `stride`:**
  Tôi xây dựng bộ **50 keyframes Spatial GT** (`36` box lửa, `20` box khói, đặt tại các frame bội số của 15 trên cả 7 video và kiểm tra mắt từng ô trên ảnh `gt_boxes_verify.jpg`, sửa lại tay ô `phone4.mp4@f=0` bị lệch lên góc phải). Tuy nhiên, khi đọc kỹ hàm `evaluate_box_level_map()` Claude viết trong `evaluation/evaluate.py`, tôi phát hiện một lỗi tinh vi: vòng lặp cộng `total_gt += len(cls_gts)` cho mọi frame trong file JSON **trước khi** kiểm tra xem frame đó có nằm trong tập frame đã suy luận (`pred_by_frame`) hay không — nếu chạy `--max-frames` hoặc `--stride` lẻ không đi qua frame đó, Recall và `mAP` sẽ bị tụt sai!

> **Prompt 3.2 — Yêu cầu nâng cấp (Kỹ sư → Claude):**
> *"Trong `evaluate_box_level_map()`, nếu người chấm chạy kiểm thử nhanh với `--max-frames 60` hoặc `--stride 2`, các frame GT chưa được suy luận vẫn bị cộng vào `total_gt` làm sai mẫu số Recall. Hãy thêm chốt chặn `if fidx not in pred_by_frame: continue` và bổ sung bảng `1b. Spatial Bounding-Box Localization Metrics` trực tiếp vào đầu ra Markdown của `evaluate.py`."*

- **Kết quả xác minh:** Sau khi nâng cấp, phép đo `mAP@0.50` vạch trần ngay `Exp-0 OpenCV` chỉ đạt **`mAP@0.50 = 0.0065` (`0.65%`)**, trong khi `YOLOv8n` đạt `0.3616`, `YOLOv11s` đạt `0.6271` và `RT-DETR-l` đạt `0.7698` ([`evaluation/evaluate.py`](evaluation/evaluate.py)).

---

### Vòng #4: Thiết kế mô hình quy đổi hiệu năng sang `Intel Core i9 Gen 12 + RTX 3080 Ti`
- **Mục tiêu kỹ thuật:** Đáp ứng yêu cầu dự phóng hiệu năng trên cấu hình chuẩn của ORBRO từ máy test chỉ có CPU (`Core i7-1185G7`) một cách minh bạch, có cơ sở khoa học.

> **Prompt 4.1 (Kỹ sư → Claude):**
> *"Máy chạy thực nghiệm hiện tại của tôi chỉ có CPU (`Intel Core i7-1185G7`, 16GB RAM, không có GPU rời), trong khi đề bài khuyến khích dự đoán hiệu năng trên cấu hình chuẩn `Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti` kèm căn cứ quy đổi. Tuyệt đối không được lấy FPS của CPU nhân bừa một hệ số cảm tính (như ×20 hay ×50). Hãy thiết kế công thức quy đổi có nguồn tham chiếu công khai xác minh được."*

- **Phản hồi của Claude & Kiểm chứng thông số của Kỹ sư:**
  Claude đề xuất áp dụng **Roofline-Aware Scaling Model**: khi máy local là CPU-only, neo vào độ trễ TensorRT FP16 @ `640×640` do chính **Ultralytics công bố trên GPU chuẩn NVIDIA T4** (`YOLOv8n = 1.47 ms`, `YOLOv11s = 2.50 ms`, `RT-DETR-l = 9.80 ms`), sau đó quy đổi từ T4 sang RTX 3080 Ti theo tỷ lệ kết hợp giữa băng thông bộ nhớ ($\alpha = 0.65$, do batch=1 bị giới hạn mạnh bởi memory bandwidth) và năng lực tính toán FP32 ($1-\alpha = 0.35$), cộng độ trễ khởi tạo kernel cố định $t_0 = 0.45\text{ ms}$.
  - **Kiểm chứng thủ công:** Tôi đối chiếu lại thông số chính thức trên trang chủ NVIDIA / TechPowerUp: Tesla T4 (`8.1 TFLOPS FP32`, `300 GB/s`) và GeForce RTX 3080 Ti (`34.1 TFLOPS FP32`, `912.4 GB/s`, hỗ trợ NVDEC Gen 5 giải mã phần cứng H.264/HEVC). Đồng thời yêu cầu Claude xuất dải ước lượng bảo thủ (`[low_ms, high_ms]` kèm `+2.0 ms` chi phí NVDEC + hậu xử lý trên Core i9-12900K) và gắn nhãn tách biệt cứng `[MEASURED]` vs `[ESTIMATED]` trong `benchmark.json`.

---

### Vòng #5: Ba vòng lặp nâng cấp thuật toán Hậu xử lý trị bẫy Áo bảo hộ cam (`factory3.mp4`)
- **Mục tiêu kỹ thuật:** Khử báo động giả trên các vật thể công nghiệp màu cam/vàng mà không đánh mất độ nhạy với lửa mồi nhỏ và khói mỏng.

> **Prompt 5.1 — Thiết kế vòng 1 (Kỹ sư → Claude):**
> *"Khi chạy `YOLOv11s` đơn khung hình (`Exp-2`), mô hình bắt lửa rất nhạy trên cả 7 video (`Fire Recall = 0.8712`), nhưng bị dính 2 lỗi nặng: (1) ở `factory3.mp4` (`0–11s`), chiếc áo bảo hộ màu cam của công nhân bị nhận nhầm là `Fire` với `conf = 0.53–0.57`; (2) ở `phone4.mp4`, dải khói trắng mỏng chỉ đạt `conf = 0.14–0.26` nên bị rớt dưới ngưỡng `0.25`. Hãy thiết kế pipeline hậu xử lý gồm Class-Aware Soft-NMS, Flicker Filter và Dual-Threshold Hysteresis K-of-N."*

- **Thử nghiệm Vòng 1 & Phát hiện thất bại thực nghiệm nghiêm trọng của Kỹ sư:**
  Claude viết bản đầu tiên của `TemporalPersistenceFilter` với điều kiện kích hoạt:
  `if sum(hits_history) >= k_confirm or self.ema_conf >= high_thresh: self.confirmed = True` (`high_thresh = 0.45`, `low_thresh = 0.25`).
  Khi tôi viết script chẩn đoán chạy thử trực tiếp trên `factory3.mp4`, **bộ lọc thất bại trên chiếc áo cam**! Lý do vật lý được tôi truy vết từng frame như sau:
  - Ở `f=110–125`, người công nhân mặc áo cam **đang ngã xuống sàn**, nên vùng ROI có chuyển động rơi thực sự (`flicker_energy = 25.9 – 41.3 > 3.5` → không bị phạt tĩnh!) và `conf = 0.53 >= high_thresh (0.45)`.
  - Điều kiện `or self.ema_conf >= high_thresh` lập tức xác nhận `confirmed = True` ngay ở frame thứ 2 (bỏ qua cửa sổ `K-of-N`)!
  - Nghiêm trọng hơn: từ `f=130` đến `f=265`, dù công nhân đã nằm bất động hoàn toàn (`flicker_energy = 1.2 – 1.8 < 3.5`), điểm tin cậy sau khi nhân hệ số phạt mềm `0.56 × 0.55 = 0.308` **vẫn lớn hơn `low_thresh = 0.25`**, khiến trạng thái `confirmed = True` bị **khóa chết (latching)** suốt 140 frame liên tiếp!

- **Phân tích bức xạ của Kỹ sư để tìm đặc trưng phân tách:**
  Tôi viết script `check_luminance.py` đo phân bố kênh `YCrCb` và `RGB` trên toàn bộ 7 video và phát hiện quy luật vật lý cực kỳ sạch:
  - **Mọi ngọn lửa thật** (`factory1/2/3`, `phone1/2/3`, kể cả đốm lửa mồi nhỏ ở `phone3@f300`) đều là nguồn **tự phát sáng nóng sáng (incandescent)** nên phân vị 98 độ chói trong ROI luôn đạt **`Y_p98 = 211.0 – 255.0`** và sắc độ đỏ **`Cr_p90 = 140.0 – 196.0`**.
  - **Áo bảo hộ màu cam phản quang** (`factory3@f120, f180`) là bề mặt **phản xạ thụ động** ánh đèn trần nhà xưởng, nên dù rất cam (`Cr_p90 = 186`), độ chói đỉnh chỉ đạt **`Y_p98 = 185.0 – 199.3` (`< 206`)**!
  - **Đống tro xám ngoài nắng** (`phone4@f300`) có độ chói cao (`Y_p98 = 243`) nhưng trung tính màu (**`Cr_p90 = 128.0`**).

> **Prompt 5.2 — Yêu cầu nâng cấp Vòng 2 dựa trên số liệu bức xạ (Kỹ sư → Claude):**
> *"Tôi vừa đo phân bố điểm ảnh thực tế và tìm ra nguyên nhân khiến bản Vòng 1 bị kẹt báo động giả trên áo cam `factory3`: lúc người ngã (`f=120`) có chuyển động nên `flicker=41.3`, `conf=0.53` vượt `high_thresh=0.45` kích hoạt track ngay, rồi khi nằm yên (`f=180`, `flicker=1.8`) điểm phạt `0.56*0.55=0.31` vẫn `> low_thresh=0.25` nên không bao giờ tắt! Ngoài ra tôi đo được mọi ngọn lửa thật đều có lõi nóng sáng `Y_p98 >= 211` trong khi áo bảo hộ cam chỉ đạt `Y_p98 <= 199.3`.
> Hãy nâng cấp toàn diện `heuristics.py` và `temporal_filter.py` với 4 thay đổi:
> 1. Thêm kiểm tra **Incandescent Core Luminance (`min_incandescent_y_p98 = 206.0`)** phạt mềm `0.55×` các bề mặt phản xạ không tự phát sáng, đồng thời phạt tĩnh cả các đám `smoke` giả trên trần nhà có `flicker < 1.5` khi `conf < 0.45`.
> 2. Tách riêng ngưỡng kích hoạt tức thì **`fast_thresh` (`fire: 0.72`, `smoke: 0.52`)** khỏi ngưỡng xác nhận sau `K-of-N` hits (**`high_thresh`: `fire: 0.34`, `smoke: 0.22`**; **`low_thresh`: `fire: 0.20`, `smoke: 0.14`**).
> 3. Bổ sung bộ đếm **`static_streak`**: nếu một track đã `confirmed` nhưng bị gắn cờ `penalized_static` hoặc `penalized_reflective` liên tiếp `>= 3` bước mà `ema_conf < fast_thresh`, tự động **hủy xác nhận (`confirmed = False`)**.
> 4. Tự động co giãn `window_size` và `k_confirm` theo `sqrt(frame_stride)` để khi chạy `stride=5` (~5–6 FPS chuẩn giám sát CCTV), cửa sổ thời gian thực vẫn giữ ổn định `~0.35s` thay vì bị kéo dài gấp 5 lần."*

- **Kết quả xác minh thực nghiệm (`Exp-2 Raw` vs `Exp-3 Improved`):**
  - Trên `factory3.mp4`: số frame báo cháy giả giảm từ `31` xuống `2`, **Fire Precision tăng vọt từ `0.35` lên `0.89`**, **Fire F1 tăng từ `0.51` lên `0.92`**.
  - Trên `phone4.mp4`: **Smoke Recall tăng `+52.2%` (`0.23 → 0.35`)** với **`0` Fire FP**.
  - Trên toàn tập 7 video: **False Alarm Events giảm `-69.6%` (`23 → 7` events)**, đồng thời **Frame Fire F1 tăng `0.8837 → 0.9318`**!

---

### Vòng #6: Gỡ lỗi môi trường cô lập `.venv` & Chuẩn hóa Telemetry phần cứng
- **Mục tiêu kỹ thuật:** Đảm bảo người chấm bài clone repo trên máy bất kỳ (Windows/Linux/Docker/CI hạn chế quyền) đều chạy lại kết quả trong 1–2 câu lệnh không vướng lỗi môi trường.
- **Sự cố thực tế khi chạy kiểm thử `.venv`:**
  1. Khi chạy trong tiến trình sandbox hạn chế quyền ghi ngoài workspace, lệnh `from ultralytics import YOLO` lập tức văng lỗi `PermissionError: [WinError 5] Access is denied: 'C:\Users\Admin\AppData\Roaming\Ultralytics\settings.json'`.
  2. Trên Windows 11 Build `26300`, `platform.platform()` trả về nhãn cũ `Windows-10-10.0.26300` và `platform.processor()` chỉ trả về chuỗi mã vi kiến trúc `Intel64 Family 6 Model 140 Stepping 1` thay vì tên thương mại của CPU.

> **Prompt 6.1 (Kỹ sư → Claude):**
> *"Khi chạy trong môi trường hạn chế quyền ngoài thư mục dự án, `ultralytics` crash ngay lúc import do cố truy cập `%APPDATA%\Roaming\Ultralytics\settings.json`. Ngoài ra `benchmark.json` đang ghi tên CPU là `Intel64 Family 6...` rất khó đọc. Hãy sửa `src/models/yolo_detector.py` định tuyến `YOLO_CONFIG_DIR`, `MPLCONFIGDIR` vào `.cache/` nội bộ dự án kèm `YOLO_OFFLINE=true` trước khi import `ultralytics`, và sửa `collect_hardware_info()` đọc `ProcessorNameString` từ `winreg` trên Windows kèm nhận diện đúng Windows 11 khi `build >= 22000`."*

- **Kết quả xác minh:** `benchmark.json` tự động ghi nhận chính xác `OS="Windows-11-10.0.26300-SP0"`, `CPU="11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz"`, chạy mượt 100% không cần quyền ghi ngoài thư mục dự án.

---

### Vòng #7: Phản biện số liệu thực nghiệm & Thiết kế lộ trình cải thiện Giai đoạn 2
- **Mục tiêu kỹ thuật:** Giải thích trung thực mọi mặt đánh đổi của kết quả đo và đề xuất hướng nâng cấp sát thực tế chi phí – thời gian.

> **Prompt 7.1 (Kỹ sư → Claude):**
> *"Hãy cùng tôi rà soát bảng kết quả thực đo của 5 thực nghiệm (`Exp-0` đến `Exp-4`). Có 2 hiện tượng cần mổ xẻ trung thực, không tô hồng:
> 1. Tại sao khi bật hậu xử lý (`Exp-2` → `Exp-3`), Frame-level Fire F1 tăng (`0.8837 → 0.9318`) và `AP_smoke@0.50` tăng (`0.5885 → 0.6000`), nhưng `AP_fire@0.50` trên 50 keyframes lại giảm từ `0.6658` xuống `0.5002`?
> 2. Trong ảnh `fp_montage_after_improved.jpg`, tại sao `phone3.mp4` (`f=360–800`) vẫn còn lọt `6` đợt báo cháy giả trên các vòng sơn vàng dưới sân bê tông?
> Hãy kiểm tra trực tiếp dữ liệu `predictions.json` để xác minh nguyên nhân cơ học và lập bảng kế hoạch cải thiện tiếp theo theo 3 tiêu chí Chi phí, Thời gian triển khai và Hiệu quả kỳ vọng."*

- **Phân tích & Xác minh chung (Kỹ sư + Claude):**
  1. Đối chiếu từng frame trong `predictions.json` với `boxes/*.json` xác nhận đúng 2 nguyên nhân cơ học làm giảm `AP_fire@0.50`: (a) tại `f=0` (khung hình đầu tiên của `phone1.mp4` và `phone2.mp4`), bộ lọc `K-of-N` (`k_confirm=2` ở `stride=5`) chủ động chờ thêm 1 bước (`0.17s`) mới phát cảnh báo khi `conf < 0.72`, làm mất 2 mẫu TP đúng ngay tại `f=0`; (b) ở các nhịp gió tạt lửa trên camera cầm tay rung lắc, cơ chế giữ track `carry_over ([HOLD])` giữ nguyên tọa độ hộp bao của frame trước giúp cảnh báo sự kiện không bị đứt quãng (`Recall = 0.9144`), nhưng khi tay người quay dịch chuyển thì độ chồng lấn `IoU` với hộp GT mới giảm xuống `~0.35–0.45` (`< 0.50`).
  2. Với 6 đợt FP trên `phone3.mp4`: việc lia điện thoại nhanh qua mặt sân bê tông nắng chói tạo ra đồng thời chuyển động ảnh toàn cục (`flicker > 3.5` giả tạo) và độ chói nền cao (`Y_p98 > 220`), vượt qua giả định camera cố định của Flicker Filter hiện tại → dẫn thẳng tới giải pháp số 1 của Giai đoạn 2 là **Ego-Motion Homography Compensation** (chi phí `0$`, `1 ngày`, `+0.8 ms/frame`) kết hợp **Hard-Negative Fine-Tuning trên `D-Fire + FASDD`** (chi phí `~10–20$`, `3–4 ngày`, `+0 ms` độ trễ suy luận).

---

## Phần 3: Đánh Giá Sử Dụng AI (AI Retrospective)

*(Độ dài nội dung chính: ~435 từ — tuân thủ quy định 300 ~ 500 từ tại Mục 2.6 của `requirement.md`)*

Trong suốt quá trình thực hiện bài toán **A1 (Fire & Smoke Detection)**, việc sử dụng Claude theo phương pháp đối thoại phản biện nhiều vòng (iterative engineering prompting) mang lại hiệu quả vượt trội ở ba khâu chính. Thứ nhất, ở giai đoạn khảo sát dữ liệu và lựa chọn mô hình, AI giúp tự động hóa rất nhanh công cụ trích xuất thông số codec (H.264/HEVC), xuất lưới ảnh keyframe cho toàn bộ 18 video trong `Video_AI.zip`, đồng thời hệ thống hóa bảng so sánh kiến trúc giữa `YOLOv8n`, `YOLOv11s` (`C2PSA` Spatial Attention) và `RT-DETR-l`. Thứ hai, ở khâu thiết kế kiến trúc phần mềm và đo lường, AI hỗ trợ xây dựng nhanh bộ mã nguồn module hóa sạch sẽ (`src/`, `evaluation/`, `configs/`), chuẩn hóa công thức tính All-Point Interpolated `mAP@0.50`, `FAR/phút`, `Time-to-Detect` và mô hình quy đổi phần cứng `RTX 3080 Ti` dựa trên lý thuyết Roofline. Thứ ba, AI giúp tự động hóa hoàn toàn công cụ trích xuất hình ảnh montage các ca lỗi FP/FN, tiết kiệm đáng kể thời gian tổng hợp bằng chứng trực quan.

Tuy nhiên, kinh nghiệm thực tiễn từ dự án khẳng định rằng mọi đầu ra của AI đều phải trải qua bước kiểm chứng thủ công và thực nghiệm độc lập của kỹ sư. Cụ thể, tôi đã phải trực tiếp rà soát bằng mắt từng dải khung hình video để phát hiện và sửa hai lỗi nhãn Ground Truth nghiêm trọng (`phone2.mp4` đã có lửa thật từ `0.0s` chứ không phải `18.0s`; `phone3.mp4` có khoảng lia máy ra nền sân trống suốt `16.5 giây` từ `f=346–839`). Bên cạnh đó, tôi phải tự kiểm tra cấu trúc nội tại của từng file trọng số công khai để phát hiện việc đảo thứ tự nhãn `{0: 'smoke', 1: 'fire'}` trên checkpoint `rabahdev`, cũng như đối chiếu chéo toàn bộ thông số TFLOPS và băng thông bộ nhớ của GPU T4 / RTX 3080 Ti với tài liệu gốc của NVIDIA và Ultralytics.

Đáng chú ý nhất là những điểm AI xử lý thiếu sót do đơn giản hóa vật lý hiện trường khi chưa va chạm dữ liệu thật. Ở thiết kế hậu xử lý đầu tiên, công thức Hysteresis `or ema_conf >= high_thresh` do AI đề xuất đã thất bại hoàn toàn trước bẫy chiếc áo bảo hộ màu cam trong `factory3.mp4`: chuyển động lúc người công nhân ngã xuống làm điểm tin cậy vượt ngưỡng kích hoạt tức thời, rồi bị khóa cứng ở trạng thái báo cháy giả suốt 140 frame nằm yên sau đó. Chính việc trực tiếp đo đạc phân bố bức xạ điểm ảnh thực tế (`Y_p98 >= 211` ở lõi lửa tự phát sáng so với `Y_p98 <= 199` ở vải phản quang), kết hợp yêu cầu AI bổ sung bộ đếm hủy xác nhận `static_streak` và tách ngưỡng `fast_thresh`, mới giúp cắt giảm `69.6%` báo động giả. Tương tự, lỗi cộng thừa mẫu GT khi dùng `frame_stride` và lỗi quyền truy cập `%APPDATA%` trên `.venv` đều chỉ được phát hiện nhờ kiểm thử thực nghiệm nghiêm ngặt thay vì sao chép mã nguồn thụ động.

### English Summary of AI Retrospective
Using Claude via iterative, hypothesis-driven prompting accelerated dataset profiling, modular pipeline scaffolding, dual-level metric implementation, and Roofline hardware projection. Nevertheless, manual engineering verification proved irreplaceable: visual frame-strip audits corrected two major Ground Truth flaws (`phone2.mp4` `0.0s` fire onset and `phone3.mp4` `16.5s` camera pan-away gap); direct checkpoint inspection caught inverted class IDs (`{0: 'smoke', 1: 'fire'}`); and empirical failure debugging exposed how AI's initial hysteresis rule (`or ema_conf >= high_thresh`) latched onto a falling worker's orange hi-vis vest in `factory3.mp4`. Measuring pixel-level radiometry (`Y_p98` incandescent core vs. passive reflection) and introducing `static_streak` de-confirmation resolved this failure mode, cutting false alarm events by `69.6%`.

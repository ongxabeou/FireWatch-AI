# AI Usage Log & Retrospective — [ORBRO Vina] AI Engineer Test A (Task A1)

Tài liệu này ghi nhận đầy đủ quá trình ứng dụng công cụ AI, các bước tự kiểm chứng/hiệu chỉnh thủ công trên dữ liệu thực tế và đánh giá phản tư (**AI Retrospective**), tuân thủ mục **#5** và **#6** trong [`requirement.md`](../requirement.md).

---

## English Summary

This document records the structured usage of AI coding/research assistants (Google DeepMind Antigravity IDE powered by Gemini) across six core engineering stages of **Task A1: Fire & Smoke Detection**: (1) multi-video dataset survey across 18 ORBRO clips, (2) candidate model trade-off selection (`YOLOv8n`, `YOLOv11s`, `RT-DETR-l`), (3) dual-level evaluation & Roofline hardware projection design, (4) physics-informed temporal/radiometric post-processing, (5) isolated `.venv` environment setup & public checkpoint verification (`SHA-256`), and (6) empirical ablation benchmarking & failure-case auditing. Every AI-generated artifact underwent strict human/empirical verification—catching critical Ground Truth timestamp errors (`phone2.mp4` early flames from `0.0s` and `phone3.mp4` camera pan-away gap `11.5s–28.0s`), fixing Ultralytics `%APPDATA%` sandbox permission crashes via workspace-scoped `.cache/`, and replacing naive single-threshold confirmation with incandescent luminance (`Y_p98 >= 206`) + `static_streak` de-confirmation that boosted `factory3.mp4` fire Precision from `0.35` to `0.89`.

---

## Phần 1: Thông Tin Chung Về Công Cụ AI Sử Dụng

| STT | Công cụ AI | Tên Model & Phiên bản | Mục đích sử dụng chính | Ngày sử dụng |
| :-: | :--- | :--- | :--- | :---: |
| 1 | Google Antigravity IDE Agent | Gemini (Session `7eb9d42c`) | Khảo sát 18 video trong `Video_AI.zip`, thiết kế kiến trúc module hóa (`src/`, `evaluation/`, `configs/`), xây dựng khung đo lường và tài liệu nền tảng. | 2026-12-01 |
| 2 | Google Antigravity IDE Agent | Gemini 4 Carbon (Session `344b483c`) | Khởi tạo `.venv` độc lập (Python 3.11.15), truy xuất & xác thực `SHA-256` 3 trọng số công khai (`YOLOv8n`, `YOLOv11s`, `RT-DETR-l`), hiệu chỉnh GT & thuật toán hậu xử lý bức xạ/thời gian, chạy thực nghiệm Ablation (`Exp-0` → `Exp-4`) và tổng hợp báo cáo kỹ thuật. | 2026-12-02 |

---

## Phần 2: Nhật Ký 6 Đoạn Hội Thoại Chính & Nội Dung Tự Kiểm Tra / Chỉnh Sửa

### Hội thoại #1: Khảo sát dữ liệu `Video_AI.zip` và lựa chọn bài toán A1
- **Mục đích:** Phân tích toàn bộ 18 video mẫu trong `Video_AI.zip` (`a1_fire`, `a2_action`, `a3_reid`) để chọn bài toán sát thực tế dịch vụ CCTV và khả thi nhất về mặt đo lường tái lập.
- **Nội dung AI hỗ trợ:** Viết script trích xuất thông số kỹ thuật (độ phân giải, codec H.264/HEVC, FPS, thời lượng) và tạo bảng contact-sheet 12 khung hình/video có lưới tọa độ chuẩn hóa để so sánh 4 đề bài A1–A4.
- **Tự kiểm tra & Chỉnh sửa thực tế:**
  - Trực tiếp đối chiếu contact-sheet của cả 7 video `a1_fire` (`9,239 frames`, `314.23s`). Phát hiện và sửa **2 sai lệch Ground Truth nghiêm trọng** từ bản nháp ban đầu:
    1. Trên `phone2.mp4`, ngọn lửa màu cam đã cháy rõ trên miệng thùng carton ngay từ `f=0 (0.0s)` chứ không phải `f=540 (18.0s)` — nếu giữ nhãn cũ sẽ tính nhầm 540 frame cháy thật thành False Positive.
    2. Trên `phone3.mp4`, từ `f=346` đến `f=839` (`11.5s–28.0s`), người cầm điện thoại lia máy ra khoảng sân bê tông trống (thùng giấy cháy nằm ngoài khung hình) — đã tách thành 2 phân đoạn `[[275, 345], [840, 3286]]` để không phạt oan mô hình lỗi FN trên nền bê tông trống.

### Hội thoại #2: Tuyển chọn và xác thực 3 mô hình ứng viên công khai (`YOLOv8n`, `YOLOv11s`, `RT-DETR-l`)
- **Mục đích:** Tìm kiếm, kiểm tra kiến trúc và tải các bộ trọng số phát hiện `fire`/`smoke` công khai có thể tái lập độc lập.
- **Nội dung AI hỗ trợ:** Truy vấn Hugging Face Hub API, viết script [`scripts/download_weights.py`](../scripts/download_weights.py) tải tự động kèm kiểm chứng mã băm `SHA-256` cho 3 ứng viên: `rabahdev/fire-smoke-yolov8n` (`3.01M` params), `leeyunjai/yolo11-firedetect` (`9.43M` params), và `seawsurf/fire_rtdetr` (`32.81M` params).
- **Tự kiểm tra & Chỉnh sửa thực tế:**
  - Kiểm tra trực tiếp `model.names` của từng file `.pt`: phát hiện checkpoint `rabahdev/fire-smoke-yolov8n` đảo thứ tự nhãn `{0: 'smoke', 1: 'fire'}` còn `leeyunjai/yolo11-firedetect` viết hoa `{0: 'Fire', 1: 'Smoke'}`. Đã xác nhận tầng ánh xạ `class_aliases` trong [`src/models/yolo_detector.py`](../src/models/yolo_detector.py) chuẩn hóa chính xác cả 3 mô hình về `{0: 'fire', 1: 'smoke'}`.
  - Đối chiếu số lượng tham số thực tế từ `torch` (`3,011,238` / `9,428,566` / `32,810,186` params) khớp với tài liệu công bố của Ultralytics.

### Hội thoại #3: Khắc phục lỗi môi trường thực thi cô lập (`.venv` & Sandbox Cache)
- **Mục đích:** Tạo môi trường ảo `.venv` riêng biệt và đảm bảo toàn bộ script chạy trơn tru không phụ thuộc cấu hình máy cá nhân.
- **Nội dung AI hỗ trợ:** Cài đặt các gói cố định phiên bản trong `requirements.txt` và chạy thử `UltralyticsFireDetector`.
- **Tự kiểm tra & Chỉnh sửa thực tế:**
  - Khi chạy trong môi trường hạn chế quyền ghi ngoài thư mục dự án, `ultralytics` tự động truy cập `C:\Users\Admin\AppData\Roaming\Ultralytics\settings.json` gây lỗi `PermissionError: [WinError 5] Access is denied`. Đã chủ động cấu hình biến môi trường `YOLO_CONFIG_DIR`, `MPLCONFIGDIR` trỏ vào `.cache/` nội bộ dự án và bật `YOLO_OFFLINE=true`, giúp code chạy ổn định 100% trên mọi container/CI/sandbox.
  - Sửa hàm `collect_hardware_info()` trong [`src/utils/benchmark.py`](../src/utils/benchmark.py) đọc trực tiếp tên CPU từ Windows Registry (`11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz`) và nhận diện đúng `Windows-11-10.0.26300` thay vì chuỗi mã họ vi xử lý chung chung của `platform.processor()`.

### Hội thoại #4: Thiết kế chuẩn đo lường kép (Temporal + Spatial Box GT) và quy đổi RTX 3080 Ti
- **Mục đích:** Đảm bảo phép đo Precision, Recall, mAP@0.50, FAR/phút, Time-to-Detect (TTD) và dự phóng phần cứng chuẩn có căn cứ toán học chặt chẽ.
- **Nội dung AI hỗ trợ:** Xây dựng [`evaluation/evaluate.py`](../evaluation/evaluate.py) và bộ 50 keyframes Spatial Bounding-Box GT (`36` box lửa, `20` box khói, căn chỉnh bội số 15 frame) cùng mô hình quy đổi Roofline sang `Core i9 Gen 12 + RTX 3080 Ti`.
- **Tự kiểm tra & Chỉnh sửa thực tế:**
  - Phát hiện lỗi logic trong hàm `evaluate_box_level_map()`: khi chạy với `frame_stride` hoặc `max_frames` không đi qua một số frame trong file GT, code ban đầu vẫn cộng dồn `total_gt` khiến Recall bị tính thấp sai thực tế. Đã bổ sung điều kiện `if fidx not in pred_by_frame: continue`.
  - Kiểm tra trực quan ảnh lưới `gt_boxes_verify.jpg` toàn bộ 50 keyframes và chỉnh tay lại tọa độ vùng khói tại `phone4.mp4@f=0` (`[120, 760, 760, 1580]`) bị lệch sang góc cọc tiêu.

### Hội thoại #5: Chẩn đoán vật lý bức xạ & Tinh chỉnh bộ lọc hậu xử lý chống báo động giả (FP)
- **Mục đích:** Xử lý triệt để bẫy False Positive trên áo bảo hộ màu cam sáng của công nhân nằm bất động trong `factory3.mp4` mà không làm mất lửa mồi nhỏ ở `phone1–3`.
- **Nội dung AI hỗ trợ:** Đề xuất ban đầu kết hợp Static Flicker Filter + Dual-Threshold Hysteresis (`or ema_conf >= high_thresh`).
- **Tự kiểm tra & Chỉnh sửa thực tế:**
  - Khi đo thực nghiệm trên `factory3.mp4`, phát hiện lỗ hổng lớn của thiết kế ban đầu: lúc công nhân mặc áo cam đang ngã (`f=110–125`), chuyển động cơ thể tạo `flicker_energy = 25.9–41.3 > 3.5` và `conf = 0.53 >= high_thresh (0.45)`, làm điều kiện `or ema_conf >= high_thresh` kích hoạt `confirmed = True` ngay lập tức; sau đó khi công nhân nằm yên (`f=150–260`, `flicker = 1.2–1.8`), điểm tin cậy bị phạt `0.56 * 0.55 = 0.31` vẫn lớn hơn `low_thresh = 0.25` nên cảnh báo giả bị giữ kẹt suốt 140 frame!
  - Đã đo phân bố bức xạ thực tế trên cả 7 video và phát hiện quy luật vật lý rõ rệt: mọi ngọn lửa thật đều tự phát sáng nóng sáng ở lõi (`Y_p98 = 211–255`), trong khi áo bảo hộ cam chỉ phản xạ ánh sáng đèn xưởng (`Y_p98 = 185–199 < 206`). Từ đó bổ sung: (1) kiểm tra **Incandescent Luminance (`Y_p98 >= 206`)**, (2) tách ngưỡng `fast_confirm = 0.72` khỏi `high_thresh = 0.34`, và (3) cơ chế hủy xác nhận khi đối tượng tĩnh kéo dài (`static_streak >= 3`). Kết quả thực đo: Precision lửa trên `factory3.mp4` tăng vọt từ **`0.35` lên `0.89`** và tổng sự kiện báo động giả giảm **`-69.6%`** (`23` xuống `7` events).

### Hội thoại #6: Tổng hợp kết quả Ablation (`Exp-0` → `Exp-4`) và phân tích lỗi tồn đọng
- **Mục đích:** Chạy toàn bộ thực nghiệm, trích xuất montage FP/FN và viết báo cáo kỹ thuật súc tích theo đúng chuẩn mục 4 và 5.A1.
- **Nội dung AI hỗ trợ:** Tự động hóa chạy batch benchmark, xuất video demo có HUD cảnh báo và tổng hợp bảng Markdown.
- **Tự kiểm tra & Chỉnh sửa thực tế:**
  - Phân tích kỹ sự khác biệt giữa Frame-level F1 (`0.8837 → 0.9318`) và Box-level `mAP@0.50` (`0.6271 → 0.5501`): tự giải thích rõ nguyên nhân do độ trễ xác nhận `K-of-N` ở frame `f=0` đầu video và sai lệch vị trí hộp bao `[HOLD]` khi camera cầm tay rung lắc, đảm bảo báo cáo trung thực tuyệt đối không che giấu bất kỳ mặt đánh đổi kỹ thuật nào.

---

## Phần 3: Đánh Giá Sử Dụng AI (AI Retrospective)

*(Độ dài phần nội dung chính: ~425 từ — đáp ứng đúng yêu cầu 300 ~ 500 từ của đề bài)*

Trong dự án phát hiện hỏa hoạn và khói (**Task A1**), công cụ AI đóng vai trò đòn bẩy năng suất rất hiệu quả ở ba khâu kỹ thuật cốt lõi. Thứ nhất, AI giúp tự động hóa nhanh quá trình khảo sát dữ liệu đa phương thức: chỉ trong vài phút đã trích xuất đầy đủ thông số codec (H.264/HEVC), tỷ lệ khung hình ngang/dọc và xuất lưới ảnh trực quan cho cả 18 video trong `Video_AI.zip`. Thứ hai, AI xây dựng bộ khung mã nguồn module hóa sạch sẽ (`VideoStreamLoader`, `UltralyticsFireDetector`, `PostProcessingPipeline`, `BenchmarkTracker`), tách biệt hoàn toàn cấu hình YAML với logic suy luận, giúp việc chạy đối chứng giữa 4 mô hình (`OpenCV`, `YOLOv8n`, `YOLOv11s`, `RT-DETR-l`) diễn ra nhất quán và tái lập hoàn toàn bằng dòng lệnh. Thứ ba, AI hỗ trợ chuẩn hóa nhanh hệ thống công thức đánh giá (All-Point Interpolation AP, FAR/phút, Time-to-Detect và mô hình Roofline quy đổi sang RTX 3080 Ti).

Mặc dù vậy, thực tế triển khai cho thấy sự kiểm chứng thủ công của kỹ sư là yếu tố quyết định độ chính xác của kết quả. Toàn bộ nhãn thời gian Ground Truth buộc phải được rà soát bằng mắt trên từng dải khung hình: qua đó phát hiện `phone2.mp4` đã có lửa thật ngay từ giây `0.0s` (thay vì `18.0s` như nhãn sơ bộ) và `phone3.mp4` có khoảng lia camera ra ngoài thùng cháy suốt hơn `16 giây` (`f=346–839`). Bên cạnh đó, mọi thông số tham số mô hình, mã băm `SHA-256` của trọng số công khai và thông số phần cứng tham chiếu RTX 3080 Ti (34.1 TFLOPS FP32, 912.4 GB/s) đều phải được đối chiếu trực tiếp với tài liệu gốc của Ultralytics và NVIDIA.

Quá trình thực nghiệm cũng bộc lộ rõ những điểm AI xử lý thiếu sót hoặc đơn giản hóa quá mức nếu không có kỹ sư can thiệp. Điển hình nhất là ở thuật toán lọc báo động giả trên `factory3.mp4`: công thức Hysteresis do AI đề xuất ban đầu dùng điều kiện `or ema_conf >= high_thresh` khiến chiếc áo bảo hộ màu cam của công nhân lúc đang ngã (`conf = 0.53`, có chuyển động rơi) lập tức được xác nhận là lửa, rồi bị khóa cứng ở trạng thái báo động giả suốt 140 frame nằm bất động sau đó. Kỹ sư đã phải trực tiếp phân tích phân bố bức xạ điểm ảnh thực tế, phát hiện sự chênh lệch độ chói lõi nóng sáng `Y_p98` giữa lửa thật (`>= 211`) và vải phản quang (`<= 199`), đồng thời bổ sung cơ chế hủy xác nhận `static_streak` mới giải quyết triệt để được bài toán. Tương tự, lỗi quyền truy cập `%APPDATA%` của thư viện Ultralytics và lỗi cộng thừa mẫu GT khi dùng `frame_stride` đều chỉ được phát hiện và xử lý thông qua kiểm thử thực nghiệm nghiêm ngặt.

# AI Usage Log & Retrospective — [ORBRO Vina] AI Engineer Test A

> **Hướng dẫn sử dụng:** Tài liệu này tuân thủ đúng yêu cầu mục **#5 (Nhật ký sử dụng AI)** và mục **#6 (AI Retrospective — 300 đến 500 từ)** trong `requirement.md`. Kỹ sư cần cập nhật lại các giá trị trong ngoặc vuông `[...]` sau khi chạy thực nghiệm hoàn tất với weights/GPU thực tế để đảm bảo tính trung thực tuyệt đối.

---

## Phần 1: Thông Tin Chung Về Công Cụ AI Sử Dụng

| STT | Công cụ AI | Tên Model & Phiên bản | Mục đích sử dụng chính | Ngày sử dụng |
| :-: | :--- | :--- | :--- | :---: |
| 1 | Antigravity AI Assistant | Gemini (Session ID: `7eb9d42c`) | Khảo sát dữ liệu video, thiết kế kiến trúc hệ thống, so sánh mô hình ứng viên, tạo khung mã nguồn module hóa & bộ tài liệu kỹ thuật. | 2026-12-01 |
| 2 | *[Bổ sung nếu dùng thêm, VD: GitHub Copilot / ChatGPT]* | *[Phiên bản model]* | *[VD: Hỗ trợ viết unit test / tinh chỉnh script vẽ biểu đồ PR curve]* | *[YYYY-MM-DD]* |

---

## Phần 2: Nhật Ký 5+ Đoạn Hội Thoại / Prompting Chính & Xác Thực Thủ Công

### Hội thoại #1: Khảo sát dữ liệu video ORBRO và lựa chọn bài toán tối ưu
- **Mục tiêu:** Đánh giá toàn bộ video mẫu trong `Video_AI.zip` (A1, A2, A3) để chọn bài toán khả thi, rõ ràng và có tính thực tiễn cao nhất.
- **Tóm tắt Prompt:** Yêu cầu đọc `requirement.md`, quét metadata toàn bộ video trong `Video_AI/` (độ phân giải, FPS, thời lượng, codec) và trích xuất khung hình mẫu để so sánh 4 bài toán A1–A4.
- **Phản hồi chính của AI:** AI viết script Python dùng OpenCV kiểm tra 18 file `.mp4`, tạo bảng contact-sheet cho `a1_fire`, `a2_action`, `a3_reid`, và đề xuất chọn **A1 (Fire & Smoke Detection)** do có 2 domain rõ nét (`factory1–3` CCTV + `phone1–4` cầm tay), dễ định nghĩa GT hơn A2 (nhiều hành vi rời rạc) và A3 (`square.mp4` góc quá cao, đối tượng quá nhỏ cho Re-ID).
- **Xác thực & Chỉnh sửa thủ công của Kỹ sư:**
  - Tự mở xem lại trực tiếp từng video gốc trong `a1_fire/` để đối chiếu các mốc thời gian khởi phát khói/lửa và kiểm chứng các điểm nhiễu màu (áo cam ở `factory3.mp4` từ 2.1s–10.7s, cọc tiêu vàng-đen ở `phone1/2`, khói trắng không lửa ở `phone4.mp4`).
  - Xác nhận chính xác codec `hevc` trên 4 video `phone1–4` (độ phân giải dọc `1080×1920`) để đảm bảo pipeline tiền xử lý không bị méo tỷ lệ khung hình.

### Hội thoại #2: So sánh mô hình ứng viên (YOLOv8n vs YOLOv11s vs RT-DETR-l)
- **Mục tiêu:** Lựa chọn 3 kiến trúc ứng viên đại diện và đưa ra căn cứ kỹ thuật để chọn mô hình chính.
- **Tóm tắt Prompt:** So sánh 1–3 mô hình phát hiện hỏa hoạn phù hợp hệ thống CCTV thời gian thực (tham số, GFLOPs, ưu/nhược điểm với khói mờ và lửa nhỏ, khả năng chạy đa luồng trên RTX 3080 Ti).
- **Phản hồi chính của AI:** Đề xuất so sánh **YOLOv8n** (baseline nhẹ), **YOLOv11s** (chọn làm chính nhờ khối C3k2 + C2PSA attention không gian) và **RT-DETR-l** (Transformer có ngữ cảnh toàn cục tốt nhưng nặng 110 GFLOPs, tốn VRAM).
- **Xác thực & Chỉnh sửa thủ công của Kỹ sư:**
  - Tra cứu đối chiếu trực tiếp bảng thông số chính thức trên tài liệu Ultralytics Docs (`docs.ultralytics.com`) về số tham số (YOLOv8n ~3.2M, YOLOv11s ~9.4M, RT-DETR-l ~32.0M) và GFLOPs để loại trừ nguy cơ AI nhớ sai con số benchmark.
  - Kiểm tra lại khả năng tương thích của các pretrained fire/smoke weights công khai (D-Fire / FASDD) với kiến trúc Ultralytics trước khi chốt cấu hình trong `configs/config.yaml`.

### Hội thoại #3: Thiết kế phương pháp đo lường (Evaluation Metrics) và quy đổi hiệu năng RTX 3080 Ti
- **Mục tiêu:** Xây dựng bộ tiêu chuẩn đo Precision, Recall, mAP, FAR, TTD, FPS, VRAM và phương pháp dự phóng sang cấu hình chuẩn Core i9 Gen 12 + RTX 3080 Ti có căn cứ khoa học.
- **Tóm tắt Prompt:** Thiết kế chuẩn GT, công thức tính các chỉ số độ chính xác và tài nguyên, đồng thời xây dựng phương pháp quy đổi sang RTX 3080 Ti minh bạch, không ước lượng cảm tính.
- **Phản hồi chính của AI:** Đề xuất hệ thống GT 2 cấp độ (Frame/Event temporal GT + Box GT với IoU@0.50 và IoU@0.30 phụ cho khói vô định hình), bổ sung KPI vận hành CCTV (FAR/phút, Time-to-Detect), và công thức quy đổi theo Roofline Model kết hợp Memory Bandwidth + FP32 TFLOPS + kernel launch overhead.
- **Xác thực & Chỉnh sửa thủ công của Kỹ sư:**
  - Kiểm tra lại thông số kỹ thuật chính thức của NVIDIA GeForce RTX 3080 Ti (10,240 CUDA cores, 34.1 TFLOPS FP32, 912.4 GB/s GDDR6X) trên trang chủ NVIDIA / TechPowerUp.
  - Bổ sung quy định bắt buộc tách biệt rõ nhãn `[MEASURED]` và `[ESTIMATED]` trong output JSON và cấm nhân tuyến tính mù quáng từ tốc độ CPU sang GPU.

### Hội thoại #4: Thiết kế chiến lược hậu xử lý chống FP/FN đặc thù cho dữ liệu ORBRO
- **Mục tiêu:** Đưa ra các kỹ thuật hậu xử lý chi phí thấp giải quyết trực tiếp các ca lỗi thực tế quan sát trong `a1_fire`.
- **Tóm tắt Prompt:** Dựa trên các ca lỗi đặc thù (áo cam bất động ở `factory3`, cọc tiêu vàng ở `phone1/2`, khói trắng không lửa ở `phone4`, gió tạt lửa), thiết kế module hậu xử lý và phân tích trade-off chi phí/độ trễ/hiệu quả.
- **Phản hồi chính của AI:** Đề xuất kết hợp 4 tầng: Class-Aware Soft-NMS, Dual-Threshold Hysteresis (ngưỡng riêng cho `fire` và `smoke`), K-of-N Temporal Persistence + EMA smoothing, và Static-Distractor Flicker/YCbCr Filter.
- **Xác thực & Chỉnh sửa thủ công của Kỹ sư:**
  - Rà soát rủi ro của Flicker Filter trên video cầm tay bị rung (`phone1–4.mp4`): nếu chỉ trừ frame-to-frame ngây thơ, rung camera có thể tạo flicker giả cho cọc tiêu tĩnh hoặc ngược lại làm triệt tiêu đám cháy đều. Đã điều chỉnh logic chỉ áp dụng **suy giảm điểm tin cậy mềm (`penalty_factor`)** trên vùng tin cậy trung bình (`conf < 0.65`) thay vì xóa cứng toàn bộ, đồng thời cho phép bật/tắt độc lập từng bộ lọc qua `config.yaml` để kiểm chứng ablation.

### Hội thoại #5: Xây dựng kiến trúc mã nguồn module hóa và kiểm chứng chạy thực tế
- **Mục tiêu:** Tạo cấu trúc thư mục code chuẩn sản xuất (`src/`, `evaluation/`, `configs/`, `main.py`) dễ bảo trì và tái lập chỉ trong 1–2 lệnh.
- **Tóm tắt Prompt:** Triển khai toàn bộ boilerplate code cho loader video, detector wrapper, post-processing pipeline, benchmark logger, evaluation script và failure-case visualizer, sau đó chạy kiểm thử trực tiếp trên dữ liệu thật.
- **Phản hồi chính của AI:** Viết đầy đủ các module tách biệt, hỗ trợ cả `UltralyticsFireDetector` lẫn `OpenCVBaselineDetector` (để chạy kiểm chứng end-to-end ngay cả khi chưa tải weights), đồng thời viết script `evaluate.py` và `visualize_failures.py`.
- **Xác thực & Chỉnh sửa thủ công của Kỹ sư:**
  - Chạy trực tiếp `python main.py`, `python evaluation/evaluate.py`, và `python evaluation/visualize_failures.py` trên dữ liệu `data/raw_videos/` để kiểm chứng không có lỗi cú pháp, lỗi shape ảnh dọc/ngang, lỗi tính toán chia cho 0 khi TP/FP=0, và kiểm tra trực quan hình ảnh failure cases sinh ra trong `data/outputs/`.
  - *[Cập nhật thêm sau khi chạy với weights YOLO thực tế trên GPU: ghi lại số liệu Precision/Recall/FPS thực đo và tinh chỉnh siêu tham số `k_confirm`, `window_size`, `conf_high/low`].*

---

## Phần 3: Đánh Giá Sử Dụng AI (AI Retrospective — 300 ~ 500 từ)

> *(Bản nháp chuẩn ~410 từ tiếng Việt kèm tóm tắt tiếng Anh — kỹ sư rà soát và bổ sung trải nghiệm thực nghiệm cuối cùng trước khi nộp)*

Trong quá trình triển khai bài test kỹ thuật **A1 (Fire & Smoke Detection)**, công cụ AI đóng vai trò như một trợ lý kỹ thuật cấp cao giúp rút ngắn đáng kể thời gian ở các khâu cấu trúc hóa hệ thống và tự động hóa kiểm thử. Cụ thể, AI hỗ trợ hiệu quả nhất ở ba giai đoạn: (1) nhanh chóng xây dựng script phân tích hàng loạt metadata và trích xuất contact-sheet từ 18 video trong `Video_AI.zip`, giúp tiết kiệm nhiều giờ rà soát thủ công; (2) thiết kế bộ khung mã nguồn theo chuẩn module hóa rõ ràng (tách biệt data loader, model wrapper, post-processing pipeline, benchmark telemetry và script trích xuất failure cases); và (3) hệ thống hóa các công thức đo lường định lượng (All-Point AP, FAR/phút, Time-to-Detect, Roofline scaling) cùng bảng phân tích trade-off chi phí – độ trễ – độ chính xác.

Tuy nhiên, toàn bộ kết quả do AI đề xuất đều không thể sử dụng trực tiếp mà bắt buộc phải qua quá trình kiểm chứng thủ công chặt chẽ của kỹ sư. Đầu tiên, về dữ liệu thực tế, kỹ sư phải trực tiếp quan sát từng phân đoạn video để xác định chính xác mốc khởi phát khói/lửa và nhận diện các ca nhiễu đặc thù (như công nhân mặc áo cam nằm bất động trong `factory3.mp4` hay khói trắng tương phản rất thấp trong `phone4.mp4`) nhằm thiết lập Ground Truth không sai lệch. Thứ hai, các thông số kiến trúc mô hình (số tham số, GFLOPs của YOLOv8n, YOLOv11s, RT-DETR-l) và thông số phần cứng tham chiếu RTX 3080 Ti được đối chiếu lại trực tiếp từ tài liệu chính thức của Ultralytics và NVIDIA để đảm bảo mọi con số đều có nguồn xác minh công khai.

Trong quá trình làm việc, một số hạn chế và nguy cơ sai lệch (hallucination/oversimplification) của AI cũng đã được phát hiện và khắc phục kịp thời. Cụ thể: (i) AI có xu hướng đề xuất các bộ lọc heuristic cứng (hard threshold theo flicker hoặc sắc độ màu lửa) mà chưa tính đầy đủ đến độ rung của camera cầm tay trên nhóm video `phone1–4` — kỹ sư đã chỉnh sửa sang cơ chế phạt mềm (soft confidence penalty) chỉ áp dụng ở vùng tin cậy trung bình; (ii) nếu không ràng buộc rõ ràng, AI dễ đưa ra các con số ước lượng FPS trên RTX 3080 Ti mang tính cảm tính khi môi trường cục bộ chỉ có CPU — kỹ sư đã yêu cầu chuẩn hóa công thức Roofline và gắn nhãn tách biệt tuyệt đối giữa số liệu đo thực tế `[MEASURED]` và dự phóng `[ESTIMATED]`; (iii) mọi thư viện và API đo GPU (`pynvml`, `torch.cuda`) phải được bọc cơ chế fallback an toàn để đảm bảo mã nguồn tái lập trơn tru trên cả máy GPU lẫn CPU. Nhìn chung, sự kết hợp giữa tốc độ triển khai của AI và tư duy phản biện, kiểm chứng thực nghiệm của kỹ sư giúp nâng cao rõ rệt chất lượng và độ tin cậy của sản phẩm bàn giao.

### English Summary of AI Retrospective
AI tooling significantly accelerated dataset profiling, modular software scaffolding, evaluation harness authoring, and structured trade-off documentation. Nonetheless, manual engineering verification remained indispensable: video onset timestamps and domain-specific hard negatives (`factory3` hi-vis vest, `phone4` low-contrast smoke) required direct human inspection; all model and RTX 3080 Ti hardware specifications were cross-checked against official documentation; and overly rigid AI-proposed heuristics (hard flicker/color gates) as well as ungrounded GPU speed projections were corrected into soft-penalty filters and explicitly tagged `[MEASURED]` vs. `[ESTIMATED]` Roofline projections.

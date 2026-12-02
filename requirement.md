# [ORBRO Vina] AI Engineer Test A (2026.11)

---

## 1. Hướng Dẫn Chung

Bài test này nhằm đánh giá cách ứng viên hiểu các vấn đề sát với công việc thực tế, cách ứng dụng công cụ AI, và khả năng tạo ra kết quả có thể tái lập (**reproducible**).

### Tiêu chí đánh giá tổng thể:
- **Mức độ hiểu công việc:** Có hiểu bài toán AI thị giác máy tính theo tiêu chuẩn dịch vụ thực tế hay không.
- **Khả năng ứng dụng AI:** Có sử dụng công cụ AI cho việc lựa chọn mô hình, thiết kế thử nghiệm và quá trình kiểm chứng hay không (thay vì chỉ sao chép đơn thuần).
- **Mức độ hiểu của bản thân & Khả năng kiểm chứng:** Ứng viên có thể tự giải thích các kết quả và số liệu đã nộp hay không; đồng thời phương pháp đo lường và nguồn trích dẫn có thể xác minh được không.

### Lưu ý về thời hạn và quy cách nộp bài:
- **Thời hạn:** Tối đa **7 ngày** kể từ ngày bắt đầu nhận bài test.
- **Xác nhận:** Sau khi xem kỹ đề bài, ứng viên vui lòng phản hồi lại ngày dự kiến hoàn thành và nộp bài.
- **Nộp lại:** Trước thời hạn deadline (7 ngày), ứng viên được phép chủ động nộp lại bài **1 lần duy nhất** để bổ sung hoặc chỉnh sửa. Bài nộp lại sau deadline sẽ không được chấp nhận.
- **Dữ liệu:** Ngoài file `Video_AI.zip` được cung cấp sẵn, ứng viên hoàn toàn có thể tự tìm kiếm và sử dụng thêm các video/dữ liệu khác.
- **Ngôn ngữ trình bày:** Tiếng Hàn hoặc Tiếng Anh. Nếu viết bằng **Tiếng Việt**, bắt buộc đính kèm **1 đoạn tóm tắt (Abstract/Summary) bằng Tiếng Anh**.

---

## 2. Tài Liệu Cần Nộp

| STT | Tài liệu | Yêu cầu chi tiết |
| :--- | :--- | :--- |
| 1 | **Báo cáo (Report)** | Nêu rõ bài tập đã chọn, phân tích data, lý do lựa chọn mô hình, phương pháp đo, kết quả đo, hạn chế và hướng cải thiện. Khuyến nghị nội dung chính **tối đa 2 trang A4** (code, notebook, log AI và trích dẫn không tính vào giới hạn này). |
| 2 | **Source Code** | Đảm bảo tính **tái lập (reproducible)** cho toàn bộ quy trình suy luận (inference) và đo lường kết quả. |
| 3 | **README.md** | Hướng dẫn cài đặt môi trường, cách chạy, cấu trúc thư mục, môi trường thực thi và hướng dẫn tái lập kết quả đo. |
| 4 | **Demo / Tài liệu kết quả** | Đính kèm kết quả đo lường, ảnh/video các trường hợp lỗi (failure cases, FP, FN) và tài liệu trực quan hóa (visualization). |
| 5 | **Nhật ký sử dụng AI** | Ghi rõ tên công cụ, tên mô hình, phiên bản, mục đích sử dụng, **tối thiểu 5 đoạn hội thoại chính**, cùng các nội dung ứng viên đã tự kiểm tra và chỉnh sửa lại. |
| 6 | **Đánh giá sử dụng AI (AI Retrospective)** | Đoạn văn khoảng **300 ~ 500 từ** phân tích rõ: khâu AI hỗ trợ hiệu quả, nội dung phải tự kiểm chứng thủ công, và những điểm AI xử lý sai lệch/thiếu sót. |
| 7 | **Danh sách nguồn trích dẫn** | URL kèm ngày truy cập của tất cả mô hình, thư viện, tài liệu nghiên cứu, dataset công khai... đã sử dụng. |

> **Lưu ý quan trọng:**
> - Chỉ sử dụng thông tin có thể xác minh công khai. Các khẳng định không nguồn gốc, số liệu không thể tái lập hoặc ứng viên không thể tự giải thích sẽ bị trừ điểm.
> - Kết quả đo phải dựa trên môi trường thực thi thực tế. Bắt buộc ghi kèm thông số phần cứng (CPU, GPU, RAM, OS, CUDA...). Nếu dự phóng trên cấu hình khác, phải có cơ sở chứng minh rõ ràng.

---

## 3. Lựa Chọn Bài Tập

Ứng viên chọn **1 trong 4** bài tập dưới đây:

- **A1.** Cải thiện hiệu suất phát hiện hỏa hoạn
- **A2.** Cải thiện hiệu suất phát hiện hành vi, hành động
- **A3.** Cải thiện hiệu suất Re-ID
- **A4.** Tăng cường data cho Rare Class

---

## 4. Tiêu Chuẩn Đo Lường & Báo Cáo Chung

- Giải thích đặc điểm của video hoặc dữ liệu được cung cấp.
- So sánh từ **1 ~ 3 mô hình ứng viên** và nêu rõ lý do đưa ra lựa chọn cuối cùng.
- Ghi rõ cấu hình máy test: CPU, GPU, RAM, OS, phiên bản CUDA / GPU Driver.
- *(Khuyến khích)* Dự đoán hiệu năng trên cấu hình chuẩn: **Intel Core i9 Gen 12th + NVIDIA RTX 3080 Ti** (kèm căn cứ/phương pháp quy đổi).
- Khi đo **Precision** và **Recall**: Phải quy định rõ tiêu chuẩn Ground Truth (GT), ngưỡng IoU, Confidence Threshold và công thức tính.
- Đính kèm đầy đủ script hoặc file notebook đo lường.
- Đề xuất giải pháp cải thiện các chỉ số còn yếu dưới góc độ: **Chi phí**, **Thời gian triển khai** và **Hiệu quả kỳ vọng**.
- Lựa chọn giải pháp phù hợp với bài toán: Fine-tuning, Domain Adaptation, Data Augmentation, Synthetic Data, NMS Tuning, Temporal Smoothing, Heuristic Filter, Tracker Parameter Tuning, Cascade Structure, Knowledge Distillation...
- *Lưu ý riêng cho A4:* Đánh giá trọng tâm vào tính hiệu quả khi đưa vào huấn luyện mô hình thay vì chỉ đo Precision/Recall đơn thuần.

---

## 5. Yêu Cầu Chi Tiết Từng Bài Tập

### A1. Cải Thiện Hiệu Suất Phát Hiện Hỏa Hoạn
- **Mục tiêu:** Đo lường và cải thiện hiệu suất mô hình phát hiện hỏa hoạn (lửa) hoặc khói trong video.
- **Yêu cầu thực hiện:**
  1. Xác định phân đoạn có hỏa hoạn hoặc khói.
  2. Áp dụng mô hình và giải thích lý do lựa chọn.
  3. Đo lường Precision, Recall.
  4. Đo lường FPS suy luận, % GPU Utilization, Memory Footprint.
  5. Phân tích các ca báo động giả (*False Positive*) và bỏ sót (*False Negative*).
  6. So sánh hiệu năng trước/sau cải thiện (hoặc lập kế hoạch cải thiện chi tiết).
- **Gợi ý hướng cải thiện:** Tinh chỉnh Confidence Threshold, áp dụng Temporal Smoothing, đánh giá sự kiện qua chuỗi khung hình liên tiếp, phân tích môi trường dễ gây nhiễu, fine-tuning hoặc bổ sung dữ liệu đặc thù.

---

### A2. Cải Thiện Hiệu Suất Phát Hiện Hành Vi
- **Mục tiêu:** Đo lường và cải thiện hiệu suất phát hiện một hành vi/hành động cụ thể trong video (hành vi cụ thể tùy thuộc vào dữ liệu được cung cấp).
- **Yêu cầu thực hiện:**
  1. Định nghĩa rõ hành vi cần phát hiện.
  2. Áp dụng mô hình và giải thích lý do lựa chọn.
  3. So sánh kết quả dự đoán với phân đoạn diễn ra hành vi thực tế.
  4. Đo lường Precision, Recall cho từng hành vi.
  5. Đo lường FPS suy luận, % GPU Utilization, Memory Footprint.
  6. Phân tích nguyên nhân các trường hợp FP và FN.
  7. So sánh trước/sau khi cải thiện (hoặc đề xuất kế hoạch khả thi).
- **Gợi ý hướng cải thiện:** Đánh giá phân đoạn ngắn (clip-level), kết hợp Pose Estimation, Object Detection kết hợp hậu xử lý dựa trên luật (Rule-based), Temporal Smoothing, khai thác ngữ cảnh trước/sau sự kiện.

---

### A3. Cải Thiện Hiệu Suất Re-ID
- **Mục tiêu:** Duy trì ổn định ID cho cùng một đối tượng qua nhiều camera hoặc trong các bối cảnh khác nhau. Đánh giá năng lực liên tục phân biệt và nhận diện lại đối tượng thay vì chỉ phát hiện đơn thuần.
- **Đối tượng:** Con người hoặc Phương tiện xe cộ.
- **Yêu cầu thực hiện:**
  1. Áp dụng mô hình Object Detection.
  2. Áp dụng mô hình Tracking hoặc Re-ID.
  3. Xác minh tính nhất quán của ID gán cho cùng một đối tượng.
  4. Thống kê tổng số lượng ID được khởi tạo.
  5. Đo lường số lần chuyển đổi ID (*ID Switch*) hoặc tỷ lệ ID Switch mỗi phút.
  6. *(Khuyến khích)* Đo các chỉ số chuẩn: IDF1, MOTA, mAP, Rank-1 Accuracy.
  7. Đo lường FPS suy luận, % GPU Utilization, Memory Footprint.
  8. Trích xuất hình ảnh/video minh họa các ca bị ID Switch và phân tích nguyên nhân.
  9. So sánh trước/sau khi cải thiện (hoặc đề xuất kế hoạch).
- **Gợi ý hướng cải thiện:** Tinh chỉnh Detection Threshold, tối ưu Tracking Parameters, thay thế Re-ID Embedding Model, kết hợp đặc trưng ngoại hình (Appearance) với chuyển động (Motion/Kalman Filter), kỹ thuật xử lý vật cản che khuất (Occlusion), giải pháp thích ứng góc nhìn và ánh sáng.

---

### A4. Tăng Cường Dữ Liệu Cho Lớp Hiếm (Rare Class)
- **Mục tiêu:** Áp dụng kỹ thuật Data Augmentation hiệu quả cho các lớp đối tượng có ít dữ liệu (ví dụ: xe nâng). Mục tiêu cốt lõi là tạo dữ liệu thực sự hữu ích cho việc huấn luyện, tránh tạo ảnh rác số lượng lớn.
- **Yêu cầu thực hiện:**
  1. Tìm kiếm và dẫn nguồn Dataset gốc công khai.
  2. Trình bày cấu trúc và định dạng dữ liệu gốc.
  3. Thống kê phân bố nhãn và bounding box.
  4. Phân tích cụ thể tình trạng thiếu hụt dữ liệu (Data Imbalance / Scarcity).
  5. Giải thích căn cứ lựa chọn kỹ thuật Augmentation.
  6. Trình bày ảnh ví dụ trực quan sau khi tăng cường.
  7. Đính kèm Source Code / Script sinh dữ liệu.
  8. Giải thích phương pháp bảo toàn/chuyển đổi nhãn (Bounding box consistency) trong quá trình biến đổi.
  9. Đưa ra căn cứ/lý lẽ chứng minh dữ liệu mới giúp cải thiện độ chính xác mô hình.
  10. *(Khuyến khích)* Thử nghiệm huấn luyện trên tập dữ liệu nhỏ (few-shot) trước và sau khi augment để so sánh.
  11. Đo lường thời gian sinh dữ liệu, mức chiếm dụng CPU, GPU, RAM.
- **Lưu ý:** Trừ điểm đối với các phương pháp áp dụng filter cơ bản hàng loạt, làm hỏng/lệch nhãn, hình ảnh quá phi thực tế hoặc biến dạng đối tượng nghiêm trọng.

---

## 6. Tiêu Chí Đánh Giá (Rubric)

| Hạng mục đánh giá | Trọng số |
| :--- | :---: |
| Mức độ hiểu bài tập | **15%** |
| Tính phù hợp của việc lựa chọn model | **15%** |
| Tính chính xác của phương pháp đo lường | **20%** |
| Tính thực tế của cách tiếp cận cải thiện hiệu suất | **20%** |
| Chiều sâu của phân tích kết quả | **10%** |
| Tính tái lập của Code và Notebook (Reproducibility) | **10%** |
| Quá trình ứng dụng AI và tự kiểm chứng | **10%** |
| **TỔNG CỘNG** | **100%** |

---

*Tài nguyên đính kèm:* `Video_AI.zip`  
*Chúc bạn tự tin làm bài và đạt kết quả cao nhất! ORBRO rất mong chờ được đón nhận những góc nhìn và giải pháp đột phá từ bạn.*
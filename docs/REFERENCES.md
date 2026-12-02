# References & Public Sources

Danh mục toàn bộ tài liệu nghiên cứu, mã nguồn mở, tập dữ liệu công khai, trọng số pretrained và thông số kỹ thuật phần cứng được trích dẫn trong dự án. Tất cả đều là nguồn công khai có thể xác minh.

*Ngày truy cập kiểm chứng gần nhất (Access Date): **2026-12-02***

---

## 1. Mô Hình, Kiến Trúc & Trọng Số Pretrained Công Khai (Models, Papers & Public Checkpoints)

1. **Ultralytics YOLO11 Documentation & Architecture Specs** (C3k2, C2PSA, COCO benchmarks, parameter & FLOPs counts)
   - URL: https://docs.ultralytics.com/models/yolo11/
   - Repository: https://github.com/ultralytics/ultralytics
   - Accessed: 2026-12-02

2. **Ultralytics YOLOv8 Documentation & Benchmarks**
   - URL: https://docs.ultralytics.com/models/yolov8/
   - Accessed: 2026-12-02

3. **DETRs Beat YOLOs on Real-time Object Detection (RT-DETR)** — Yian Zhao, Wenyu Lv, Shangliang Xu, Jinman Wei, Guanzhong Wang, Qingqing Dang, Yi Liu, Jie Chen (CVPR 2024)
   - Paper (arXiv): https://arxiv.org/abs/2304.08069
   - Ultralytics Integration Docs: https://docs.ultralytics.com/models/rtdetr/
   - Accessed: 2026-12-02

4. **Public Checkpoint — YOLOv8n Fire & Smoke (`rabahdev/fire-smoke-yolov8n`)** *(Candidate 1 Baseline — 3.01M params, trained on D-Fire)*
   - Hugging Face Repository: https://huggingface.co/rabahdev/fire-smoke-yolov8n
   - Direct File (`best.pt`, Commit `13017fe8`, SHA-256 `b91633799ceb052c...`): https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/main/best.pt
   - Accessed: 2026-12-02

5. **Public Checkpoint — YOLOv11s Fire & Smoke (`leeyunjai/yolo11-firedetect`)** *(Candidate 2 Selected Primary Model — 9.43M params, C3k2 + C2PSA)*
   - Hugging Face Repository: https://huggingface.co/leeyunjai/yolo11-firedetect
   - Direct File (`firedetect-11s.pt`, Commit `090608b4`, SHA-256 `3009bc8cdc81d879...`): https://huggingface.co/leeyunjai/yolo11-firedetect/resolve/main/firedetect-11s.pt
   - Accessed: 2026-12-02

6. **Public Checkpoint — RT-DETR-l Fire & Smoke (`seawsurf/fire_rtdetr`)** *(Candidate 3 Transformer Comparator — 32.81M params)*
   - Hugging Face Repository: https://huggingface.co/seawsurf/fire_rtdetr
   - Direct File (`fire_rtdetr.pt`, Commit `fc74f1ce`, SHA-256 `b6094c90a37cfefc...`): https://huggingface.co/seawsurf/fire_rtdetr/resolve/main/fire_rtdetr.pt
   - Accessed: 2026-12-02

7. **Soft-NMS — Improving Object Detection With One Line of Code** — Navaneeth Bodla, Bharat Singh, Rama Chellappa, Larry S. Davis (ICCV 2017)
   - Paper (arXiv): https://arxiv.org/abs/1704.04503
   - Accessed: 2026-12-02

8. **Slicing Aided Hyper Inference (SAHI): A Framework for Small Object Detection** — Fatih Cagatay Akyon, Sinan Onur Altinuc, Alptekin Temizel (ICIP 2022)
   - Paper (arXiv): https://arxiv.org/abs/2202.06934
   - Repository: https://github.com/obss/sahi
   - Accessed: 2026-12-02

---

## 2. Nghiên Cứu & Tập Dữ Liệu Công Khai Về Cháy / Khói (Fire & Smoke Datasets & Methods)

9. **D-Fire Dataset: An Image Dataset for Fire and Smoke Detection** — Pedro Vinícius Almeida Borges de Venâncio, Adriano Chaves Lisboa, Adriano Vilela Barbosa (*Neural Computing and Applications*, 2022)
   - Repository: https://github.com/gaiasd/DFireDataset
   - Paper (Springer): https://link.springer.com/article/10.1007/s00521-022-07467-z
   - Accessed: 2026-12-02

10. **FASDD: An Open-Access 100,000-Level Flame and Smoke Detection Dataset for Deep Learning in Fire Detection** — Mingyu Wang et al. (*Earth System Science Data*, 2024)
    - Paper: https://essd.copernicus.org/articles/16/3435/2024/
    - Dataset (Science Data Bank): https://www.scidb.cn/en/detail?dataSetId=ce9798718e3d420092623c2470907419
    - Accessed: 2026-12-02

11. **Fire Detection Using Color and Motion Information (YCbCr Chromaticity Rules)** — Turgay Çelik, Hasan Demirel (*Fire Safety Journal*, Vol. 44, Issue 2, 2009)
    - DOI / URL: https://doi.org/10.1016/j.firesaf.2008.05.005
    - Accessed: 2026-12-02

12. **BoWFire Dataset (Best of Both Worlds Fire Detection — Hard Negatives like Sunsets & Orange Objects)** — Daniel Y. T. Chino et al. (SIBGRAPI 2015)
    - URL: https://bitbucket.org/gbdi/bowfire-dataset/
    - Accessed: 2026-12-02

---

## 3. Thư Viện Phần Mềm & Công Cụ Đo Lường (Libraries & Benchmarking Tools)

13. **PyTorch (CUDA Memory Management & Synchronization API)**
    - URL: https://pytorch.org/docs/stable/notes/cuda.html
    - Accessed: 2026-12-02

14. **OpenCV (Open Source Computer Vision Library)**
    - URL: https://docs.opencv.org/4.x/
    - Accessed: 2026-12-02

15. **NVIDIA Management Library (NVML / `nvidia-ml-py`)** — Đo GPU Utilization & Process VRAM
    - URL: https://pypi.org/project/nvidia-ml-py/
    - Accessed: 2026-12-02

16. **psutil (Cross-Platform Process and System Utilities)** — Đo System RAM RSS & CPU Usage
    - URL: https://psutil.readthedocs.io/en/latest/
    - Accessed: 2026-12-02

---

## 4. Thông Số Phần Cứng Tham Chiếu (Reference Hardware Specifications)

17. **NVIDIA GeForce RTX 3080 Ti Official Specifications** (Ampere GA102, 10,240 CUDA Cores, 12 GB GDDR6X, 912 GB/s, ~34.1 TFLOPS FP32)
    - NVIDIA Specs: https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3080-3080ti/
    - TechPowerUp GPU Database: https://www.techpowerup.com/gpu-specs/geforce-rtx-3080-ti.c3735
    - Accessed: 2026-12-02

18. **NVIDIA Video Codec SDK — NVDEC Support Matrix (H.264 / HEVC Hardware Decode)**
    - URL: https://developer.nvidia.com/video-encode-and-decode-gpu-support-matrix-new
    - Accessed: 2026-12-02

19. **Intel Core i9-12900K (12th Gen) Processor Specifications**
    - URL: https://www.intel.com/content/www/us/en/products/sku/134599/intel-core-i912900k-processor-30m-cache-up-to-5-20-ghz/specifications.html
    - Accessed: 2026-12-02

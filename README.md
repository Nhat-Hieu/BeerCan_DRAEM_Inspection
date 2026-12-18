# BeerCan DRAEM - Automated Visual Inspection System

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20Accelerated-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Ultralytics YOLO](https://img.shields.io/badge/YOLO-Ultralytics-00FFFF)](https://github.com/ultralytics/ultralytics)
[![ESP8266](https://img.shields.io/badge/Hardware-ESP8266%20%7C%20MG996R-E7352C)](https://www.espressif.com/)

Hệ thống kiểm tra ngoại quan chất lượng lon bia rỗng tự động ứng dụng phương pháp **phát hiện bất thường không giám sát (Unsupervised Anomaly Detection)** dựa trên học sâu, bao gồm:
1. **Nghiên cứu và đối sánh 3 kiến trúc học sâu** (`DRAEM`, `SK-RD4AD`, `PatchCore`) trên bộ dữ liệu 1.334 ảnh thực tế từ dây chuyền nhà máy (`src_colab/`).
2. **Thiết kế và triển khai mô hình băng chuyền mini** tích hợp camera IP Imou, cảm biến quang E18-D80NK, vi điều khiển ESP8266, cơ cấu cần định vị kiêm tay gạt Servo MG996R và giao diện Web Dashboard thời gian thực.

---

## 1. Tính Năng Nổi Bật

- **Định vị hai giai đoạn (YOLO + Hough Circle Gradient):** Tự động phát hiện lon bia trên băng chuyền, xác định tâm và bán kính vành lon, cắt tròn ROI chuẩn kích thước `256 × 256` và phủ nền đen loại bỏ nhiễu cơ khí.
- **Phát hiện bất thường không giám sát với DRAEM:** Chỉ huấn luyện trên ảnh lon đạt chuẩn (`OK`), kết hợp mạng tái tạo (Reconstructive Sub-network) và mạng phân biệt (Discriminative Sub-network) để nhận diện vết móp, trầy xước, biến dạng và xuất bản đồ nhiệt khoanh vùng lỗi cấp điểm ảnh.
- **Ngưỡng công nghiệp khóa cứng:** Điểm bất thường (Anomaly Score) được so sánh với ngưỡng khóa cứng từ tập Validation (`τ_frozen = 0.1984`, bách phân vị thứ 98 trên tập Val-OK) để phân loại `OK` / `NG`.
- **Cơ cấu Servo MG996R chức năng kép:** ESP8266 điều khiển Servo MG996R (`GPIO5 / D1`) thực hiện hai nhiệm vụ: (i) xoay hai giai đoạn (`0° → 140°` nhanh, `140° → 180°` chậm) hãm dừng định vị lon đúng tâm camera, và (ii) vung gạt loại bỏ lon `NG` sau thời gian trễ hiệu chuẩn `900 ms`.
- **Web Dashboard thời gian thực:** Giao diện giám sát tại cổng `5004`, hiển thị luồng video RTSP trực tiếp, kết quả kiểm tra, ảnh Heatmap, thống kê sản lượng và quản lý phiên kiểm định.
- **Lưu trữ & Truy xuất nguồn gốc:** Ghi nhật ký kiểm tra vào SQLite (`results/inspection_database.db`), tệp `.jsonl` và hỗ trợ xuất báo cáo `.csv`.

---

## 2. Kiến Trúc Hệ Thống

```text
 [ Camera IP Imou RTSP ]
            │
            ▼ (Luồng video RTSP)
┌────────────────────────────────────────────────────────────────┐
│                       BACKEND (Python)                         │
│                                                                │
│  [1. CameraService]  ──> Đọc luồng RTSP thời gian thực         │
│  [2. YOLODetector]   ──> Định vị lon & cắt tròn Hough Circle   │
│  [3. DRAEM Model]    ──> Tái tạo ảnh & tính bản đồ bất thường  │
│  [4. Classifier]     ──> So sánh Score với ngưỡng τ = 0.1984   │
│  [5. ImageLogger]    ──> Lưu ảnh gốc, ROI & Heatmap            │
│  [6. DatabaseManager]──> Lưu lịch sử vào SQLite & xuất CSV     │
└────────────────────────────────────────────────────────────────┘
       │                                           │
       ▼ (TCP Socket: OK / NG)                     ▼ (WebSocket & REST API)
┌────────────────────────────────┐        ┌────────────────────────────┐
│      PHẦN CỨNG BĂNG CHUYỀN     │        │  GIAO DIỆN WEB DASHBOARD   │
│  ESP8266 NodeMCU (Port 12345)  │        │  (http://localhost:5004)   │
│  - IR E18-D80NK : GPIO14 (D5)  │        │  - Video Stream trực tiếp  │
│  - Servo MG996R : GPIO5  (D1)  │        │  - Điểm Score & Heatmap    │
│  - Driver STEP  : GPIO12 (D6)  │        │  - Điều khiển & Xuất CSV   │
└────────────────────────────────┘        └────────────────────────────┘
```

---

## 3. Kết Quả Thực Nghiệm Tóm Tắt

### 3.1. Đối sánh 3 mô hình trên dữ liệu nhà máy (`1.334 ảnh`: `1.006` Train OK | `100` Val | `228` Test cân bằng, GPU Tesla T4)

| Tiêu chí | DRAEM | SK-RD4AD | PatchCore |
|---|---:|---:|---:|
| Ngưỡng `τ_frozen` (Val-OK P98) | `0,206511` | `0,036213` | `0,061795` |
| Accuracy [95% Wilson CI] | `92,11%` [87,9–94,9] | `90,79%` [86,3–93,9] | `95,18%` [91,6–97,3] |
| Recall [95% Wilson CI] | `84,21%` [76,4–89,8] | `84,21%` [76,4–89,8] | `96,49%` [91,3–98,6] |
| Specificity [95% Wilson CI] | `100,00%` [96,7–100,0] | `97,37%` [92,5–99,1] | `93,86%` [87,9–97,0] |
| FPR trên tập Test | `0,00%` (0/114) | `2,63%` (3/114) | `6,14%` (7/114) |
| AUROC [95% Bootstrap CI] | `0,9685` [0,944–0,988] | `0,9828` [0,967–0,994] | `0,9958` [0,990–0,999] |
| Độ trễ / Tốc độ (Batch = 1) | `20,0 ms` (`49,9 FPS`) | `31,4 ms` (`31,8 FPS`) | `196,8 ms` (`5,1 FPS`) |
| Quy mô / Bộ nhớ | `15,53M` (~62 MB) | `161,08M` | ResNet-50 + `1,29 GB VRAM` |

> **Cơ sở lựa chọn:** DRAEM được chọn triển khai trên băng chuyền mini nhờ tốc độ suy luận nhanh nhất (nhanh hơn 9,8 lần so với PatchCore), kiến trúc gọn nhẹ nhất (`15,53 triệu` tham số) và không phát sinh báo nhầm (`FPR = 0,00%`).

### 3.2. Kết quả triển khai trên mô hình băng chuyền mini (`DRAEM_T11_3TAP.ipynb`)
- **Bộ dữ liệu băng chuyền:** `349` ảnh gốc (`299 OK`, `50 NG`) → chia 3 tập: `209 OK × 10 = 2.090` Train | `69` Val (`44 OK + 25 NG`) | `71` Test (`46 OK + 25 NG`).
- **Tập kiểm thử tĩnh (`71` ảnh, `τ_frozen = 0,1984`):** Accuracy `98,59%` (70/71), Recall `100,00%` (25/25), Specificity `97,83%` (45/46), AUROC `100,00%`.
- **Kiểm định vận hành trực tuyến (`100` lượt lon vật lý: `50 OK`, `50 NG`):** Độ chính xác `93,00%` (`46/50 OK`, `47/50 NG`, F1 = `0,9307`); thời gian xử lý ảnh & suy luận AI `≈ 175–190 ms/lon`.

---

## 4. Cấu Trúc Thư Mục

```text
BeerCan_DRAEM_Inspection/
├── main.py                      # Entry point chính: Khởi động FastAPI Server & Pipeline kiểm tra
├── cap.py                       # Công cụ chụp ảnh thu thập mẫu dataset từ camera
├── cap.bat / cap.ps1            # Phím tắt chạy nhanh công cụ chụp ảnh
├── prepare_dataset.py           # Chia 3 tập Train/Val/Test, cắt tròn & tăng cường x10 cho DRAEM
├── config.yaml                  # Cấu hình hệ thống (Camera RTSP, DRAEM, YOLO, ESP, Server)
├── requirements.txt             # Danh sách thư viện Python phụ thuộc
├── HUONG_DAN_CHAY.md            # Hướng dẫn cài đặt và vận hành chi tiết
├── README.md                    # Tài liệu tổng quan dự án
│
├── src/                         # Các module dịch vụ lõi của hệ thống băng chuyền
│   ├── __init__.py
│   ├── camera_service.py        # Quản lý luồng RTSP và bộ đệm khung hình
│   ├── detector.py              # Phát hiện lon (YOLO) & cắt tròn Hough Circle Gradient
│   ├── draem_model.py           # Kiến trúc mạng DRAEM (Reconstructive & Discriminative)
│   ├── classifier.py            # Phân loại OK / NG và quản lý bộ đếm
│   ├── conveyor_controller.py   # Giao tiếp TCP Socket với ESP8266
│   ├── db_manager.py            # Quản lý cơ sở dữ liệu SQLite và xuất CSV
│   └── image_logger.py          # Lưu ảnh chụp kiểm tra, ROI và bản đồ nhiệt Heatmap
│
├── static/                      # Giao diện Web Dashboard (HTML / JS / CSS)
│   ├── index.html
│   ├── app.js
│   └── style.css
│
├── esp_firmware/                # Firmware nạp cho vi điều khiển NodeMCU ESP8266
│   └── test1/test1.ino          # Firmware chính thức (MG996R 2 giai đoạn, trễ gạt 900 ms)
│
├── src_colab/                   # Notebooks đối sánh 3 mô hình trên dữ liệu nhà máy (Chương 2)
│   ├── DRAEM_H.ipynb            # Huấn luyện & đánh giá DRAEM (FULLDATA_CLEAN)
│   ├── SK_RD4AD_H.ipynb         # Huấn luyện & đánh giá SK-RD4AD (FULLDATA_CLEAN)
│   └── PatchCore_H.ipynb        # Xây dựng Coreset & đánh giá PatchCore (FULLDATA_CLEAN)
│
├── notebooks/                   # Notebook huấn luyện DRAEM cho băng chuyền mini (Chương 3)
│   └── DRAEM_T11_3TAP.ipynb     # Huấn luyện 40 epochs trên 3 tập & khóa ngưỡng τ = 0.1984
│
└── docs/                        # Tài liệu thiết kế kỹ thuật và phần cứng
    ├── ANOMALY_MODELS_INTEGRATION.md
    ├── KIEN_TRUC_HE_THONG.md
    └── PHAN_CUNG_ESP8266.md
```

> **Lưu ý:** Các tệp trọng số mô hình (`models/draem_3.pth`, `models/weights.pt`), dữ liệu ảnh (`FULLDATA_CLEAN/`, `dataset/`, `dataset_labeled/`, `*.zip`), nhật ký vận hành (`captures/`, `results/`) và báo cáo Word (`*.docx`) được loại trừ khỏi Git theo `.gitignore`.

---

## 5. Dữ Liệu & Trọng Số Mô Hình

- **Dữ liệu nhà máy (Chương 2 - `FULLDATA_CLEAN.zip`, 1.334 ảnh):** [Tải từ Google Drive](https://drive.google.com/file/d/1_ZoXqPid0jSl9h_191LaOxMADdHG7PW7/view?usp=sharing)
- **Dữ liệu băng chuyền mini (Chương 3 - `dataset_labeled.zip`, đã chia 3 tập & tăng cường):** [Tải từ Google Drive](https://drive.google.com/file/d/10XjmTFO4R5oCXdC5rnAWsw7Yrrvmj3RM/view?usp=sharing)
- **Trọng số chạy băng chuyền:** Đặt hai tệp `draem_3.pth` (xuất từ `notebooks/DRAEM_T11_3TAP.ipynb`, kèm ngưỡng `0.1984`) và `weights.pt` (mô hình định vị lon YOLO) vào thư mục `models/` trước khi khởi chạy `main.py`.

---

## 6. Hướng Dẫn Cài Đặt & Chạy Nhanh

### 1. Yêu Cầu Môi Trường
- **Hệ điều hành:** Windows 10/11 hoặc Linux.
- **Python:** 3.10 hoặc 3.11.
- **GPU (Khuyến nghị):** NVIDIA GPU hỗ trợ CUDA (đã kiểm thử thực tế trên GTX 1650).

### 2. Cài Đặt Thư Viện
```bash
pip install -r requirements.txt
```

### 3. Cấu Hình Hệ Thống (`config.yaml`)
Kiểm tra lại thông số mạng nội bộ và đường dẫn model trong `config.yaml`:
```yaml
camera:
  rtsp_url: "rtsp://admin:password@192.168.1.20:554/cam/realmonitor?channel=1&subtype=0"
  inspect_delay: 0.18

esp:
  ip: "192.168.1.228"
  conveyor_port: 12345

draem:
  device: "cuda:0"
  model: "models/draem_3.pth"
  threshold: 0.1984

yolo:
  model: "models/weights.pt"
  confidence: 0.65
  device: "cuda:0"
  imgsz: 960

server:
  host: "0.0.0.0"
  port: 5004
```

### 4. Khởi Động Hệ Thống & Mở Dashboard
```bash
python main.py
```
Truy cập giao diện giám sát tại: **`http://localhost:5004`**

---

## 7. Huấn Luyện Lại Mô Hình Trên Google Colab

- **Đối sánh 3 thuật toán (Chương 2):** Mở lần lượt 3 notebook trong `src_colab/` (`DRAEM_H.ipynb`, `SK_RD4AD_H.ipynb`, `PatchCore_H.ipynb`) trên Google Colab GPU Tesla T4; code sẽ tự động tải `FULLDATA_CLEAN.zip` và chia dữ liệu đồng nhất theo `SEED = 42`.
- **Huấn luyện DRAEM cho băng chuyền mini (Chương 3):**
  1. Thu thập ảnh mới bằng `python cap.py` (OK) / `python cap.py ng` (NG) và chạy `python prepare_dataset.py` để tạo `dataset_labeled.zip`.
  2. Mở [`notebooks/DRAEM_T11_3TAP.ipynb`](notebooks/DRAEM_T11_3TAP.ipynb) trên Google Colab (GPU T4) và chạy toàn bộ notebook (40 epochs, tự động khóa ngưỡng `τ_frozen = 0.1984`).
  3. Đặt tệp trọng số sau huấn luyện vào `models/draem_3.pth` và cập nhật `threshold` trong `config.yaml`.

---

## 8. Tài Liệu Tham Khảo Thêm

- [Hướng dẫn vận hành chi tiết (HUONG_DAN_CHAY.md)](HUONG_DAN_CHAY.md)
- [Kiến trúc AI & Pipeline xử lý ảnh chi tiết (docs/KIEN_TRUC_HE_THONG.md)](docs/KIEN_TRUC_HE_THONG.md)
- [Sơ đồ đấu nối phần cứng & Hiệu chuẩn ESP8266 / MG996R (docs/PHAN_CUNG_ESP8266.md)](docs/PHAN_CUNG_ESP8266.md)

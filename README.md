# VN ALPR Traffic Counter

> Bộ khung cho đề tài **Xây dựng hệ thống nhận diện biển số xe Việt Nam và đếm lưu lượng giao thông theo thời gian thực**.

## Trạng thái

Hiện đã có đặc tả yêu cầu, cấu trúc thư mục, cấu hình mẫu và dashboard khởi tạo. Các module nhận diện, tracking, đếm xe và OCR sẽ được triển khai ở những bước tiếp theo.

## Yêu cầu môi trường

- Python 3.10 hoặc 3.11.
- Git.
- GPU NVIDIA là tùy chọn; bản CPU có thể dùng để phát triển và chạy video nhỏ.

## Cài đặt môi trường

Từ thư mục gốc dự án, tạo và kích hoạt virtual environment.

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

PyTorch/CUDA và PaddlePaddle phụ thuộc hệ điều hành, phiên bản Python, GPU và CUDA. Cài chúng theo hướng dẫn chính thức phù hợp với máy trước khi bật suy luận GPU hoặc OCR PaddleOCR. Xem [Ultralytics Quickstart](https://docs.ultralytics.com/quickstart/) và [PaddleOCR Installation](https://www.paddleocr.ai/main/en/version3.x/installation.html).

Để cài package PaddleOCR sau khi đã cài PaddlePaddle phù hợp, chạy `python -m pip install -r requirements-ocr.txt`. PaddlePaddle được tách riêng vì cần chọn đúng bản CPU/GPU cho máy.

## Chạy dashboard bộ khung

```bash
streamlit run app/dashboard.py
```

Dashboard hiện chỉ hiển thị cấu hình và trạng thái các trọng số; chưa xử lý video.

## Cấu hình

Chỉnh `configs/config.yaml` để khai báo:

- Nguồn vào: file video, chỉ số webcam hoặc URL RTSP.
- Đường dẫn trọng số phát hiện xe, biển số và OCR.
- Ngưỡng confidence, kích thước ảnh và thiết bị chạy.
- Vị trí vạch đếm, nhãn hướng và cách đếm.
- Thư mục đầu ra và cơ sở dữ liệu.

## Dataset phát hiện biển số Roboflow

Dataset `Car_Numbers` được giải nén ở `data/processed/plate_roboflow/`. Bộ dữ liệu có một lớp biển số và giữ các split `train`, `valid`, `test` do Roboflow cung cấp. `data.yaml` tại thư mục gốc dataset đã được chỉnh đường dẫn tương đối để dùng trực tiếp trong dự án; dữ liệu ảnh/nhãn được giữ local và không commit.

Chạy fine-tune YOLOv8 nano sau khi đã cài PyTorch phù hợp với GPU/CPU:

```powershell
python scripts/train_plate_yolo.py
```

Script đọc tham số từ `configs/config.yaml`, lưu run trong `runs/detect/`, rồi chép `best.pt` sang `weights/plate_yolo.pt` để pipeline dùng làm model biển số. Có thể thay đổi số epoch, batch, image size và device trong cấu hình. Dữ liệu này chỉ dùng cho phát hiện vùng biển số; nó không có transcript để huấn luyện OCR. Xem `data/processed/plate_roboflow/README_SOURCE.md` để biết nguồn và giấy phép.

Không lưu thông tin đăng nhập RTSP hoặc dữ liệu nhạy cảm trong Git. Nên cung cấp URL RTSP qua biến môi trường khi module đọc luồng được triển khai.

## Cấu trúc dự án

```text
configs/                  Cấu hình ứng dụng
data/raw/                 Video/ảnh nguồn (không commit)
data/processed/           Dữ liệu đã xử lý, gán nhãn (không commit)
data/outputs/             Video kết quả, crop, log và cơ sở dữ liệu (không commit)
docs/                     Đặc tả yêu cầu
weights/                  Trọng số mô hình (không commit)
src/detectors/            Detector phương tiện và biển số
src/tracker/              Theo dõi đa đối tượng
src/counter/              Đếm giao cắt vạch
src/ocr/                  Tiền xử lý, nhận diện và hậu xử lý OCR
src/database/             Lưu trữ sự kiện
src/input/                Bộ đọc video/camera
src/visualization/        Vẽ kết quả lên khung hình
app/                      Dashboard Streamlit
scripts/                  Huấn luyện và đánh giá
```

## Lưu ý dữ liệu và trọng số

Các thư mục `data/` và `weights/` được giữ ngoài Git để tránh đưa video, biển số hoặc file model dung lượng lớn lên repository. Chỉ dùng dữ liệu có quyền sử dụng và xác định chính sách lưu trữ trước khi chạy trên camera thực tế.

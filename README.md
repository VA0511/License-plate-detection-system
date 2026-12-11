# VN ALPR Traffic Counter

> Bộ khung cho đề tài **Xây dựng hệ thống nhận diện biển số xe Việt Nam và đếm lưu lượng giao thông theo thời gian thực**.

## Trạng thái

Pipeline đã đủ các bước: đọc video/webcam/RTSP (`src/input`), phát hiện xe (`src/detectors/vehicle_detector.py`), tracking ByteTrack (`src/tracker`), đếm xe qua vạch ảo (`src/counter`), phát hiện biển số trong từng xe, gắn với Track ID (`src/detectors/plate_detector.py`), đọc biển số bằng PaddleOCR với chuẩn hóa biển Việt Nam và bỏ phiếu nhiều khung hình (`src/ocr`), lưu phiên, sự kiện, biển số và ảnh bằng chứng vào PostgreSQL (`src/database`), vẽ kết quả lên video (`src/visualization`), ghép tất cả trong `src/pipeline.py`, kèm dashboard Streamlit (`app/dashboard.py`). Phần còn lại là đánh giá trên video kiểm thử có nhãn (`scripts/evaluate.py`).

## Dashboard

```powershell
python -m streamlit run app/dashboard.py
```

Trình duyệt mở `http://localhost:8501`. Tab **Xử lý video**: chọn nguồn ở thanh bên trái (video trong `data/raw/`, tải video lên, webcam hoặc RTSP), kéo 4 thanh trượt để đặt vạch đếm trên khung hình xem trước và đặt tên hai chiều, chọn các bước (tìm biển, OCR, lưu database), bấm **Bắt đầu**; video có khung xe, biển số và bộ đếm hiển thị trực tiếp, bấm **Dừng** để dừng (phiên được lưu với trạng thái Đã dừng). Tab **Lịch sử & báo cáo**: các phiên đã lưu, thống kê theo chiều và loại xe, danh sách xe với biển số, ảnh đối chứng và nút tải CSV. Lần đầu bấm Bắt đầu, mô hình được nạp (khoảng 30 giây), các lần sau dùng lại. Đặt biến môi trường `ALPR_CONFIG` để dùng file cấu hình khác (ví dụ mỗi camera một file).

## Chạy bằng dòng lệnh

```powershell
python scripts/prepare_vehicle_model.py          # chép YOLOv8n (COCO: motorcycle, car, bus, truck) vào weights/vehicle_yolo.pt
python scripts/run_pipeline.py --source data/raw/<video>.mp4
```

Script ghi video có khung xe, Track ID, biển số, vạch đếm và bộ đếm vào `data/outputs/pipeline_output.mp4`, lưu phiên vào PostgreSQL, rồi in số xe theo chiều, loại xe và biển số của từng xe đã đếm. Thêm `--show` để xem trực tiếp (phím `q` để dừng), `--max-frames N` để chạy ngắn, `--no-ocr` để chỉ tìm biển mà không đọc, `--no-plates` để bỏ cả tìm biển và OCR, `--no-db` để không ghi database, `--crops-dir <thư mục>` để lưu thêm ảnh biển rõ nhất của mọi xe. OCR cần cài PaddlePaddle và PaddleOCR (`python -m pip install paddlepaddle` rồi `python -m pip install -r requirements-ocr.txt`); lần chạy đầu tự tải model về `~/.paddlex/official_models`. Trên Windows cần bật hỗ trợ đường dẫn dài (`LongPathsEnabled`) trước khi cài. Các tham số tìm biển số (`plate_*`) nằm trong mục `inference` của `configs/config.yaml`. Vạch đếm và nhãn chiều chỉnh trong mục `counting` của `configs/config.yaml`; đi từ `line_start` tới `line_end`, xe đi từ bên trái sang bên phải vạch được tính là `direction_positive` (với vạch ngang vẽ từ trái sang phải: xe đi xuống trong khung hình).

## Cơ sở dữ liệu PostgreSQL

Sự kiện đếm xe và các phiên xử lý được lưu trong PostgreSQL (`src/database/`). Tạo database một lần bằng tài khoản `postgres` (psql sẽ hỏi mật khẩu `postgres`, rồi hỏi mật khẩu mới cho user `alpr`):

```powershell
& "<thư mục PostgreSQL>\bin\psql.exe" -h localhost -U postgres -d postgres -f src/database/create_database.sql
```

Sau đó đặt chuỗi kết nối vào biến môi trường (không ghi mật khẩu vào config hay Git), rồi mở lại terminal:

```powershell
[Environment]::SetEnvironmentVariable("ALPR_DATABASE_URL", "postgresql://alpr:<mật khẩu>@localhost:5432/<tên database>", "User")
```

Nếu mật khẩu có ký tự đặc biệt (`@ : / ? #` ...), cần mã hóa URL cho ký tự đó (ví dụ `@` thành `%40`). Tên database ở cuối URL phải đúng với database đã tạo. Bảng được định nghĩa trong `src/database/schema.sql` và được tự tạo khi chương trình kết nối.

Khi chạy `scripts/run_pipeline.py`, mỗi lần chạy là một dòng trong bảng `sessions` (kèm cấu hình đã dùng). Mỗi xe qua vạch được ghi ngay vào `events` với `plate_status = 'pending'`, rồi được cập nhật biển số đã bỏ phiếu (`confirmed` / `uncertain` / `unread`) khi track kết thúc. Ảnh khung hình lúc qua vạch, ảnh biển số và file CSV nằm trong `data/outputs/sessions/session_<id>/`. Nếu mất kết nối database giữa chừng, chương trình thử kết nối lại một lần, nếu vẫn lỗi thì ghi bản ghi vào `unsaved_events.jsonl` trong thư mục phiên và tiếp tục chạy. Thêm `--no-db` để chạy mà không ghi database.

Chạy kiểm thử (test PostgreSQL chạy trong schema tạm và tự xóa; bị bỏ qua nếu chưa đặt `ALPR_DATABASE_URL` hoặc `ALPR_TEST_DATABASE_URL`):

```powershell
python -m unittest discover -s tests -t . -v
```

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

# Phân tích và phục chế ảnh cũ

> Đề tài: **Xây dựng hệ thống phân tích và phục chế ảnh cũ**. Đặc tả yêu cầu: [docs/restoration-requirements.md](docs/restoration-requirements.md).
> Dự án được chuyển hướng từ đề tài nhận diện biển số và đếm xe (xem [docs/requirements.md](docs/requirements.md) và lịch sử Git).

## Trạng thái

- **Giai đoạn 1 (đã có):** phân tích ảnh và gợi ý bước phục chế; sửa vết xước (bộ phát hiện cổ điển + inpainting), khử nhiễu, cân bằng trắng, khôi phục tương phản, làm nét, tăng độ phân giải; dashboard Streamlit; lịch sử phục chế trong PostgreSQL; chế độ đánh giá bằng ảnh hư hỏng giả lập (PSNR/SSIM, IoU vết xước).
- **Giai đoạn 2 (đã có mô hình v2):** mô hình phân đoạn vết hỏng YOLOv8-seg tự huấn luyện trên dữ liệu giả lập + 32 cặp ảnh thật OpenPhoto, dùng mặc định ở bước sửa vết xước (vẫn chọn được bộ phát hiện cổ điển). Trên 40 ảnh thật chưa dùng khi huấn luyện: IoU 0,153 (cổ điển 0,137), vá nhầm 0,05% ảnh không hỏng (cổ điển 0,48%).
- **Giai đoạn 3 (dự kiến):** mô hình có sẵn cho tăng độ phân giải, phục hồi khuôn mặt, tô màu.

## Cài đặt

Python 3.10–3.12. Từ thư mục gốc dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Tăng độ phân giải bằng mô hình FSRCNN cần OpenCV bản contrib (`cv2.dnn_superres`) và file `FSRCNN_x2.pb`/`FSRCNN_x4.pb` trong `weights/restoration/`; nếu không có, hệ thống dùng nội suy Lanczos.

## Cơ sở dữ liệu PostgreSQL (lịch sử phục chế)

Bảng `restoration_jobs` được tạo tự động khi kết nối. Trên máy mới, có thể tạo user và database bằng (psql hỏi mật khẩu `postgres`, rồi mật khẩu mới cho user `restorer`):

```powershell
& "<thư mục PostgreSQL>\bin\psql.exe" -h localhost -U postgres -d postgres -f src/restoration/create_database.sql
```

Đặt chuỗi kết nối vào biến môi trường (không ghi mật khẩu vào config hay Git), rồi đóng hẳn và mở lại VS Code/terminal:

```powershell
[Environment]::SetEnvironmentVariable("ALPR_DATABASE_URL", "postgresql://restorer:<mật khẩu>@localhost:5432/<tên database>", "User")
```

Tên database ở cuối URL phải trùng database thật. Mật khẩu có ký tự đặc biệt (`@ : / ? #`) cần mã hóa URL (ví dụ `@` → `%40`). Không đặt biến này thì dashboard vẫn chạy, chỉ không lưu lịch sử.

## Chạy dashboard

```powershell
python -m streamlit run app/dashboard.py
```

Mở `http://localhost:8501`. Tab **Phục chế ảnh**: tải ảnh lên hoặc chọn ảnh mẫu, xem kết quả phân tích và gợi ý, bật/tắt và chỉnh từng bước (với bước sửa vết xước, chọn **mô hình đã huấn luyện** hoặc **cổ điển** và xem trước vùng sẽ được vá; mô hình lấy từ `restoration.damage_detector.weights`, nếu thiếu file thì tự dùng bộ cổ điển), bấm **Phục chế**, so sánh trước/sau và từng bước, tải ảnh PNG. Bật **Tạo hư hỏng giả lập** để làm hỏng ảnh có kiểm soát và đo PSNR/SSIM so với ảnh gốc. Tab **Lịch sử**: xem lại, tải về, xóa các lượt đã lưu, tải CSV. Đặt biến môi trường `ALPR_CONFIG` để dùng file cấu hình khác. Có thể đặt ảnh mẫu riêng vào `data/samples/`.

Các tham số mặc định và ngưỡng gợi ý nằm trong mục `restoration` của [configs/config.yaml](configs/config.yaml).

## Huấn luyện mô hình vết xước (giai đoạn 2)

1. Sinh dữ liệu YOLOv8-seg từ ảnh sạch (tự bỏ ảnh trông đã cũ, chia train/valid/test theo người hoặc theo ảnh gốc, mỗi vết xước một polygon):

   ```powershell
   python scripts/make_damage_dataset.py --source data/processed/vn_faces_roboflow --zip
   ```

2. (Tùy chọn) Thêm cặp ảnh hỏng/ảnh gốc từ OpenPhoto Restore (Hugging Face, CC BY 4.0). Chỉ tải số cặp cần dùng qua API, mặt nạ hư hỏng được suy ra từ từng cặp; không commit hay phân phối lại các ảnh này:

   ```powershell
   python scripts/import_openphoto.py --count 40 --zip
   ```

3. Đưa `data/processed/damage_seg.zip` (và `openphoto_restore.zip` nếu có) lên Google Drive, huấn luyện trên Colab (GPU):

   ```python
   !python scripts/train_damage_seg.py --device 0 --batch 16 --epochs 80 \
       --data data/processed/damage_seg/data.yaml data/processed/openphoto_restore/data.yaml
   ```

4. Chép `best.pt` về `weights/restoration/` (ví dụ `damage_seg_v3.pt`), so sánh với mô hình đang dùng trên ảnh thật chưa dùng khi huấn luyện:

   ```powershell
   python scripts/import_openphoto.py --offset 40 --count 40 --valid 0 --output data/processed/openphoto_test
   python scripts/evaluate_damage_model.py --dataset data/processed/openphoto_test `
       --weights weights/restoration/damage_seg_v2.pt weights/restoration/damage_seg_v3.pt
   ```

5. Nếu mô hình mới tốt hơn, sửa `restoration.damage_detector.weights` trong `configs/config.yaml` để dashboard dùng nó.

`scripts/flag_old_photos.py` liệt kê ảnh đen trắng/ngả nâu trong một thư mục để rà soát (dùng làm ảnh cũ thật khi đánh giá).

## Kiểm thử

```powershell
python -m unittest discover -s tests -t . -v
```

Test PostgreSQL chạy trong schema tạm rồi tự xóa; bị bỏ qua nếu chưa đặt `ALPR_DATABASE_URL` hoặc `ALPR_TEST_DATABASE_URL`.

## Cấu trúc dự án

```text
app/dashboard.py            Dashboard Streamlit
configs/config.yaml         Cấu hình (database, tham số và ngưỡng phục chế)
docs/                       Đặc tả yêu cầu
src/restoration/            Phân tích, các bước phục chế, pipeline, ảnh hỏng giả lập, chỉ số, lưu trữ, dữ liệu vết xước
scripts/                    Sinh dữ liệu, huấn luyện, rà soát ảnh cũ
tests/                      Kiểm thử
data/processed/             Dataset (không commit)
data/outputs/restoration/   Ảnh của các lượt phục chế đã lưu (không commit)
weights/restoration/        Trọng số mô hình (không commit)
```

## Dữ liệu và quyền riêng tư

Dataset `data/processed/vn_faces_roboflow/` (Vietnamese Face Dataset v2, Roboflow Universe, giấy phép CC BY 4.0 theo người đăng) chỉ dùng làm ảnh sạch để sinh dữ liệu giả lập; ảnh là người thật nên không dùng để nhận diện danh tính và không công bố rộng. Ảnh cá nhân tải lên dashboard được lưu cục bộ và xóa được trong tab Lịch sử.

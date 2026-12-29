# Phân tích và phục chế ảnh cũ

> Đề tài: **Xây dựng hệ thống phân tích và phục chế ảnh cũ**. Đặc tả yêu cầu: [docs/restoration-requirements.md](docs/restoration-requirements.md).
> Dự án được chuyển hướng từ đề tài nhận diện biển số và đếm xe (xem lịch sử Git).

## Trạng thái

- **Giai đoạn 1 (đã có):** phân tích ảnh và gợi ý bước phục chế; sửa vết xước (bộ phát hiện cổ điển + inpainting), khử nhiễu, cân bằng trắng, khôi phục tương phản, làm nét, tăng độ phân giải; dashboard Streamlit; lịch sử phục chế trong PostgreSQL; chế độ đánh giá bằng ảnh hư hỏng giả lập (PSNR/SSIM, IoU vết xước).
- **Giai đoạn 2 (đã có mô hình v2):** mô hình phân đoạn vết hỏng YOLOv8-seg tự huấn luyện trên dữ liệu giả lập + 32 cặp ảnh thật OpenPhoto, dùng ở bước sửa vết xước cùng với U-Net tìm vết xước (bắt vết xước thẳng, mảnh và bụi mà U-Net bỏ sót). Trên 40 ảnh thật chưa dùng khi huấn luyện: IoU 0,153 (cổ điển 0,137), vá nhầm 0,05% ảnh không hỏng (cổ điển 0,48%).
- **Giai đoạn 3 (đã có một phần):** mô hình phục chế ảnh cũ huấn luyện sẵn, giai đoạn 1–2: U-Net tìm vết xước và mạng VAE + ánh xạ phục chế toàn ảnh (lấp vết xước, giảm nhiễu/mờ/phai). Ở bước sửa vết xước, lựa chọn **Mô hình đã huấn luyện** = U-Net + damage_seg_v2 tìm vết hỏng, vá bằng Telea (mặc định) hoặc mạng phục chế. Chưa có: phục hồi khuôn mặt, tô màu, tăng độ phân giải bằng mô hình.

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

Mở `http://localhost:8501`. Tab **Phục chế ảnh**: tải ảnh lên hoặc chọn ảnh mẫu, xem kết quả phân tích và gợi ý, bật/tắt và chỉnh từng bước (bước sửa vết xước được bật sẵn khi mô hình thấy vết hỏng chiếm trên 2% ảnh; chọn **mô hình đã huấn luyện** hoặc **cổ điển**, xem trước vùng sẽ được vá (đỏ), chọn cách vá Telea / Navier-Stokes / mạng phục chế (chậm); nếu thiếu file mô hình thì tự dùng bộ cổ điển), bấm **Phục chế**, so sánh trước/sau và từng bước, tải ảnh PNG. Bật **Tạo hư hỏng giả lập** để làm hỏng ảnh có kiểm soát và đo PSNR/SSIM so với ảnh gốc. Tab **Lịch sử**: xem lại, tải về, xóa các lượt đã lưu, tải CSV. Đặt biến môi trường `ALPR_CONFIG` để dùng file cấu hình khác. Có thể đặt ảnh mẫu riêng vào `data/samples/`.

Các tham số mặc định và ngưỡng gợi ý nằm trong mục `restoration` của [configs/config.yaml](configs/config.yaml).

## Chạy bằng Docker

Chạy dashboard cùng PostgreSQL (lịch sử phục chế) bằng Docker Compose, chỉ dùng CPU:

```powershell
Copy-Item .env.example .env        # rồi sửa POSTGRES_PASSWORD trong .env
docker compose up -d --build       # mở http://localhost:8501
docker compose logs -f app         # xem log
docker compose down                # dừng (thêm -v để xoá cả dữ liệu PostgreSQL)
```

Image không chứa trọng số mô hình. `./weights` được gắn vào container (chỉ đọc), nên cần tải trọng số trên máy trước (xem mục dưới); thiếu trọng số thì dashboard dùng bộ phát hiện cổ điển. Ảnh của các lượt đã lưu nằm ở `./data/outputs`, ảnh mẫu đặt ở `./data/samples`. Muốn đổi cổng thì đặt `APP_PORT` trong `.env`. Chạy test trong container: `docker compose exec app python -m unittest discover -s tests -t .`.

## Mô hình phục chế huấn luyện sẵn

Chỉ tải các file trọng số cần cho suy luận từ file phát hành 2 GB (đọc từng phần của file zip, không tải cả file, không tải thành phần khác), lưu float16 vào `weights/restoration/old_photo_model/`:

```powershell
python scripts/download_old_photo_model.py                 # mô hình vết xước, dashboard dùng (~690 MB tải về, ~220 MB lưu)
python scripts/download_old_photo_model.py --with-quality  # thêm mô hình cho ảnh không xước (tùy chọn, ~140 MB)
```

Kiến trúc mạng (chỉ phần suy luận) nằm trong `src/restoration/old_photo_model/networks.py`. Thiếu trọng số thì bước sửa vết xước dùng bộ phát hiện cổ điển, các bước khác chạy bình thường.

**Kết quả đo** (bằng script đánh giá nay đã gỡ khỏi dự án, còn trong lịch sử Git; ảnh hỏng có ảnh gốc sạch để so sánh: ảnh OpenPhoto chưa dùng khi huấn luyện và ảnh hỏng giả lập có vết xước, vết nứt gợn sóng, bụi, nhiễu, phai, ố vàng; "đã xoá" = phần sai lệch so với ảnh gốc trên vùng hỏng được xoá đi):

| Cách tìm + vá (12 ảnh) | Đã xoá | Thời gian/ảnh (CPU) |
|---|---|---|
| Cổ điển + Telea | 28% | 0,1 s |
| U-Net + Telea | 60% | 3 s |
| damage_seg_v2 + Telea | 59% | 2 s |
| **U-Net + damage_seg_v2 + Telea (mặc định)** | **71%** | 3 s |
| U-Net + mạng phục chế (1024 px) | 56% | 63 s |

Cả dashboard với các bước được gợi ý (20 ảnh): xoá 68% vết hỏng, SSIM so với ảnh gốc 0,774 → 0,842, khoảng 6 giây/ảnh. Hạn chế: chi tiết mảnh thật (cột buồm, dây, dây thừng) có thể bị coi là vết xước; vết hỏng lớn (mảng phai rộng) không vá được. Xem vùng đỏ trước khi phục chế và tắt bước sửa vết xước hoặc tăng ngưỡng khi cần.

## Triển khai lên Streamlit Community Cloud

- Main file: `app/dashboard.py`. Trong **Advanced settings** chọn Python **3.12** (bản đã kiểm thử).
- `packages.txt` cài `libgl1` mà OpenCV cần (không có thì lỗi `ImportError: libGL.so.1`).
- Thư mục `weights/` không có trong Git nên bản triển khai dùng bộ phát hiện vết xước cổ điển, và không có lịch sử nếu chưa đặt `ALPR_DATABASE_URL` trong **Secrets**. Ảnh người dùng tải lên được xử lý trên máy chủ của Streamlit.

## Huấn luyện mô hình vết xước (giai đoạn 2)

1. Sinh dữ liệu YOLOv8-seg từ ảnh sạch (tự bỏ ảnh trông đã cũ, chia train/valid/test theo người hoặc theo ảnh gốc, mỗi vết xước một polygon):

   ```powershell
   python scripts/make_damage_dataset.py --source <thư mục ảnh sạch> --zip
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

4. Chép `best.pt` về `weights/restoration/` (ví dụ `damage_seg_v3.pt`). So sánh chỉ số mask mAP50 cuối buổi huấn luyện với mô hình đang dùng.

5. Nếu mô hình mới tốt hơn, sửa `restoration.damage_detector.weights` trong `configs/config.yaml`; bước sửa vết xước dùng nó cùng U-Net tìm vết xước.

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
src/restoration/old_photo_model/  Mạng U-Net tìm vết xước + mạng phục chế (chỉ suy luận)
scripts/                    Sinh dữ liệu, huấn luyện, tải mô hình huấn luyện sẵn, đánh giá phục chế, rà soát ảnh cũ
tests/                      Kiểm thử
data/processed/             Dataset (không commit)
data/outputs/restoration/   Ảnh của các lượt phục chế đã lưu (không commit)
weights/restoration/        Trọng số mô hình (không commit)
```

## Dữ liệu và quyền riêng tư

Dataset `data/processed/damage_seg/` được sinh từ Vietnamese Face Dataset v2 (Roboflow Universe, giấy phép CC BY 4.0 theo người đăng; bản gốc đã xóa khỏi máy, nguồn ghi trong `README_SOURCE.md` của dataset); ảnh là người thật nên không dùng để nhận diện danh tính và không công bố rộng. Ảnh cá nhân tải lên dashboard được lưu cục bộ và xóa được trong tab Lịch sử.

## Thành phần bên thứ ba

Mô hình U-Net tìm vết xước và mạng phục chế trong `src/restoration/old_photo_model/` dựa trên mã và trọng số huấn luyện sẵn phát hành theo giấy phép MIT; giấy phép và thông báo bản quyền gốc nằm trong [src/restoration/old_photo_model/LICENSE](src/restoration/old_photo_model/LICENSE).

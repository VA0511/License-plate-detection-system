Đọc biển số bằng PaddleOCR có sẵn (không cần train), chuẩn hóa theo mẫu biển Việt Nam và bỏ phiếu nhiều khung hình.

- `preprocessor.py`: kiểm tra kích thước/độ nét crop, tách dòng (biển 1 dòng/2 dòng), cắt và làm thẳng từng dòng chữ.
- `plate_reader.py`: gọi model phát hiện chữ và nhận dạng chữ của PaddleOCR (tự tắt oneDNN nếu model lỗi).
- `postprocessor.py`: chuẩn hóa biển (giữ OCR gốc, chỉ sửa ký tự dễ nhầm khi vị trí bắt buộc là số/chữ và ghi lại mọi lần sửa), bỏ phiếu theo từng ký tự.
- `track_reader.py`: lên lịch OCR theo Track ID (mỗi N khung hình, bỏ crop kém, dừng khi đủ số lần đọc).

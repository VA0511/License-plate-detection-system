Lưu phiên xử lý và sự kiện đếm xe vào PostgreSQL, xuất CSV.

- `schema.sql`: định nghĩa bảng `sessions` và `events` (EventStorage tự áp dụng khi kết nối).
- `create_database.sql`: tạo user `alpr` và database `alpr_traffic` một lần (chạy bằng psql với tài khoản postgres).
- Chuỗi kết nối đọc từ biến môi trường `ALPR_DATABASE_URL`.

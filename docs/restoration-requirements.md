# Đặc tả yêu cầu hệ thống phân tích và phục chế ảnh cũ

**Đề tài (đề xuất):** Xây dựng hệ thống phân tích và phục chế ảnh cũ  
**Sinh viên:** Vũ Anh  
**Giảng viên hướng dẫn:** ThS. Bùi Quốc Trung  
**Phiên bản:** 0.1 – yêu cầu ban đầu

> Tài liệu này thay thế hướng xử lý video của đề tài nhận diện biển số (đặc tả cũ còn trong lịch sử Git) bằng hướng xử lý từng ảnh. Lý do đổi hướng: trên máy tham chiếu (Intel Core i5-8265U, không GPU) pipeline video chỉ đạt khoảng 0,5–1,5 FPS, không đủ để trình diễn trực tiếp; xử lý ảnh tĩnh cho phép mỗi ảnh mất vài giây mà vẫn dùng được. Các ngưỡng định lượng dưới đây là mục tiêu đề xuất, cần xác nhận lại sau khi có tập ảnh kiểm thử.

## 1. Mục tiêu

Xây dựng ứng dụng nhận một ảnh cũ hoặc ảnh chất lượng kém và:

1. Phân tích ảnh để biết ảnh đang gặp vấn đề gì (mờ, nhiễu, phai màu, ám màu, vết xước, độ phân giải thấp, ảnh đen trắng).
2. Gợi ý các bước phục chế phù hợp, có giải thích lý do.
3. Thực hiện từng bước phục chế; người dùng bật/tắt và chỉnh mức độ của từng bước.
4. Cho so sánh trước/sau, xem kết quả trung gian từng bước, tải ảnh kết quả.
5. Lưu lịch sử phục chế để xem lại và đánh giá.
6. Đánh giá chất lượng phục chế bằng số liệu trên tập ảnh hư hỏng giả lập (biết ảnh gốc).

## 2. Người dùng và kịch bản chính

- **Người dùng phổ thông:** tải ảnh gia đình cũ lên, chấp nhận các bước được gợi ý, so sánh trước/sau và tải ảnh đã phục chế.
- **Người nghiên cứu/đánh giá:** tạo ảnh hư hỏng giả lập có kiểm soát, so sánh các cấu hình, đo PSNR/SSIM, xuất kết quả.

Kịch bản điển hình: người dùng tải ảnh lên → hệ thống hiển thị kết quả phân tích và các bước gợi ý → người dùng chỉnh nếu cần → bấm Phục chế → xem ảnh trước/sau và kết quả từng bước → tải ảnh → phiên được lưu vào lịch sử.

## 3. Phạm vi

### Giai đoạn 1 – MVP (thuật toán xử lý ảnh cổ điển, chạy tốt trên CPU)

- Tải ảnh JPG, PNG, BMP, TIFF, WebP; ảnh lớn được thu nhỏ theo cấu hình trước khi xử lý.
- Phân tích ảnh: kích thước, ảnh xám/màu, độ nét, mức nhiễu, độ tương phản/phai màu, ám màu, ước lượng tỉ lệ vùng có vết xước.
- Các bước: phát hiện vết xước/đốm (tạo mặt nạ), vá vùng hư hỏng (inpainting), khử nhiễu, cân bằng trắng, khôi phục tương phản/màu phai, làm nét, tăng độ phân giải x2/x4.
- Dashboard: tải ảnh, phân tích, cấu hình bước, phục chế, so sánh trước/sau, kết quả từng bước, tải về, lịch sử.
- Lưu phiên phục chế vào PostgreSQL và ảnh vào thư mục đầu ra.
- Chế độ đánh giá: tạo ảnh hư hỏng giả lập, đo PSNR/SSIM và IoU mặt nạ.

### Giai đoạn 2 – mô hình tự huấn luyện

- Mô hình phân đoạn vùng hư hỏng (YOLOv8-seg) huấn luyện trên dữ liệu hư hỏng giả lập (vết xước, nếp gấp, vết ố, góc rách); thay bộ phát hiện cổ điển khi có trọng số. **Đã có:** `damage_seg_v2.pt` (giả lập + OpenPhoto), cấu hình tại `restoration.damage_detector`; dùng ở bước sửa vết xước cùng U-Net Microsoft (hợp hai mặt nạ: xoá 71% vết hỏng so với 60% khi dùng riêng).
- Vá vùng hư hỏng bằng mô hình học sâu (ví dụ LaMa) khi vùng hỏng lớn.

### Giai đoạn 3 – mô hình có sẵn (tùy chọn)

- **Đã có:** "Bringing Old Photos Back to Life" (Microsoft, MIT), giai đoạn 1–2 (tìm vết xước + phục chế toàn ảnh), U-Net tìm vết xước là một phần của lựa chọn "Mô hình đã huấn luyện" ở bước sửa vết xước; mạng phục chế là một cách vá (chậm); giao diện các bước giữ nguyên. Bước sửa vết xước được gợi ý khi các mô hình đánh dấu trên 2% ảnh. Trọng số tải riêng bằng `scripts/download_old_photo_model.py`, thiếu thì dùng bộ phát hiện cổ điển.

- Tăng độ phân giải bằng mô hình học sâu (Real-ESRGAN hoặc mô hình nhẹ hơn của OpenCV).
- Phục hồi khuôn mặt (ví dụ GFPGAN).
- Tô màu ảnh đen trắng.

### Chưa thuộc phạm vi

- Chỉnh sửa nội dung ảnh (xóa/thêm người, đổi phông nền).
- Xử lý video.
- Cam kết phục chế mọi loại hư hỏng; ảnh mất quá nhiều thông tin chỉ được cải thiện trong giới hạn.
- Nhận diện danh tính người trong ảnh.

## 4. Yêu cầu chức năng

| Mã | Yêu cầu |
|---|---|
| FR-01 | Người dùng tải lên một ảnh JPG/PNG/BMP/TIFF/WebP; hệ thống hiển thị kích thước và báo lỗi rõ ràng nếu không đọc được. |
| FR-02 | Hệ thống phân tích ảnh và hiển thị các chỉ số: kích thước, ảnh xám hay màu, độ nét, mức nhiễu ước lượng, độ tương phản, mức phai màu, độ lệch màu, tỉ lệ vùng nghi là vết xước. |
| FR-03 | Từ kết quả phân tích, hệ thống gợi ý các bước phục chế kèm lý do; các bước được gợi ý được bật sẵn. |
| FR-04 | Phát hiện vết xước/đốm tạo mặt nạ vùng hư hỏng; người dùng chỉnh độ nhạy và xem mặt nạ chồng lên ảnh. |
| FR-05 | Vá vùng hư hỏng theo mặt nạ (ít nhất hai phương pháp để so sánh). |
| FR-06 | Khử nhiễu với mức độ điều chỉnh được. |
| FR-07 | Cân bằng trắng và khôi phục tương phản/màu phai. |
| FR-08 | Làm nét với mức độ điều chỉnh được. |
| FR-09 | Tăng độ phân giải x2 hoặc x4 (dùng mô hình nếu có, nếu không dùng nội suy chất lượng cao). |
| FR-10 | Mỗi bước bật/tắt được, có tham số; các bước chạy theo thứ tự cố định hợp lý; ghi thời gian của từng bước. |
| FR-11 | Hiển thị ảnh trước/sau, kết quả trung gian của từng bước; tải ảnh kết quả dạng PNG. Ảnh gốc không bị ghi đè. |
| FR-12 | Lưu mỗi lần phục chế: ảnh gốc, ảnh kết quả, mặt nạ, kết quả phân tích, các bước và tham số, thời gian, chỉ số đánh giá (nếu có). |
| FR-13 | Xem lại, tải về và xóa các lần phục chế đã lưu. |
| FR-14 | Chế độ đánh giá: từ ảnh sạch tạo ảnh hư hỏng giả lập có kiểm soát (vết xước, nhiễu, mờ, phai màu, nén JPEG), biết trước mặt nạ và ảnh gốc; tính PSNR, SSIM trước/sau phục chế và IoU của mặt nạ phát hiện. |
| FR-15 | Xuất kết quả đánh giá ra CSV để so sánh các cấu hình. |

## 5. Yêu cầu phi chức năng

- Chạy được trên máy tham chiếu không GPU. Thời gian phục chế mục tiêu cho ảnh có cạnh dài ≤ 1600 px với các bước của giai đoạn 1: ≤ 10 giây khi máy cắm sạc. Mọi số đo thời gian phải ghi kèm cấu hình máy và trạng thái nguồn điện.
- Ảnh gốc không bao giờ bị sửa; mọi kết quả là file mới.
- Tham số mặc định, đường dẫn và ngưỡng nằm trong `configs/config.yaml`.
- Các bước phục chế là mô-đun độc lập, thêm mô hình mới không phải sửa giao diện.
- Lỗi đọc ảnh, thiếu trọng số mô hình, lỗi lưu trữ phải được báo rõ và ghi log; thiếu mô hình thì bước tương ứng bị vô hiệu hóa chứ không làm hỏng các bước khác.
- Ảnh cá nhân (có khuôn mặt) được lưu cục bộ, có chức năng xóa; không gửi ảnh ra dịch vụ bên ngoài.
- Mô hình có sẵn chỉ được dùng khi giấy phép cho phép mục đích của đề tài; giấy phép được ghi trong báo cáo.

## 6. Tiêu chí nghiệm thu đề xuất

| Nhóm | Cách đo | Mục tiêu đề xuất |
|---|---|---|
| Phục chế tổng thể | PSNR/SSIM của ảnh phục chế so với ảnh gốc, trên tập ≥ 100 ảnh hư hỏng giả lập, so với ảnh hư hỏng | Tăng trung bình ≥ 2 dB PSNR và ≥ 0,05 SSIM; báo cáo riêng từng loại hư hỏng |
| Phát hiện vết xước | IoU giữa mặt nạ phát hiện và mặt nạ thật trên tập giả lập | Cổ điển: báo cáo giá trị đạt được; mô hình tự huấn luyện (GĐ2): IoU ≥ 0,6 và tốt hơn cổ điển |
| Đóng góp từng bước | Bật/tắt từng bước và đo thay đổi PSNR/SSIM (ablation) | Có bảng so sánh cho mọi bước |
| Ảnh cũ thật | Đánh giá cảm nhận 1–5 điểm bởi ≥ 5 người trên ≥ 20 ảnh | Điểm sau phục chế cao hơn trước; báo cáo trung bình và độ lệch |
| Thời gian | Thời gian xử lý từng bước và tổng, ảnh ≤ 1600 px | ≤ 10 giây (GĐ1) trên máy tham chiếu cắm sạc |
| Lưu trữ | Kiểm tra bản ghi và file đã lưu | Đủ trường bắt buộc; xóa phiên xóa cả file |

Khi so sánh, luôn báo cáo theo từng ảnh và trên toàn tập, không chỉ giá trị trung bình gộp.

## 7. Quy tắc xử lý quan trọng

1. **Thứ tự bước cố định:** phát hiện và vá hư hỏng → khử nhiễu → cân bằng trắng → khôi phục tương phản → làm nét → tăng độ phân giải. Vá trước khi khử nhiễu để bộ khử nhiễu không làm nhòe vết xước vào ảnh; tăng độ phân giải sau cùng để không phóng to nhiễu.
2. **Không phá hủy:** mỗi bước nhận ảnh của bước trước và trả ảnh mới; giữ ảnh trung gian để hiển thị và đánh giá.
3. **Gợi ý có căn cứ:** mỗi gợi ý gắn với một chỉ số phân tích và ngưỡng trong cấu hình; người dùng luôn có quyền tắt.
4. **Ảnh giả lập có kiểm soát:** mỗi loại hư hỏng có tham số và hạt giống ngẫu nhiên để tạo lại đúng ảnh; mặt nạ vết xước được lưu cùng ảnh.
5. **Đánh giá công bằng:** ảnh dùng để chỉnh ngưỡng không được dùng để báo cáo kết quả cuối.

## 8. Tận dụng hệ thống nhận diện biển số

| Thành phần cũ | Dùng lại trong hệ thống mới |
|---|---|
| Dashboard Streamlit (tải tệp, xem kết quả, lịch sử, tải CSV) | Khung giao diện phục chế ảnh |
| Lưu trữ PostgreSQL (biến môi trường kết nối, schema tự áp dụng, xuất CSV) | Bảng lịch sử phục chế |
| Quy trình huấn luyện YOLO trên Colab (nay là `scripts/train_damage_seg.py`) | Huấn luyện YOLOv8-seg phát hiện vùng hư hỏng (GĐ2) |
| Mẫu "phát hiện vùng con rồi xử lý riêng" (biển số trong xe) | Phát hiện khuôn mặt rồi phục hồi riêng khuôn mặt (GĐ3) |
| Đo độ nét (nay trong `src/restoration/analysis.py`) | Chỉ số phân tích độ nét |
| PaddleOCR | Thước đo phụ cho ảnh tài liệu cũ: tỉ lệ đọc đúng trước/sau phục chế |
| Cấu hình YAML, cách tổ chức mô-đun và kiểm thử | Giữ nguyên cách làm |

Pipeline video, ByteTrack, đếm qua vạch và bỏ phiếu nhiều khung hình không dùng trong hệ thống mới và đã được xóa khỏi mã nguồn (vẫn còn trong lịch sử Git). Các phần dùng lại (đo độ nét, kết nối PostgreSQL, xử lý đường dẫn dataset khi huấn luyện) đã được chuyển vào `src/restoration/` và `scripts/train_damage_seg.py`.

## 9. Giả định và nội dung cần xác nhận

- Tập ảnh sạch dùng để tạo ảnh hư hỏng giả lập (nguồn, giấy phép, số lượng) cần chốt.
- Tập ảnh cũ thật để đánh giá cảm nhận cần được chủ ảnh đồng ý sử dụng.
- Việc có dùng mô hình có sẵn ở giai đoạn 3 phụ thuộc giấy phép và phần cứng (GPU giúp giảm thời gian đáng kể).
- Ngưỡng gợi ý bước phục chế được chỉnh trên một tập ảnh riêng, tách khỏi tập báo cáo.

## 10. Điều kiện hoàn thành giai đoạn 1

- Dashboard thực hiện được kịch bản ở mục 2 với ảnh thật và ảnh giả lập.
- Có bảng PSNR/SSIM và IoU trên tập giả lập, kèm thời gian xử lý đo trên máy tham chiếu.
- Lịch sử phục chế lưu và xóa được.

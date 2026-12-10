# Đặc tả yêu cầu hệ thống

**Đề tài:** Xây dựng hệ thống nhận diện biển số xe Việt Nam và đếm lưu lượng giao thông theo thời gian thực  
**Sinh viên:** Vũ Anh  
**Giảng viên hướng dẫn:** ThS. Bùi Quốc Trung  
**Phiên bản:** 0.1 – yêu cầu ban đầu

> Tài liệu này ghi lại phạm vi và tiêu chí đề xuất cho MVP dựa trên mô tả đề tài. Các ngưỡng định lượng là mục tiêu ban đầu; cần xác nhận lại sau khi có video kiểm thử và máy chạy chuẩn.

## 1. Mục tiêu

Xây dựng ứng dụng xử lý video giao thông để:

1. Phát hiện và phân loại xe máy, ô tô con, xe buýt và xe tải.
2. Theo dõi xe qua các khung hình bằng Track ID.
3. Đếm xe khi quỹ đạo cắt vạch ảo, phân tách theo hướng và loại xe.
4. Phát hiện, đọc và chuẩn hóa biển số xe Việt Nam, gồm biển một dòng và hai dòng.
5. Hiển thị kết quả trực quan, lưu sự kiện và xuất báo cáo.

## 2. Người dùng và kịch bản chính

- **Người vận hành/demo:** chọn video hoặc nguồn camera, cấu hình vạch đếm, xem kết quả và xuất báo cáo.
- **Người phát triển/nghiên cứu:** cấu hình model và ngưỡng, đánh giá chất lượng, so sánh các cấu hình và hậu xử lý.

Kịch bản điển hình: người dùng chọn một video hoặc camera, thiết lập vạch đếm và hướng, bắt đầu xử lý, xem xe cùng kết quả nhận diện trên video, rồi tra cứu hoặc xuất các sự kiện đã ghi nhận.

## 3. Phạm vi MVP

### Bao gồm

- Đầu vào từ video quay sẵn; webcam và RTSP được hỗ trợ qua cùng pipeline nếu thiết bị/nguồn khả dụng.
- Một camera/luồng được xử lý trong một phiên.
- Bốn lớp phương tiện: xe máy, ô tô con, xe buýt, xe tải.
- Một vạch đếm ảo cấu hình được cho mỗi phiên; đếm hai hướng và lưu thống kê theo lớp xe.
- Theo dõi bằng ByteTrack; định danh chỉ cần ổn định trong phạm vi phiên/luồng.
- Phát hiện biển trong vùng phương tiện; đọc biển một dòng và hai dòng; áp dụng chuẩn hóa, kiểm tra định dạng và bỏ phiếu nhiều khung hình.
- Giao diện trực quan để chọn đầu vào, đặt vạch, theo dõi video và xem số liệu.
- Lưu sự kiện gồm thời gian, loại xe, hướng, biển số nếu đọc được, độ tin cậy và ảnh đối chứng; xuất CSV và thống kê cơ bản.
- Đánh giá phát hiện, OCR, đếm và tốc độ xử lý trên tập video kiểm thử đã tách riêng.

### Chưa thuộc MVP

- Nhận diện người lái, khuôn mặt, chủ xe hoặc tra cứu danh tính.
- Định danh một phương tiện qua nhiều camera hoặc nhiều phiên khác nhau.
- Điều khiển đèn tín hiệu, xử phạt tự động, gửi cảnh báo hoặc tích hợp hệ thống ITS bên ngoài.
- Cam kết hoạt động với mọi loại biển, mọi góc quay và mọi điều kiện ghi hình mà chưa có dữ liệu kiểm chứng.
- Triển khai quy mô lớn, nhiều người dùng hoặc độ sẵn sàng cao.

## 4. Yêu cầu chức năng

| Mã | Yêu cầu |
|---|---|
| FR-01 | Người dùng có thể chọn video và bắt đầu/dừng xử lý. |
| FR-02 | Hệ thống có thể mở webcam hoặc RTSP; báo lỗi rõ ràng nếu không kết nối/đọc được nguồn. |
| FR-03 | Mỗi xe phát hiện được có lớp xe, bounding box, confidence và Track ID. |
| FR-04 | Người dùng có thể tạo/chỉnh vị trí vạch đếm và cấu hình hướng trên luồng hình ảnh. |
| FR-05 | Mỗi Track ID chỉ được tính một lần cho một lần đi qua vạch theo quy tắc đã cấu hình; kết quả được chia theo chiều và lớp xe. |
| FR-06 | Hệ thống tìm biển số trong xe, lưu crop và chạy OCR cho biển một dòng/hai dòng. |
| FR-07 | Hệ thống lưu các kết quả OCR theo Track ID và tổng hợp bằng bỏ phiếu nhiều khung hình; có thể trả về trạng thái chưa đọc chắc chắn. |
| FR-08 | Hậu xử lý chuẩn hóa chữ và kiểm tra cấu trúc biển số; giữ lại kết quả OCR gốc để đối chiếu, không âm thầm thay ký tự thiếu căn cứ. |
| FR-09 | Video hiển thị khung xe, lớp, Track ID, biển số khi có kết quả, vạch đếm và bộ đếm theo chiều/lớp. |
| FR-10 | Sự kiện được lưu kèm timestamp, camera/nguồn, hướng, lớp xe, biển số (nếu có), confidence và đường dẫn ảnh đối chứng. |
| FR-11 | Người dùng có thể xem thống kê cơ bản và xuất sự kiện/thống kê ra CSV. |
| FR-12 | Có chế độ đánh giá lưu cấu hình model, ngưỡng và chỉ số để so sánh thực nghiệm. |

## 5. Yêu cầu phi chức năng

- Ngưỡng phát hiện, đường dẫn model, nguồn video, vạch đếm và thư mục lưu phải cấu hình được.
- Lỗi đọc video, mất luồng, thiếu trọng số hoặc lỗi lưu phải được ghi log và thông báo; không làm hỏng các sự kiện đã lưu.
- Ảnh/video và dữ liệu nhận diện phải lưu trong các thư mục có thể cấu hình; thời hạn lưu cần xác định trước khi dùng dữ liệu thực tế.
- Mỗi kết quả phải gắn với nguồn và thời điểm để hỗ trợ kiểm tra lại.
- Pipeline nhận diện, lưu trữ và giao diện cần tách module để có thể thay model hoặc giao diện độc lập.
- Mọi số liệu hiệu năng phải ghi kèm độ phân giải, FPS đầu vào, cấu hình model, thiết bị CPU/GPU và chế độ xử lý.

## 6. Tiêu chí nghiệm thu đề xuất

Các mục tiêu dưới đây là ngưỡng khởi đầu cho MVP, không phải cam kết đã đo được. Tập kiểm thử phải gồm video chưa dùng trong huấn luyện/tinh chỉnh và được gán nhãn chuẩn.

| Nhóm | Cách đo | Mục tiêu đề xuất |
|---|---|---|
| Phân loại/phát hiện xe | mAP@0.5 theo lớp trên tập kiểm thử | ≥ 0,80 tổng thể; báo cáo riêng từng lớp |
| Đếm lưu lượng | `1 - tổng(|đếm dự đoán - đếm chuẩn|) / tổng đếm chuẩn`, tính riêng từng chiều và lớp | ≥ 0,90 tổng thể trên các video kiểm thử có vạch và vùng đếm cấu hình hợp lệ |
| Đếm trùng | Số sự kiện đếm lặp của cùng một lần qua vạch | 0 trong các ca kiểm thử xác định trước |
| Phát hiện biển số | Precision, recall và mAP@0.5 trên tập biển đã gán nhãn | Báo cáo riêng theo biển một dòng/hai dòng; mục tiêu mAP@0.5 ≥ 0,80 |
| OCR | Tỷ lệ khớp chính xác toàn chuỗi trên crop biển đọc được | ≥ 0,80; báo cáo thêm character error rate và kết quả theo loại biển |
| Bỏ phiếu nhiều frame | So sánh exact match với OCR một frame trên cùng Track ID | Không giảm exact match; mục tiêu cải thiện ít nhất 5 điểm phần trăm nếu dữ liệu có đủ frame đọc được |
| Thời gian thực | FPS xử lý trên video 1280×720, ghi rõ phần cứng và cấu hình | Mục tiêu ban đầu ≥ 15 FPS trên máy tham chiếu có GPU; nếu không đạt, công bố tốc độ và cấu hình thực tế |
| Luồng đầu vào | Chạy liên tục trên các video mẫu và một nguồn webcam/RTSP khả dụng | Có thể bắt đầu/dừng, phát hiện mất luồng và ghi log lỗi mà không mất dữ liệu đã lưu |
| Báo cáo | Kiểm tra các sự kiện đã lưu và CSV xuất ra | Trường bắt buộc đầy đủ; số tổng trong báo cáo khớp với sự kiện đã lưu |

Với công thức độ chính xác đếm, nếu tổng đếm chuẩn bằng 0 thì báo cáo số đếm tuyệt đối thay vì tính tỷ lệ. Chỉ số cần được tính trên cả từng video và toàn bộ tập; không chỉ báo cáo trung bình gộp.

## 7. Quy tắc xử lý quan trọng

1. **Đếm xe:** lưu vị trí tâm đáy theo Track ID; kiểm tra chuyển trạng thái qua hai phía của vạch; lưu trạng thái đã đếm để chống đếm lặp. Xác định rõ hướng dựa trên thứ tự đi qua hai phía.
2. **Gắn biển với xe:** phát hiện biển trong vùng xe và gắn crop/OCR với Track ID tương ứng; chỉ chạy OCR định kỳ hoặc khi crop đủ điều kiện để hạn chế chi phí xử lý.
3. **Biển hai dòng:** xác định loại biển, đọc theo thứ tự dòng trên rồi dòng dưới; giữ crop gốc và kết quả trước/sau xử lý.
4. **Hậu xử lý:** kiểm tra định dạng theo mẫu biển được hỗ trợ; không dùng Regex để ép các chuỗi không hợp lệ thành biển hợp lệ nếu không có bằng chứng từ ảnh.
5. **Bỏ phiếu:** tổng hợp nhiều kết quả OCR cùng Track ID bằng tần suất kết hợp độ tin cậy; đặt ngưỡng để cho phép kết quả là “không chắc chắn”.

## 8. Giả định và nội dung cần xác nhận

- MVP nhắm tới camera cố định; vạch đếm được cấu hình riêng cho từng góc camera.
- Bản đầu xử lý một luồng tại một thời điểm; đa luồng là phần mở rộng.
- Máy tham chiếu, GPU, độ phân giải và FPS mục tiêu cuối cùng chưa được cung cấp; cần chốt trước khi nghiệm thu thời gian thực.
- Dữ liệu kiểm thử cần có quyền sử dụng và đủ đại diện cho biển/điều kiện ghi hình mục tiêu.
- Cần xác định chính xác các nhóm biển dân sự/kinh doanh sẽ đưa vào tập nhãn và mẫu định dạng được hỗ trợ.
- Cần thống nhất chính sách lưu ảnh/video biển số, thời hạn lưu và ai được truy cập trước khi thử trên camera thực tế.

## 9. Điều kiện hoàn thành bước 1

- Phạm vi MVP, loại đầu vào, lớp xe, hành vi đếm và kết quả cần lưu được thống nhất.
- Tập chỉ số đánh giá và cách tính được thống nhất trước khi tinh chỉnh model.
- Các giả định về camera, phần cứng, dữ liệu và lưu trữ được xác nhận hoặc được ghi lại là hạn chế của bản thử nghiệm.

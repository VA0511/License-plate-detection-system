# Scripts

- `make_damage_dataset.py`: sinh dữ liệu YOLOv8-seg vết xước giả lập từ ảnh sạch (có tùy chọn nén zip cho Colab).
- `train_damage_seg.py`: huấn luyện mô hình phân đoạn vết xước (một hoặc nhiều dataset), chép `best.pt` vào `weights/restoration/`.
- `import_openphoto.py`: lấy một số cặp ảnh hỏng/ảnh gốc từ OpenPhoto Restore (Hugging Face) qua API, suy ra mặt nạ hư hỏng.
- `download_old_photo_model.py`: tải trọng số mô hình phục chế huấn luyện sẵn (chỉ phần suy luận): vết xước, phục chế toàn ảnh, khuôn mặt và file landmark của dlib.

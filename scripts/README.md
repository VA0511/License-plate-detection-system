# Scripts

- `make_damage_dataset.py`: sinh dữ liệu YOLOv8-seg vết xước giả lập từ ảnh sạch (có tùy chọn nén zip cho Colab).
- `train_damage_seg.py`: huấn luyện mô hình phân đoạn vết xước, chép `best.pt` vào `weights/restoration/damage_seg.pt`.
- `flag_old_photos.py`: liệt kê ảnh đen trắng/ngả nâu trong một thư mục để rà soát.

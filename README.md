# FusionWisdom Backend

Flask API nhận diện trò chơi dân gian Việt Nam từ ảnh. Backend dùng trọng số RT-DETR trong `assets/best.pt` để phát hiện các đối tượng đặc trưng, sau đó so khớp nhãn với `assets/rules.xlsx` bằng khoảng cách Jaccard và lấy tên trò chơi trong `assets/games.txt`.

## Cấu trúc

```text
backend/
├── app.py                    # Điểm chạy cục bộ và WSGI
├── fusionwisdom/
│   ├── __init__.py           # Tạo Flask app, đăng ký route và CORS
│   ├── api.py                # Kiểm tra ảnh và các endpoint /api/*
│   ├── config.py             # Biến môi trường, giới hạn và đường dẫn
│   └── recognition.py        # Nạp model, nhận diện và so khớp luật
├── assets/                   # Trọng số và dữ liệu suy luận
│   ├── best.pt
│   ├── classes.txt
│   ├── games.txt
│   └── rules.xlsx
├── tests/                    # Kiểm thử API
├── evaluate.py               # Đánh giá từ ảnh có nhãn
└── requirements.txt
```

`best.pt` là file mô hình khoảng 63 MB. Repository này chứa file đó để có thể chạy suy luận sau khi clone. `classes.txt`, `games.txt` và `rules.xlsx` phải cùng phiên bản với model và đúng thứ tự luật.

## Chạy cục bộ

Ví dụ với Python 3.12 trên macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

API chạy ở `http://127.0.0.1:9999`. Trên Windows, dùng `.venv\Scripts\activate` để kích hoạt môi trường ảo.

## Cấu hình và triển khai

Xem `.env.example` để biết các biến cấu hình. Khi chạy cục bộ có thể dùng mặc định; khi triển khai, đặt `CORS_ORIGINS` thành danh sách origin frontend được phép gọi API (phân cách bằng dấu phẩy), `MAX_JACCARD_DISTANCE` thành ngưỡng so khớp từ `0` đến nhỏ hơn `1`, và `PORT` thành cổng của server. Mặc định ngưỡng là `0.75`, giới hạn ảnh là **10 MB**. Kết quả có khoảng cách lớn hơn ngưỡng được trả là **không xác định**.

Để phục vụ ứng dụng công khai trên môi trường Linux/macOS, dùng WSGI server thay cho `python app.py`:

```bash
gunicorn app:app --bind 0.0.0.0:${PORT:-9999} --workers 1 --timeout 120
```

Một worker giúp tránh nạp nhiều bản sao của model 63 MB vào bộ nhớ. Endpoint `GET /api/health` trả `{"status":"ok"}` để kiểm tra tiến trình đã khởi động.

## API

`POST /api/predict` nhận `multipart/form-data` với trường `file` chứa ảnh:

```bash
curl -X POST http://127.0.0.1:9999/api/predict \
  -F "file=@/duong-dan/toi/anh.jpg"
```

Phản hồi JSON gồm `predicted_label` (tên trò chơi), `detected_cls` (danh sách nhãn đặc trưng), `detections` (mỗi đối tượng có `label` và `bbox: [x1, y1, x2, y2]` theo pixel của ảnh gốc), `image_size` (`width`, `height` của ảnh đã giải mã), `detected_images` (ảnh cắt JPEG mã hóa Base64), `min_index_jaccard` (chỉ số luật bắt đầu từ 0) và `match_distance`. Khi không có kết quả đủ khớp, `predicted_label` và `min_index_jaccard` là `null`. Ảnh thiếu, sai định dạng hoặc không đọc được trả HTTP 400 với mã `error`; ảnh trên 10 MB trả HTTP 413.

## Kiểm thử và đánh giá

```bash
python -m unittest discover -s tests -v
python evaluate.py /duong-dan/toi/test_manifest.csv
```

CSV đánh giá cần hai cột `image_path,expected_game`; đường dẫn ảnh tương đối tính từ vị trí file CSV, còn tên trò chơi phải khớp chính xác với một dòng trong `assets/games.txt`. Ví dụ:

```csv
image_path,expected_game
images/keo-co.jpg,Tug of war
```

Script in ra accuracy toàn hệ thống, số ảnh trả kết quả không xác định và recall theo từng trò chơi. Đây là đánh giá **phân loại trò chơi cuối cùng**; để đo Precision/Recall/mAP của mô hình phát hiện đối tượng cần thêm annotation vùng bao và quy trình validation riêng. Repository chưa chứa tập test có nhãn nên chưa công bố số liệu thực nghiệm.

## Giới hạn

Repository này không chứa dữ liệu, cấu hình hoặc script huấn luyện. Phương pháp kết hợp thêm mô hình CNN được đề xuất trong luận văn FusionWisdom nhưng chưa có trong API hiện tại.

## Đưa lên GitHub

Sau khi cấu hình tên/email Git và tạo một repository GitHub trống cho backend, tạo commit đầu tiên rồi push từ **thư mục `backend/`**:

```bash
git config user.name "Tên của bạn"
git config user.email "email@example.com"
git commit -m "Initial backend setup"
git remote add origin https://github.com/USERNAME/REPO_BACKEND.git
git push -u origin main
```

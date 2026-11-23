# Vietnamese License Plate Detection and OCR

Phần AI nhận diện biển số gồm hai bước:

1. YOLO11n phát hiện vị trí biển số trong ảnh.
2. CRNN-BiLSTM-CTC đọc chuỗi ký tự từ từng ảnh biển số đã cắt.

Phần quản lý bãi đỗ gồm SQLite, dashboard, hợp đồng, cảnh báo, thu phí và camera RTSP/HTTP/webcam/video.
Re-ID dùng OSNet ONNX; VLM dùng Qwen3-VL qua Ollama, chạy riêng với luồng nhận diện và thu phí.

## Chạy hệ thống hoàn chỉnh

```bash
python3.12 scripts/bootstrap.py --inference --dev
source .venv-parking/bin/activate
# Tạo .env từ .env.example nếu chưa có; đặt đường dẫn hai checkpoint và PARKING_API_KEY.
python scripts/setup_reid.py
python scripts/fetch_public_assets.py --only vehicle_detector
ollama pull qwen3-vl:4b-instruct
python scripts/run_api.py
```

Dịch vụ Ollama cần đang chạy. Mở `http://127.0.0.1:8000/dashboard/`, nhập khóa API,
tạo vị trí/hợp đồng rồi cấu hình camera và vùng xe. `.venv-parking` dùng Python 3.12,
không thay môi trường `.venv` cũ. Xem [hướng dẫn vận hành](docs/OPERATIONS.md) cho
Docker, cấu hình camera, Re-ID/VLM, API, sao lưu và kiểm tra runtime.

Chưa có checkpoint riêng? Xem [kiểm thử bằng model và video công khai](docs/PUBLIC_TESTING.md)
để tải tài nguyên có checksum, chạy backend OCR ONNX và kiểm tra hệ thống với
database riêng. [Báo cáo thực nghiệm](docs/PUBLIC_TEST_RESULTS.md) ghi kết quả và giới hạn đã quan sát.

Các lệnh chuẩn bị dữ liệu/huấn luyện dưới đây dành cho việc tái huấn luyện;
không cần chạy lại khi đã có hai checkpoint ANPR hoạt động.

## Tracking xe theo video/camera

Tracking xe liên tục theo nguồn, ID và quỹ đạo trên preview, API tọa độ và CLI
xuất video/JSONL: xem [TRACKING.md](docs/TRACKING.md). Có thể chạy chỉ tracking
với `regions: []`, không cần vẽ ô đỗ; ID không tham gia tính phí. Có hỗ trợ ROI
đa giác, Re-ID theo track và tab **Lịch sử tracking** để xem lại quỹ đạo/video file.

## An toàn và gợi ý đỗ

Cảnh báo theo vùng/quỹ đạo, nhánh người và khói/lửa tùy chọn; gợi ý ô trống
đúng quyền và đề xuất vùng từ vạch có người duyệt. Xem
[SAFETY_AND_PARKING_ADVICE.md](docs/SAFETY_AND_PARKING_ADVICE.md) để cấu hình,
đọc điều kiện kích hoạt và giới hạn của từng chức năng.

## Duyệt nhãn và xác nhận xe ra

Dashboard có tab **Duyệt biển số** để kiểm tra crop/ảnh gốc, lưu nhãn và lịch sử,
xuất snapshot JSON/CSV; tab **Sức khỏe hệ thống** hiển thị tài nguyên và camera.
Danh sách **Cần xác nhận xe ra** nằm trong **Phiên đỗ & hóa đơn**, có người xác nhận
trước khi chốt phí. Xem [hướng dẫn thao tác và đánh giá OCR](docs/OCR_REVIEW.md).
Xem [backup/restore database và ảnh duyệt](docs/BACKUP_RESTORE.md) để sao lưu
đầy đủ dữ liệu đã nhập, nhãn và lịch sử.

```bash
python scripts/prepare_ocr_review.py --env-file .env.public-test --predict
python scripts/run_api.py --env-file .env.public-test
```

## Luồng xử lý

```text
Ảnh BGR
  -> YOLO11n
  -> bbox biển số
  -> crop + padding
  -> grayscale + resize/pad 32x160
  -> CNN
  -> chuỗi đặc trưng theo chiều ngang
  -> BiLSTM
  -> Linear + CTC greedy decoder
  -> biển số và confidence
```

## Cấu trúc chính

- `app/pipeline.py`: ghép detector và OCR.
- `app/detector.py`: adapter YOLO11n.
- `app/recognizer.py`: tiền xử lý và adapter CRNN.
- `training/train_detector.py`: fine-tune detector một lớp `license_plate`.
- `training/ocr_model.py`: kiến trúc CRNN.
- `training/train_ocr.py`: train, validation và lưu checkpoint OCR.
- `scripts/prepare_plate_dataset.py`: remap dataset detection về một lớp.
- `scripts/build_ocr_crops.py`: tạo crop OCR chỉ từ nhãn toàn biển hợp lệ.
- `scripts/predict.py`: nhận diện một ảnh và lưu ảnh đánh dấu.
- `app/main.py`: FastAPI `/health` và `/recognize`.
- `docs/PROJECT_INTERVIEW.md`: mô tả chi tiết theo dạng phỏng vấn.

## Môi trường conda eps

```powershell
conda activate eps
python -m pip install -r requirements-dev.txt
python -m pip install -r requirements-inference.txt
```

Cài `requirements-inference.txt` trước khi train hoặc chạy suy luận AI. Dashboard mô phỏng không cần các thư viện này.

## Chuẩn bị dữ liệu

Dataset detection cũ có ba lớp. Lệnh sau chỉ giữ class id `2` là `license_plate` và remap thành class `0`:

```powershell
python scripts/prepare_plate_dataset.py `
  --source dataset/processed/detection `
  --output dataset/processed/anpr_detection `
  --source-class-id 2
```

Kết quả thực tế hiện tại:

```text
images=3492
plate_boxes=3431
negative_images=74
ignored_boxes=980
```

Tạo crop OCR, chỉ nhận chuỗi đầy đủ từ 7 đến 10 ký tự:

```powershell
python scripts/build_ocr_crops.py `
  --manifest dataset/processed/ocr/ocr_manifest.csv `
  --output dataset/processed/anpr_ocr `
  --min-text-length 7 `
  --max-text-length 10
```

Kết quả hiện tại:

```text
train=119
val=15
test=8
skipped_incomplete_labels=2980
```

`142` crop là quá ít để khẳng định OCR tổng quát tốt. Cần bổ sung tối thiểu vài nghìn biển số được gán nhãn đầy đủ.

## Huấn luyện detector

GPU:

```powershell
python training/train_detector.py `
  --data dataset/processed/anpr_detection/data.yaml `
  --base-model yolo11n.pt `
  --epochs 100 `
  --imgsz 640 `
  --batch-size 16 `
  --device 0
```

CPU:

```powershell
python training/train_detector.py --batch-size 4 --workers 0 --device cpu
```

Output:

- `models/detector/best.pt`
- `models/detector/metrics.json`
- `runs/detector/yolo11n_license_plate/`

## Huấn luyện OCR

```powershell
python training/train_ocr.py `
  --manifest dataset/processed/anpr_ocr/manifest.csv `
  --output-dir models/ocr `
  --epochs 50 `
  --batch-size 32 `
  --device cuda
```

Output:

- `models/ocr/crnn_best.pt`
- `models/ocr/crnn_last.pt`
- `models/ocr/metrics.json`

Checkpoint tốt nhất được chọn theo thứ tự: exact plate accuracy, character accuracy, rồi validation loss.

## Chạy nhận diện

```powershell
python scripts/predict.py `
  --source path/to/image.jpg `
  --output outputs/result.jpg
```

## Chạy API

```powershell
python scripts/run_api.py
```

Gửi ảnh bằng PowerShell:

```powershell
curl.exe -X POST http://127.0.0.1:8000/recognize `
  -H "Content-Type: application/octet-stream" `
  --data-binary "@path/to/image.jpg"
```

## Quản lý vị trí, cảnh báo và thu phí

Các vị trí được lưu bền vững trong SQLite (mặc định `parking.sqlite3`, đổi bằng
`PARKING_DATABASE_PATH`). `bbox` là tọa độ `[x1, y1, x2, y2]` của vị trí trong
khung hình camera:

```bash
curl -X POST http://127.0.0.1:8000/parking/spots \
  -H 'Content-Type: application/json' \
  -d '{"spot_id":"A-01","name":"A01","bbox":[0,0,200,200],"ownership_status":"rented","hourly_rate":10000}'
curl -X PUT http://127.0.0.1:8000/parking/spots/A-01/vehicle \
  -H 'Content-Type: application/json' \
  -d '{"plate":"30A12345","vehicle_make":"Toyota"}'
```

Gửi ảnh camera tới `POST /parking/observe` với `Content-Type:
application/octet-stream`. Hệ thống chạy ANPR, ghép tâm biển số với `bbox` vị
trí, bắt đầu phiên nếu đúng xe, hoặc trả về `wrong_vehicle`/
`unauthorized_vehicle` nếu đỗ sai. Kết thúc phiên bằng
`POST /parking/spots/A-01/checkout`; kết quả gồm thời lượng giây và tiền phí,
tính theo giờ và làm tròn lên (giờ đầu tiên là mức tối thiểu).
Tra cứu cảnh báo chưa xử lý bằng `GET /parking/alerts?unresolved_only=true`.

## Dashboard mô phỏng, hợp đồng và báo cáo

Mở `http://127.0.0.1:8000/dashboard/` để xem bản đồ mô phỏng. Nhấn **Tạo dữ
liệu mẫu** để tạo sáu vị trí, trong đó có vị trí trống, vị trí đã thuê và vị
trí đã mua. Mỗi ô có thể mô phỏng xe đúng, xe đỗ sai và checkout; checkout chốt phí giờ; thanh toán được ghi nhận riêng từ tab **Phiên đỗ & hóa đơn**.

Các API bổ sung:

- `GET /parking/dashboard`: tổng quan, trạng thái vị trí, cảnh báo và doanh thu.
- `GET|POST /parking/contracts`: quản lý hợp đồng mua/thuê và xe gắn với hợp đồng.
- `GET /parking/sessions`: lịch sử hoặc phiên đang đỗ.
- `POST /parking/payments`: ghi nhận thanh toán sau checkout.
- `GET /parking/reports/revenue`: báo cáo số khoản thanh toán và tổng tiền theo ngày.
- `POST /parking/demo/seed` và `POST /parking/demo/observe`: tạo dữ liệu/mô phỏng ANPR không cần camera.

Ví dụ chạy bản mô phỏng:

```bash
python scripts/run_api.py
# mở http://127.0.0.1:8000/dashboard/
```

## Accuracy

Accuracy phải được đo trên tập kiểm thử độc lập; các test nghiệp vụ không đo chất lượng model. Sau khi đánh giá checkpoint:

- Detector: đọc `precision`, `recall`, `map50`, `map50_95` trong `models/detector/metrics.json`.
- OCR: đọc `exact_match_accuracy` và `character_accuracy` trong `models/ocr/metrics.json`.
- End-to-end: chỉ tính đúng khi detector tìm đúng biển và OCR đọc đúng toàn bộ chuỗi.

Không được dùng mAP COCO của YOLO11n làm accuracy của dự án biển số.

## Kiểm tra code

```powershell
python -m pytest -q
python -m ruff check .
```


## Chạy mô phỏng không cần checkpoint

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dashboard.txt
python scripts/run_api.py
```

Mở http://127.0.0.1:8000/dashboard/ rồi chọn **Tạo dữ liệu mẫu**. Dùng Python
3.12 như `environment.yml`; dashboard cũng chạy độc lập trên Python 3.14.
Xem [hướng dẫn kiểm thử mô phỏng](docs/PARKING_DEMO.md) để thử đầy đủ nghiệp vụ.

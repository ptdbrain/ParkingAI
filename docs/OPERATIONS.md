# Vận hành hệ thống bãi đỗ

## Khởi động trên máy thật

Dùng Python 3.12. Script tạo `.venv-parking`, không ghi đè `.venv` cũ:

```bash
python3.12 scripts/bootstrap.py --inference --dev
source .venv-parking/bin/activate
cp .env.example .env  # Chỉ thực hiện nếu chưa có .env.
python scripts/setup_reid.py
python scripts/fetch_public_assets.py --only vehicle_detector
ollama pull qwen3-vl:4b-instruct
ollama serve  # Chạy ở terminal riêng nếu dịch vụ Ollama chưa chạy.
python scripts/run_api.py
```

Mặc định bootstrap cài PyTorch CPU. Dùng `--device cuda` nếu cần bản CUDA và
đã chọn bộ driver/PyTorch phù hợp cho máy triển khai.

Windows: dùng `py -3.12` thay `python3.12`, kích hoạt bằng
`.venv-parking\Scripts\activate`. Hai checkpoint ANPR mặc định nằm ở
`models/detector/best.pt` và `models/ocr/crnn_best.pt`.

Mở `http://127.0.0.1:8000/dashboard/`. `GET /health` kiểm tra tiến trình và
sự tồn tại của checkpoint; `GET /ready` thực sự nạp hai model ANPR và kiểm tra
SQLite, trả 503 nếu chưa sẵn sàng. Re-ID/VLM là dịch vụ bổ sung, lỗi của chúng
được lưu trong kết quả phân tích, không làm ngừng nhận diện biển số.

Đặt `PARKING_API_KEY` trong `.env` và nhập khóa vào ô **Khóa truy cập API**
trên dashboard. Khóa lưu theo phiên tab trình duyệt. API dùng header
`X-API-Key`; `/health` và tài nguyên giao diện được phép truy cập không cần khóa.
Đặt `PARKING_ENABLE_DEMO=false` khi sử dụng dữ liệu thật. Máy chủ mặc định chỉ
lắng nghe localhost; đổi `PARKING_HOST` khi cần và dùng HTTPS ở reverse proxy.

## Thiết lập camera

Để chỉ tracking ID/quỹ đạo trên toàn khung hình, có thể bỏ qua tạo vị trí và vẽ
vùng (`regions: []`). Cấu hình vùng vẫn bắt buộc cho quản lý từng chỗ đỗ. Xem
[TRACKING.md](TRACKING.md) để lấy tọa độ qua API và xuất video có ID.

1. Tạo các vị trí ở tab **Bản đồ**. Tọa độ này thuộc sơ đồ bãi, trong phạm vi
   2000×1200; không phải tọa độ ảnh camera.
2. Tạo hợp đồng hoặc gán biển số cho vị trí. Xe chưa đăng ký tạo cảnh báo,
   không tự mở phiên hợp lệ.
3. Mở **Camera**, nhập mã, tên và loại nguồn: `stream` (RTSP/HTTP), `webcam`
   (số thiết bị, ví dụ `0`), hoặc `file` (tên video nằm trong `CAMERA_MEDIA_ROOT`).
4. Chọn ảnh tham chiếu, chọn vị trí và kéo vùng bao trọn xe trên ảnh. Với một
   vị trí, có thể dùng nút **Dùng toàn ảnh** để chạy trước rồi chọn **Hiệu chỉnh**
   từ khung hình thật. Re-ID cần thấy toàn thân xe, không chỉ biển số.
5. Lưu, nhấn **Chạy**. Sau ba lần đọc liên tiếp mặc định, biển hợp lệ mới mở
   phiên hoặc tạo cảnh báo. Xem ảnh có lớp vẽ vùng/biển số và thời gian cập nhật.
6. Dừng trước khi sửa cấu hình hoặc tải ảnh thủ công cho camera đó. Nguồn
   stream được che thông tin đăng nhập khi trả về API; để trống nguồn khi sửa
   để giữ thông tin hiện có.

Mỗi vị trí chỉ thuộc một camera. Vùng ảnh lưu dưới dạng tỷ lệ `[0,1]`, độc lập
với độ phân giải. Các vùng trong cùng camera không được chồng lấn. Khi đổi
vị trí/góc camera phải hiệu chỉnh lại vùng; hệ thống không tự suy ra phép chiếu.

Ví dụ API, sau khi đã tạo vị trí `A-01`:

```bash
curl -X POST http://127.0.0.1:8000/cameras \
  -H "X-API-Key: $PARKING_API_KEY" -H 'Content-Type: application/json' \
  -d '{"camera_id":"north","name":"Cổng Bắc","source_type":"webcam","source":"0","regions":[{"spot_id":"A-01","bbox":[0,0,1,1]}],"autostart":true}'
curl -X POST http://127.0.0.1:8000/cameras/north/start -H "X-API-Key: $PARKING_API_KEY"
curl http://127.0.0.1:8000/cameras -H "X-API-Key: $PARKING_API_KEY"
```

`POST /parking/observe?camera_id=north` nhận ảnh nhị phân và chỉ cập nhật những
vị trí đã gán cho camera này. Camera phải dừng để tránh trộn hai luồng quan sát.
Khi chưa cấu hình camera, endpoint vẫn hỗ trợ ảnh dùng tọa độ sơ đồ như trước.
File video được phát theo tốc độ nguồn và tính thời gian phiên tại lúc xử lý;
hãy dùng database riêng khi phát lại video để kiểm thử.

## Quy tắc trạng thái và thu phí

- OCR rỗng, thiếu ký tự hoặc dưới `ANPR_OCR_CONFIDENCE` cho trạng thái
  `vehicle_present` nếu detector xe thấy xe; nếu chưa xác nhận được xe thì
  `unknown`. Cả hai trạng thái không mở phiên hoặc báo sai xe.
- Detector xe COCO dùng `VEHICLE_DETECTOR_WEIGHTS`, mặc định
  `models/public/yolo11n.pt`; nhận ô tô, xe máy, xe buýt và xe tải. Vùng phải
  bao trọn xe. Liên kết vùng dùng diện tích giao ít nhất 25% diện tích hộp nhỏ hơn;
  đây là quy tắc hình học, cần hiệu chỉnh ROI tại bãi.
- Chỉ ghi `empty` sau `CAMERA_EMPTY_CONFIRMATIONS=5` lần liên tiếp không
  thấy xe và không thấy biển. Thấy xe trở lại sẽ bỏ trạng thái trống ngay,
  chờ xác nhận. Model xe thiếu hoặc suy luận lỗi cho `unknown`, không suy ra trống.
- Biển số nằm đúng đường biên thuộc vùng ở bên phải/bên dưới, tránh nhận vào
  hai vùng. Một biển không được mở phiên thứ hai nếu phiên ở vị trí khác còn mở.
- Hợp đồng hết hạn/chưa đến ngày dùng cảnh báo `contract_expired` hoặc
  `contract_not_started`; không bị ghi thành `wrong_vehicle`.
- Mất camera, dừng nguồn hoặc hết video chuyển các vị trí đó sang chưa xác
  định và xóa chuỗi xác nhận. Trạng thái trống cũng không tự checkout.
  Người vận hành chốt phiên rõ ràng để tránh tính sai do nhận diện bỏ sót.
  Ảnh tải thủ công là quan sát một lần; quy tắc nhiều khung hình áp dụng cho worker camera.
- Đơn giá giờ được chụp tại lúc mở phiên; checkout làm tròn lên theo giờ,
  tối thiểu một giờ. Phí thuê tháng tính riêng. Thanh toán phải đúng tổng hóa
  đơn, không cho thu trùng; báo cáo chỉ tính khoản đã ghi nhận thu.
- Thu tiền là ghi nhận nghiệp vụ, chưa phải giao dịch cổng thanh toán/ngân hàng.
  Phiếu in là phiếu nội bộ. VLM/Re-ID không tự thay xe đăng ký hoặc tính phí.

## Re-ID và VLM

Camera thử gửi ảnh sau khi xe được xác nhận; hàng đợi tối đa 16 tác vụ và chỉ
một tác vụ chờ cho mỗi vùng. Cùng biển được bỏ qua trong
`VEHICLE_ENRICHMENT_COOLDOWN=300` giây. Khi chưa có biển, thumbnail tương tự
được bỏ qua; ngoại hình thay đổi rõ có thể phân tích lại. Xác nhận ô trống
xóa bộ nhớ này để xe quay lại được phân tích mới. Đây là giảm gọi lặp, không
phải xác lập danh tính. Lỗi được thử lại sau tối đa 30 giây, theo cùng giới hạn hàng đợi.

Ảnh bổ sung giới hạn cạnh dài `VLM_MAX_IMAGE_SIZE=512` pixel. Tác vụ chạy riêng
với camera và lưu kết quả vào SQLite. Khi hàng đợi đầy, camera tiếp tục thử gửi
ở các khung hình sau; nhận diện và thu phí vẫn tiếp tục. `GET /runtime` có bộ
đếm nhận, bỏ qua, đầy hàng đợi, xử lý và lỗi. ANPR/nhận diện xe dùng chung một
luồng suy luận ổn định qua các lần khởi động lại worker camera.

- Re-ID: OSNet `vehicle-reid-0001`, ONNX Runtime CPU, vector 512 chiều chuẩn
  hóa L2. Script tải model kiểm tra SHA-384 theo manifest chính thức và có
  nguồn gốc dự phòng. So cosine với tối đa 500 mẫu gần nhất cùng fingerprint
  model, trả năm gợi ý từ `REID_SIMILARITY` trở lên.
- VLM: Ollama `qwen3-vl:4b-instruct`, endpoint `/api/chat`, trả JSON được kiểm
  tra schema gồm loại xe, hãng/model/màu nếu rõ, mô tả và confidence. Timeout
  cấu hình được; nội dung không hợp lệ được ghi lỗi, không ghi đè dữ liệu đăng ký.
- Tab **Lịch sử xe** hiển thị chuyển trạng thái, camera, các đối chiếu ngoại
  hình và mô tả AI; hỗ trợ tải một ảnh toàn xe để phân tích thủ công.
- `GET /parking/vehicles/insights?plate=30A12345` tra cứu; `POST
  /parking/vehicles/analyze` nhận ảnh toàn xe dạng `application/octet-stream`.
- Lưu model, fingerprint, phiên bản prompt, token usage, latency và loại lỗi
  của từng phân tích. Không lưu ảnh camera vào database hoặc gửi trace ra
  dịch vụ quan sát bên ngoài. Endpoint Ollama mặc định ở máy cục bộ.

Gợi ý ngoại hình không xác lập danh tính xe. Model Re-ID được chọn dành cho
ô tô; cần đánh giá/tinh chỉnh riêng cho xe máy, góc camera và ánh sáng thực tế.
Ngưỡng mặc định là giá trị khởi đầu, chưa phải số đo accuracy của bãi này.

## Docker và dữ liệu bền vững

```bash
mkdir -p videos
# Có đủ checkpoint ANPR và đã chạy scripts/setup_reid.py ở host.
# Đặt PARKING_API_KEY không rỗng trong .env.
docker compose --profile vlm up -d --build
docker compose --profile vlm --profile setup run --rm ollama-pull
```

Compose dùng CPU; các checkpoint mount phải cho phép UID 10001 đọc. Chỉ mở cổng localhost; model mount chỉ đọc, database nằm ở
volume `parking-data`, Ollama dùng volume `ollama-models`. Webcam USB cần thêm
mapping `devices` cho máy triển khai; RTSP và video không cần mapping này.
Chỉ chạy **một tiến trình API / một replica** cho mỗi database: quyền sở hữu
camera và hàng đợi là nội bộ tiến trình. Không dùng `uvicorn --workers >1`.

Với dữ liệu duyệt OCR, dùng [backup/restore đầy đủ](BACKUP_RESTORE.md) để giữ
database và ảnh trong cùng một snapshot. Nếu chỉ cần SQLite, dùng
`python scripts/backup_db.py --output backups/parking.db`. Cả hai dùng SQLite
Backup API để lấy snapshot nhất quán khi máy chủ đang chạy.
Khôi phục khi đã dừng máy chủ, giữ bản cũ và đặt file sao lưu vào
`PARKING_DATABASE_PATH`. Backup chứa dữ liệu khách hàng và nguồn camera,
phải được bảo vệ như database gốc. Dữ liệu cũ được bổ sung bảng/cột khi mở;
không có bước xóa dữ liệu tự động.

## Kiểm tra và chẩn đoán

Các tab duyệt nhãn, xác nhận xe ra và sức khỏe hệ thống được hướng dẫn tại
[OCR_REVIEW.md](OCR_REVIEW.md). Nhãn duyệt lưu trong SQLite; ảnh duyệt lưu ở
`OCR_REVIEW_ROOT`, cần sao lưu cả hai. Compose có volume `review-media` riêng;
dataset nguồn chỉ mount đọc. Với container, có thể chuẩn bị nhãn bằng:

```bash
docker compose exec parking python scripts/prepare_ocr_review.py \
  --annotations /datasets/test/_annotations.coco.json --dataset vietnam-coco-test --split test
```

Lệnh trên không gọi model; thêm `--predict` khi OCR đã được cấu hình đúng trong
container. Cấu hình Compose đã cập nhật volume và asset JS; chưa xác nhận triển
khai container trong đợt kiểm tra cục bộ này.

Để chạy bằng model công khai và video thật với database riêng, làm theo
[PUBLIC_TESTING.md](PUBLIC_TESTING.md). Xem [kết quả thực nghiệm](PUBLIC_TEST_RESULTS.md)
trước khi dùng các model thay thế này cho dữ liệu bãi xe.

```bash
python -m pytest -q
python -m ruff check .
node --check frontend/app.js
npm ci --prefix frontend
python scripts/test_dashboard_dom.py
# Video thật + lỗi đọc giả lập + khởi động lại dịch vụ, database riêng:
OMP_NUM_THREADS=2 python scripts/soak_public_system.py --duration 3600 \
  --output runs/public_test/soak-one-hour
# Đối chiếu crop OCR, không tự thay đổi cấu hình đang dùng:
python scripts/tune_public_ocr.py --output runs/public_test/ocr-comparison
```

Test API dùng database tạm; camera/model giả lập không cần phần cứng. Kiểm
tra CPU Re-ID thực tế bằng script `scripts/check_runtime.py --reid`; dùng
`--anpr` để nạp hai checkpoint thật, `--vlm` để gửi một ảnh kiểm tra đến Ollama.
Kiểm thử giả lập không thay thế kiểm chứng độ chính xác trên camera thật.

Nguồn model và giao thức:
[Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/public/vehicle-reid-0001),
[manifest và checksum](https://github.com/openvinotoolkit/open_model_zoo/blob/master/models/public/vehicle-reid-0001/model.yml),
[Ollama Qwen3-VL](https://ollama.com/library/qwen3-vl:4b-instruct),
[Ollama Chat API](https://docs.ollama.com/api/chat),
[ONNX Runtime](https://onnxruntime.ai/docs/api/python/api_summary.html).

## Lịch sử tracking và vùng đa giác

Xem [TRACKING.md](TRACKING.md) cho Re-ID theo track, vẽ đa giác, archive và phát lại
video file. Ảnh đại diện dùng chung `OCR_REVIEW_ROOT` nên volume `review-media`
trong Compose đã giữ chúng bền vững; backup workspace bao gồm ảnh track.
Nguồn trực tiếp chưa ghi hình. Dọn lịch sử không xóa video nguồn.

## An toàn và gợi ý đỗ

Hai tab mới và các API cấu hình được mô tả trong
[SAFETY_AND_PARKING_ADVICE.md](SAFETY_AND_PARKING_ADVICE.md). Khói/lửa mặc định
không chạy cho đến khi bật luật tương ứng. Ảnh bằng chứng dùng volume review-media;
backup workspace đã bao gồm ảnh cảnh báo và ảnh đề xuất còn được tham chiếu.

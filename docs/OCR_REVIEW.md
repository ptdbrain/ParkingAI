# Duyệt nhãn, đánh giá OCR và xác nhận xe ra

## Chuẩn bị dữ liệu duyệt

Chạy từ thư mục gốc trong môi trường Python 3.12 đã cài dependencies:

```bash
source .venv-parking/bin/activate
python scripts/prepare_ocr_review.py --env-file .env.public-test --predict
python scripts/run_api.py --env-file .env.public-test
```

Mở `http://127.0.0.1:8088/dashboard/`, nhập khóa thử `public-test-only`, chọn
**Duyệt biển số**. Profile thử dùng database `runs/public_test/dashboard.sqlite3`
và ảnh trong `datasets/ocr_review/`. Không cần bật Ollama để duyệt ảnh đã chuẩn bị.

Đã nhập 77 crop từ các bbox biển trong COCO Việt Nam có sẵn. Toàn bộ được giữ
ở split **test**, trạng thái **chờ duyệt**. Script có thể chạy lại: giữ nguyên
nhãn/lịch sử, không nhân đôi mẫu. `--predict` lưu gợi ý OCR vào bảng riêng và
không điền nhãn đúng. Model hoặc backend thay đổi cũng không tự thay nhãn.

Để thêm bộ validation có nguồn riêng:

```bash
python scripts/prepare_ocr_review.py --env-file .env.public-test \
  --annotations path/to/validation/_annotations.coco.json \
  --dataset vietnam-validation --split validation --predict
```

Ảnh được tham chiếu phải nằm trong thư mục chứa COCO hoặc thư mục con. Không
chuyển ảnh test sang train/validation để chọn tham số; hệ thống chặn cùng ảnh
gốc theo SHA-256 xuất hiện ở nhiều split. Điều này chưa phát hiện cùng xe ở
hai ảnh khác nhau; khi có dữ liệu camera cần tự chia theo xe, camera/thời điểm.

## Duyệt và xuất nhãn

1. Xem crop và ảnh gốc; có thể mở ảnh để phóng to.
2. Nhập biển đúng theo ảnh. Gợi ý OCR là thông tin tham khảo; ô nhập nhãn ban
   đầu để trống. Không dùng tên file làm đáp án nếu chưa đối chiếu ảnh.
3. Nếu người duyệt thực sự không đọc được ảnh, chọn **Không đọc được**. Không
   dùng lựa chọn này chỉ vì model đọc sai; các ảnh này bị loại khỏi mẫu số OCR
   và được báo số lượng riêng.
4. Nhập người duyệt, ghi chú nếu cần, đánh dấu đã kiểm tra rồi lưu.
5. Xem nhãn đã duyệt hoặc lịch sử để sửa. Mỗi lần sửa tạo revision; hai người
   cùng sửa một revision sẽ nhận HTTP 409 và cần tải lại trước khi lưu.
6. **Xuất nhãn JSON** tạo snapshot có fingerprint, người duyệt, split và SHA-256
   crop. CSV thuận tiện kiểm tra thủ công; script đánh giá dùng JSON.

Database lưu nhãn và lịch sử; ảnh lưu riêng trong `OCR_REVIEW_ROOT`. Sao lưu
đầy đủ cần cả database và thư mục ảnh. Không đưa nhãn, ảnh hoặc báo cáo chứa
biển xe thật vào Git. Tài nguyên cục bộ hiện được Git bỏ qua.

Dùng [backup/restore workspace](BACKUP_RESTORE.md) để đóng gói database và các
ảnh tham chiếu thành một bản có checksum. API cũng kiểm tra ảnh khi tải và
trước khi lưu nhãn; ảnh thay đổi/hỏng phải được khôi phục trước khi duyệt tiếp.

## Đánh giá và so sánh model

Sau khi lưu JSON xuất từ giao diện, chạy:

```bash
python scripts/evaluate_ocr.py --env-file .env.public-test \
  --manifest path/to/ocr-test.json --output runs/ocr_review/baseline

python scripts/evaluate_ocr.py --env-file .env.public-test \
  --manifest path/to/ocr-test.json --weights path/to/other-ocr.onnx \
  --baseline runs/ocr_review/baseline/results.json --output runs/ocr_review/comparison
```

Checkpoint mới phải tương thích backend/config đang chọn. Có `--backend crnn`
hoặc `--backend cct-onnx`, `--config` và `--media-root` khi đổi backend hoặc máy.

Mặc định từ chối bộ còn mẫu chờ duyệt hoặc chưa có nhãn đọc được. Muốn kiểm tra
tạm một phần đã duyệt có thể dùng `--allow-partial`; báo cáo ghi rõ `partial` và
số mẫu bị loại, không coi đó là kết quả hoàn chỉnh của bộ test.

`results.json` ghi exact match, CER, số dự đoán qua ngưỡng confidence, số qua
ngưỡng nhưng sai, đúng nhưng bị từ chối, latency, hash trọng số/config và từng
ảnh sai. Đây là OCR trên **crop bbox gốc**, không phải chỉ số end-to-end của
detector hoặc khả năng cấp quyền đỗ. So sánh baseline chỉ được phép khi cùng
fingerprint dữ liệu, split, mẫu đánh giá và ngưỡng confidence. Nhãn sửa thì cần
đánh giá lại cả hai model trên snapshot mới. Không tự đổi model đang chạy.

Với nhãn có sẵn từ OpenALPR, đã chạy kiểm tra công cụ trên 36 crop: đúng 31/36,
CER 2,52%; chạy lại cùng cấu hình cho cùng kết quả. Đây không phải kết quả OCR
Việt Nam. 77 crop Việt Nam hiện còn chờ người duyệt; chưa có số đo OCR cho bộ đó.

## Xác nhận xe rời ô

Tab **Phiên đỗ & hóa đơn** có danh sách **Cần xác nhận xe ra**. Khi một ô được
xác nhận `empty` mà vẫn có phiên mở, hệ thống ghi yêu cầu gắn với phiên đó.
Worker vẫn phải qua chuỗi xác nhận vắng xe; ảnh tải thủ công là quan sát một lần.

- Chọn **Kiểm tra**, đối chiếu xe/camera rồi nhập người xác nhận và đánh dấu đã kiểm tra.
- **Xác nhận xe đã ra và chốt phí** mặc định dùng thời điểm hệ thống xác nhận
  vắng. Có thể điều chỉnh trong khoảng từ thời điểm này đến hiện tại và phải
  ghi lý do khi điều chỉnh. Đây là thời điểm quan sát, không tự chứng minh giờ
  xe thật sự rời; cần người vận hành kiểm tra.
- **Giữ phiên mở** đóng yêu cầu xem xét, không đóng phiên và không thu tiền.
- Mất phủ camera, thấy xe trở lại hoặc checkout thủ công hủy yêu cầu cũ. Không
  thể xác nhận lặp hay xác nhận yêu cầu đã bị hủy.
- Chốt phí không đồng nghĩa đã thu tiền; thanh toán và chống thu trùng vẫn là
  bước riêng. Lịch sử xác nhận giữ người duyệt, ghi chú, thời điểm xác nhận và giờ ra được chọn.

Chỉ luồng xác nhận có bằng chứng vắng còn hiệu lực mới được chốt theo thời điểm
quan sát trước đó. Checkout thủ công thông thường vẫn chặn lùi trước quan sát
mới nhất. Xác nhận không ghi đè hoặc làm lùi timestamp quan sát camera.

## Sức khỏe hệ thống

Tab **Sức khỏe hệ thống** cập nhật mỗi năm giây khi đang mở: RAM/CPU tiến trình,
database, model đã nạp, trạng thái camera, tuổi frame, lỗi và hàng đợi ngoại hình.
Camera đang chạy nhưng frame cũ hơn ngưỡng được cảnh báo. CPU là phần trăm tiến
trình, có thể vượt 100% trên nhiều lõi; lần đọc đầu chưa đại diện tải ổn định.

API `GET /parking/system/health` yêu cầu cùng khóa nghiệp vụ. Không trả nguồn
camera, credentials hoặc nội dung ảnh. Kết quả VLM là lần phân tích đã ghi nhận
gần nhất; endpoint không gọi thử dịch vụ VLM mỗi lần tải trạng thái.

## Bằng chứng và kiểm tra

- `python -m pytest -q` và `python scripts/test_dashboard_dom.py`: API, revision,
  phân quyền, xuất nhãn, duyệt qua giao diện, xác nhận xe ra và hệ thống.
- `runs/ocr_review/evaluator-check/`: nhãn upstream OpenALPR, baseline và lần đối chiếu.
- `runs/ocr_review/pending-refusal.txt`: từ chối đánh giá 77 nhãn chưa duyệt.
- `runs/ocr_review/full-integration-001/results.json`: model thật, API, phí,
  hồi quy hiện diện và luồng xác nhận xe ra với ảnh xe thật + frame trống kiểm soát.
- `runs/ocr_review/browser/`: ảnh desktop/mobile và bài thử Chrome. Những thao
  tác lưu nhãn tự động chỉ dùng fixture tổng hợp trong database thử riêng.

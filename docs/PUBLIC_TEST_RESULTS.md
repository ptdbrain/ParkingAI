# Kết quả thử nghiệm model công khai

Ngày chạy: 18/11/2026. Máy thử: AMD Ryzen 7 8845HS, RAM khoảng 31 GiB,
suy luận CPU, Python 3.12. Hướng dẫn chạy lại: [PUBLIC_TESTING.md](PUBLIC_TESTING.md).

Đã bổ sung công cụ duyệt/đánh giá OCR, xác nhận xe ra và sức khỏe hệ thống;
xem [OCR_REVIEW.md](OCR_REVIEW.md). 77 crop Việt Nam đã nhập cùng gợi ý OCR,
vẫn chờ người duyệt và chưa được dùng để báo accuracy OCR. Bài đánh giá crop
với 36 nhãn OpenALPR có sẵn cho kết quả 31/36, CER 2,52%; chạy lại cùng cấu hình
cho cùng kết quả. Bài tích hợp mới dùng model thật, có thêm ảnh xe và frame
trống kiểm soát để kiểm tra xác nhận xe ra; báo cáo ở
`runs/ocr_review/full-integration-001/results.json`. Đây không phải video có
nhãn thời điểm xe rời thực tế.

## Cập nhật sau sửa hiện diện xe và giảm gọi lặp

- Pipeline đã tích hợp detector xe COCO; có xe nhưng không đọc được biển
  cho `vehicle_present`, hiển thị “Có xe, chưa rõ biển” trên dashboard.
  Model hiện diện không sẵn sàng cho `unknown`. Camera cần năm lần liên
  tiếp không thấy xe/biển mới xác nhận trống; phiên đỗ không tự đóng.
- Chạy lại video: giây 35 và 50 đều có `vehicle_present`. Bài hồi quy đạt,
  các luồng tính phí và backup vẫn đạt. Đây chưa phải số đo occupancy tại bãi.
- Với Re-ID/VLM thật, 30 lần gửi cùng ảnh chỉ nhận một tác vụ; sau khi xử lý,
  gửi thêm ảnh lặp cũng bị bỏ qua. Không phát sinh thay đổi doanh thu.
- Cạnh dài ảnh VLM giảm xuống tối đa 512 pixel. Trong lúc một bài tải khác
  chạy song song, một yêu cầu API mất khoảng 33,9 giây. Chưa chứng minh giảm
  latency suy luận; cải thiện đã đo được là giảm số lần gọi trùng.
- So sánh padding 0 / 0,025 / 0,05 / 0,1 không cải thiện số biển đọc đúng;
  giữ 0,05. Ghép hai dòng giảm kết quả từ 25/36 xuống 22/36 trên mẫu này,
  nên không bật trong runtime. Validation 18 ảnh chọn cách hiện tại;
  comparison 18 ảnh đọc đúng 12/18. Đây là phân tích thăm dò trên ảnh đã xem.
- Dashboard đã kiểm tra bằng DOM và Chrome thật ở desktop/mobile; trạng
  thái mới có màu vàng và nhãn riêng. Đã sửa phản hồi xác thực cũ có thể
  ghi đè thông báo kết nối mới khi trang vừa mở.
- Bài bốn worker 15 phút: xử lý tổng 6.905 frame, 60 lỗi đọc giả lập và
  bốn lần dựng lại dịch vụ; giữ nguyên một phiên đỗ, không phát sinh tiền
  thu, dừng được toàn bộ worker. RSS cao nhất trong các mẫu đo là 1.526,5 MiB.
  Đây là kiểm tra cục bộ có giới hạn, chưa chứng minh độ ổn định nhiều giờ.
- Sau khi chuyển ANPR sang một luồng suy luận chung, bài bốn worker 10 phút
  xử lý 4.647 frame, vượt 40 lỗi đọc giả lập và ba lần dựng lại dịch vụ.
  RSS cao nhất trong các mẫu đo là 1.394,4 MiB, dưới ngân sách 2.048 MiB;
  vẫn giữ một phiên đỗ và doanh thu bằng 0. Tất cả worker dừng được.
  Hai bài khác thời lượng và có lúc chạy cùng tác vụ khác, nên không dùng
  chúng để khẳng định một tỷ lệ cải thiện bộ nhớ hoặc thông lượng.

Các số liệu ở bảng dưới là lần thử ban đầu, trước khi tích hợp detector xe.

## Tài nguyên và cấu hình

Đã xác minh 81/81 tệp trong danh mục tải, không có lỗi còn tồn đọng:
detector biển YOLO11n ONNX, OCR CCT XS v2 global, detector xe YOLO11n,
36 ảnh OpenALPR kèm nhãn, video Pexels 60 giây 1080p và runtime Ollama.
Re-ID dùng `vehicle-reid-0001` ONNX. Qwen3-VL 4B Instruct Q4_K_M được tải
riêng qua registry Ollama và kiểm tra SHA-256 từng blob; model khoảng 3,34 GB.
Digest manifest VLM:
`84f7ed8042fa7cdbd902f7dcb7d0370e032095047cc3244179f263b77b5bc318`.

Nguồn, revision, giấy phép và checksum nằm trong [danh mục](public_test_assets.json).
Tất cả model, media, database thử và báo cáo thô được giữ cục bộ, ngoài Git.
Backend OCR công khai là tùy chọn; mặc định của dự án vẫn dùng CRNN.

## Kết quả định lượng

| Bài thử | Kết quả quan sát |
| --- | --- |
| OpenALPR, 36 ảnh/36 biển, bbox IoU ≥ 0,5 | Phát hiện đúng 27/36, recall 75% |
| Đọc đúng toàn biển sau phát hiện | 25/36, 69,44% |
| OCR trên crop bbox nhãn gốc | 31/36, 86,11%; CER 2,52% |
| COCO Việt Nam có sẵn, 85 ảnh/77 biển | TP 76, FP 10, FN 1; precision 88,37%, recall 98,70% |
| Bốn worker phát lại video đồng thời | 20 frame/worker trong 10,05 giây; tổng khoảng 7,96 frame/giây |
| Bộ nhớ tiến trình bài tải | RSS 724,9 → 1.147,6 MiB |
| Re-ID thật | Vector 512 chiều, chuẩn L2 bằng 1 |
| Re-ID + VLM qua HTTP và SQLite | `complete`, không có lỗi; khoảng 25,88 giây cho một ảnh |

Detector ONNX chạy ở kích thước 640, confidence 0,25, padding crop 0,05.
Thử thêm detector PT ở 1280 không cải thiện: vẫn phát hiện 27/36 và chỉ
đọc đúng 23/36. Vì vậy profile thử tiếp tục dùng ONNX 640.
Thời gian trung bình pipeline ảnh của lần chạy cuối khoảng 41 ms, gồm lần
nạp đầu; không phải benchmark FPS tối đa hoặc SLA. Bốn worker cùng phát lại
một video, được lấy mẫu mỗi 0,5 giây; chưa đại diện bốn camera vật lý.

COCO chỉ liệt kê 85 ảnh có nhãn, dù thư mục chứa 285 file ảnh. Bộ này không
có nhãn chuỗi OCR đầy đủ: hai trường hợp khớp tên file không được tính là
độ chính xác OCR Việt Nam. Chưa xác minh trùng lặp với dữ liệu train của
model công khai; các số đo trên chỉ dùng để chẩn đoán mẫu thử.

## Các luồng tích hợp đã chạy qua

- Ảnh thật đi qua FastAPI, tạo phiên đúng ô và không tạo phiên trùng;
  nhận cảnh báo sai xe và hợp đồng hết hạn.
- Phiên 90 phút tính 20.000 đồng với biểu phí fixture, chặn thanh toán lần
  hai; backup/restore giữ nguyên số tiền đã thu.
- Worker đọc video thật, trả snapshot JPEG, dừng được; bốn luồng không
  tạo thu phí cho xe chưa đăng ký.
- `/parking/vehicles/analyze` dùng Re-ID/VLM thật, lưu kết quả và đọc lại
  qua `/parking/vehicles/insights`; không thay đổi doanh thu.
- `/ready` nạp model thật thành công; dashboard trả HTTP 200 ở profile thử.

VLM trả mô tả một chiếc SUV bạc và gợi ý hãng/model. Prompt v1 trả loại
`unknown` dù mô tả được xe; prompt v2 bổ sung quy tắc SUV thuộc `car` và
lần chạy lại trả `car`. Chưa có bộ nhãn ngoại hình để xác nhận accuracy
hãng/model/màu hoặc độ chính xác Re-ID qua nhiều camera. Confidence do
model trả về chưa được hiệu chuẩn thành xác suất đúng.

## Những điểm còn phải xử lý trước vận hành

1. **Chất lượng hiện diện xe:** lỗi suy ra trống chỉ từ biển đã sửa và có
   hồi quy trên hai khung hình cũ. Detector xe vẫn có thể bỏ sót, nhất là xe
   máy, che khuất hoặc ban đêm; cần đánh giá ROI và nhãn occupancy tại bãi.
2. **Đánh giá tại bãi:** cần tập Việt Nam có nhãn đầy đủ chuỗi biển, xe vào/ra,
   ô đỗ và danh tính qua camera, gồm ban đêm, mưa, lóa và che khuất. Cần chọn
   ngưỡng xác nhận từ tập validation và chốt số đo trên tập test tách riêng.
3. **Chạy bền:** cần video bãi đỗ hoặc RTSP thực tế để thử nhiều giờ, mất mạng,
   khởi động lại, tăng số camera và theo dõi RAM/độ trễ/hàng đợi VLM. Bài tải
   tải cục bộ chưa đủ kết luận ổn định lâu dài trên camera vật lý.

Không dùng kết quả `passed` của bài tích hợp để khẳng định model sẵn sàng
vận hành: mẫu OpenALPR vẫn chỉ đọc đúng toàn biển 69,44%; cả detector xe và
detector biển còn cần được đánh giá trên dữ liệu triển khai.

## Bằng chứng cục bộ

- `runs/public_test/downloads.json`: kết quả kiểm tra 81 tài nguyên.
- `runs/public_test/ollama-tags.json`: digest, tên và kích thước VLM đã cài.
- `runs/public_test/run-006-live-api/results.json`: lần chạy cuối qua API,
  của bản trước sửa hiện diện xe.
- `runs/public_test/run-008-occupancy-dedup/results.json`: bài hồi quy có
  detector xe và hàng đợi Re-ID/VLM thật.
- `runs/public_test/run-009-shared-inference/results.json`: hồi quy API,
  thu phí và video sau khi dùng một luồng suy luận chung; không yêu cầu VLM.
- `runs/public_test/ocr-crop-comparison-001/results.json`: đối chiếu tám cấu hình OCR.
- `runs/public_test/soak-occupancy-002-smoke/results.json`: hai worker, lỗi
  đọc và dựng lại dịch vụ, có kiểm tra giới hạn RAM và tiến triển.
- `runs/public_test/soak-occupancy-001/results.json`: bài bốn worker 15 phút.
- `runs/public_test/soak-occupancy-003-inference-thread/results.json`: bài
  bốn worker 10 phút với luồng suy luận chung, giới hạn RAM và kiểm tra tiến triển.
- `runs/public_test/ui-occupancy/desktop.png` và `mobile.png`: giao diện dùng
  trạng thái nhận từ khung hình video thật, database thử riêng.
- `runs/public_test/vietnam-coco-640/results.json`: kết quả từng ảnh Việt Nam.
- `runs/public_test/run-003-pt1280/results.json`: đối chiếu detector PT 1280.

Bổ sung tracking ID/quỹ đạo theo nguồn và CLI xuất video/JSONL; kết quả chạy
model thật và giới hạn được ghi riêng trong [TRACKING.md](TRACKING.md).

Bộ kiểm thử mã nguồn sau tích hợp tracking: 189 test pytest đạt; Ruff đạt. Đã bổ sung backup/restore
database và ảnh duyệt, kiểm tra round-trip thật ở
`runs/workspace_backup/roundtrip-002.json`; hướng dẫn ở [BACKUP_RESTORE.md](BACKUP_RESTORE.md).
Các test mô phỏng và test model thật được báo cáo riêng như trên.

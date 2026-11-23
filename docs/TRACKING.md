# Tracking, ROI đa giác và phát lại lịch sử

Hệ thống theo dõi xe trên toàn khung hình. Khóa track là
`(camera_id, session_id, track_id)`. Không cần biển số hoặc vùng đỗ để tạo ID;
`regions: []` chạy tracking riêng, không tạo nghiệp vụ đỗ xe.

## Giữ ID và chọn ảnh

Tracker dự đoán chuyển động tâm hộp và ghép Hungarian theo hình học. Re-ID OSNet
đã có được dùng thêm khi có nhiều ứng viên hoặc cần khởi tạo đặc trưng; tối đa
bốn crop mỗi frame xử lý. Chỉ ghép trong giới hạn hình học và timeout hiện tại;
cosine tối thiểu 0,8, chi phí 70% hình học + 30% ngoại hình. Đây là ngưỡng khởi
đầu, không phải xác suất đúng. Xe máy dùng hình học. Model lỗi sẽ quay về hình
học, có bộ đếm và khoảng chờ 30 giây trước khi thử trích đặc trưng lại.

`TRACKING_REID_ENABLED=false` tắt nhánh ngoại hình để chạy đối chứng. Các biến
cũ vẫn áp dụng: `TRACKING_MAX_AGE=3`, `TRACKING_TRAIL_POINTS=64`,
`TRACKING_MIN_HITS=2`. Mỗi camera giữ tối đa 128 track hoạt động và 128 track
kết thúc gần nhất trong RAM. Restart tạo phiên mới; không nối ID xuyên camera.

Crop lấy riêng từng xe, tối thiểu 64×64, ưu tiên confidence, độ nét và kích thước;
ảnh chạm biên bị giảm điểm. Mỗi track cập nhật ứng viên tối đa một lần/giây,
ảnh lưu giới hạn cạnh 512; tối đa bốn ảnh mới được đưa sang archive mỗi frame.
Biển quan sát gắn vào bbox xe nhỏ nhất chứa tâm biển, cần hai lần khớp liên tiếp.
Đây là biển quan sát, không tự sửa xe đăng ký hoặc quyền đỗ.

Khi track được xác nhận, ảnh đại diện gửi vào hàng đợi Re-ID/VLM hiện có, kể cả
khi không vẽ ROI. Chỉ một tác vụ chờ/đang chạy mỗi track; lỗi có thể thử lại sau
30 giây khi track còn hoạt động. Không chạy thêm tác vụ ROI trùng trong worker.
Kết quả trả muộn giữ tham chiếu track ban đầu, không gắn sang track mới.

## Vẽ vùng đỗ

Tab **Camera** có hai chế độ: kéo rectangle hoặc click 3–8 đỉnh đa giác lồi,
nhấn **Hoàn tất đa giác**. Có nút bỏ đỉnh cuối. Vùng phải có diện tích, không tự
cắt và không chồng diện tích với vùng khác; được chung cạnh.

API `/cameras` nhận mỗi region với đúng một trong hai trường:

```json
{"spot_id":"A-01","polygon":[[0.1,0.1],[0.8,0.15],[0.7,0.8],[0.2,0.7]]}
```

Dạng cũ `{"spot_id":"A-01","bbox":[0.1,0.1,0.8,0.8]}` vẫn hoạt động.
Tọa độ chuẩn hóa `[0,1]`. Biển ở cạnh chung chọn một vùng theo thứ tự `spot_id`.
Hiện diện xe dùng diện tích giao thực với đa giác, ít nhất 25% hình nhỏ hơn.
Sơ đồ bãi vẫn độc lập với vùng ảnh. Hệ thống chưa tự phát hiện vạch/ô đỗ.

## Lịch sử và phát lại

Tab **Lịch sử tracking** lọc camera, thời gian, biển; chọn phiên rồi track để xem
ảnh đại diện, quỹ đạo và kết quả AI. Nguồn file phát lại video gốc và overlay
track được chọn, bắt đầu gần thời điểm xe xuất hiện. Timestamp lấy số frame/FPS,
không lấy tốc độ CPU. Nguồn FPS không hợp lệ dùng 25 FPS. Live dùng monotonic.

API mới, tất cả dùng `X-API-Key` khi khóa được cấu hình:

- `GET /tracking/runs?camera_id=...&since=...&until=...&plate=...&limit=50&offset=0`
- `GET /tracking/runs/{session_id}` và `/tracks`
- `GET /tracking/runs/{session_id}/tracks/{track_id}`
- Các hậu tố `/points?limit=1000&offset=0`, `/image`, `/insights` cho từng track.
- `GET /tracking/runs/{session_id}/video`: kiểm tra nguồn và SHA-256, hỗ trợ HTTP Range.
- API trực tiếp `GET /cameras/{camera_id}/tracks` và `/snapshot` vẫn hoạt động.

Trình phát ưu tiên MP4 H.264; codec trình duyệt không hỗ trợ sẽ báo lỗi, không
chuyển mã tự động. Dashboard tải video bằng fetch có xác thực thành blob trước
khi phát; file lớn cần bộ nhớ và thời gian tải tương ứng. Endpoint server hỗ trợ
Range cho client cần đọc từng phần. API key không nằm trong URL. Nguồn bị thay,
mất hoặc ra ngoài `CAMERA_MEDIA_ROOT` sẽ không được phát lại. RTSP/webcam chưa
được ghi hình: chỉ có lịch sử, ảnh đại diện và quỹ đạo. Overlay không vẽ box nếu
quan sát gần nhất cách thời gian phát hơn một giây; không suy ra quan sát bị thiếu.

## Lưu trữ, khôi phục và giới hạn

SQLite giữ phiên, metadata track và các điểm mới theo frame, không ghi lặp cả đuôi.
Một worker ghi nền, queue 64 batch, gom trong tối đa một giây. Queue đầy/ghi lỗi
có bộ đếm và cờ thiếu dữ liệu; tracking tiếp tục. Restart đánh dấu phiên chưa
kết thúc là `interrupted`, không nối ID cũ.

Dọn lịch sử sau mỗi 60 batch hoặc kết thúc phiên: mặc định bảy ngày,
500.000 điểm, 1 GiB ảnh đại diện. Ưu tiên xóa phiên kết thúc cũ; nếu chỉ còn phiên
đang chạy và vượt ngân sách điểm thì xóa điểm cũ, đánh dấu thiếu dữ liệu.
Không xóa video nguồn. Ảnh nằm trong `OCR_REVIEW_ROOT/tracking/`; dung lượng
SQLite trên đĩa có thể chưa giảm ngay sau DELETE do SQLite tái sử dụng trang.

Backup workspace tự bao gồm ảnh track được snapshot tham chiếu, kiểm checksum;
backup cũ vẫn đọc được. Sau restore, cấu hình `OCR_REVIEW_ROOT` tới thư mục
`media` được khôi phục. Video nguồn, model và cấu hình riêng sao lưu riêng.

CLI `scripts/track_video.py` vẫn xuất `tracked.mp4`, `tracks.jsonl`, `summary.json`
không cần API/OCR/ROI; CLI này hiện dùng tracker hình học, không nhánh Re-ID và
archive của worker camera. Xem `--help` cho lấy mẫu frame và thư mục đầu ra.

## Bằng chứng kiểm tra

- 189 test pytest đạt; Ruff, kiểm tra DOM và syntax JavaScript đạt.
- Chrome thật đã kiểm tra chọn track, ảnh, phát/seek video, lưu đa giác, logout;
  ảnh desktop/mobile ở `runs/tracking/upgrade-check/replay-*.png`.
- `runs/tracking/upgrade-check-final/results.json`: hai bài smoke model thật,
  bật/tắt Re-ID, archive và HTTP Range. Thứ tự chạy/cold start khác nhau nên
  không lấy chênh lệch thời gian để kết luận Re-ID cải thiện tốc độ.
- Bài CLI trước đó: video đường phố 60 giây, 600 frame đầu ra, kiểm tra ở
  `runs/tracking/public-video-002/verification.json`. 144 ID tạo ra không phải
  số xe thực tế. Chưa có nhãn để báo IDF1/HOTA hoặc tỷ lệ cải thiện giữ ID.

Re-ID chưa được fine-tune cho bãi cụ thể. Xe giống nhau, che khuất lâu, đổi hướng,
camera rung và lấy mẫu thưa vẫn có thể đổi ID/ghép sai. VLM là thông tin hỗ trợ;
các tính năng này không tự đóng phiên hoặc ghi nhận thanh toán.

Bài smoke cuối (`upgrade-check-final/summary.json`) lấy 17 mẫu sau ba frame đầu
cho mỗi cấu hình: p95 riêng bước tracking khoảng 1,06 ms khi tắt Re-ID và
121,24 ms khi bật; RSS cao nhất trong các mẫu lần lượt 690,3/771,5 MiB.
Đây là phép đo ngắn trên CPU, có cold start/thứ tự khác nhau; không phải SLA,
không quy toàn bộ chênh lệch RAM cho Re-ID. Thời gian toàn pipeline gồm thêm
nhận diện biển/OCR và xử lý giao diện, chưa nằm trong con số p95 tracking này.

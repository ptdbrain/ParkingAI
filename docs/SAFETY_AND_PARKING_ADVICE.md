# Cảnh báo an toàn và gợi ý đỗ

## Khởi động và phạm vi

```bash
.venv-parking/bin/python scripts/fetch_public_assets.py --only fire_smoke_detector
.venv-parking/bin/python scripts/run_api.py --env-file .env.public-test
```

Profile public phục vụ dashboard ở cổng 8088. Dùng khóa cấu hình của profile.
Không cần camera thật: nguồn file vẫn đi qua tracking, bộ luật và cảnh báo.
Tạo camera và vùng chỗ đỗ như hướng dẫn [TRACKING.md](TRACKING.md).
Hai tab mới là **An toàn** và **Gợi ý đỗ**.

Cảnh báo là nghi vấn để người vận hành kiểm tra. Không tự xác nhận cháy,
va chạm, tốc độ km/h; không điều khiển barie hoặc sửa phí/quyền sử dụng.
Camera phải cố định; camera rung/di chuyển có thể gây sai luật chuyển động.

## Vùng giám sát và luật

Trong **An toàn**, nhập mã/tên vùng và mã camera đã cấu hình. Chọn ảnh hoặc
lấy snapshot, click 3–8 đỉnh của đa giác lồi. Vùng giám sát độc lập với ROI
chỗ đỗ và được phép chồng nhau. Chọn luật và thời gian xác nhận rồi lưu.
Camera phải dừng trước khi chỉnh luật. Với ngược chiều, vẽ hai điểm đầu/cuối
cho hướng cho phép. Chọn vùng trong danh sách để sửa hoặc tắt.

| Luật | Thời gian mặc định | Điều kiện |
| --- | --- | --- |
| Vào vùng cấm | 2 giây | Track xác nhận, điểm giữa đáy bbox nằm trong vùng |
| Chắn lối/cấm dừng | 30 giây | Xe gần như đứng yên trong vùng |
| Nghi vấn đỗ lấn ô | 10 giây | Xe đứng yên, phần dưới bbox giao ít nhất hai ROI chỗ đỗ |
| Đi ngược chiều | 3 giây | Ít nhất 5 điểm quỹ đạo trong cửa sổ 3 giây, dịch chuyển chuẩn hóa >=0,05 và cosine hướng <-0,7 |
| Người trong làn xe | 2 giây | Ít nhất 3 quan sát người confidence >=0,5 trong vùng |
| Nghi vấn khói/lửa | 2 giây | Ít nhất 3 quan sát confidence >=0,5, tâm bbox trong vùng |

Đứng yên: dịch chuyển tâm trên đường chéo ảnh dưới 0,01/giây, có ít nhất
một giây lịch sử trong cửa sổ năm giây. Các giá trị là điểm khởi đầu, chưa
được tối ưu trên bãi cụ thể. Bbox phần dưới không phải diện tích tiếp đất thật.

Mỗi tình huống liên tục gộp theo camera/vùng/luật, không tạo lại chỉ vì đổi ID.
Sau 10 giây quan sát hợp lệ không còn điều kiện, đánh dấu `inactive`.
Mất camera/model chuyển `unknown`, không tự kết luận nguy hiểm đã hết.
Đổi cấu hình vùng cũng khiến các sự kiện đang mở cần được kiểm tra lại.

**Đã xem**, **Đã xử lý**, **Báo sai** lưu người, ghi chú và lịch sử thao tác.
Trạng thái xử lý tách khỏi `active/unknown/inactive`: thao tác xác nhận không
làm biến mất dấu hiệu còn đang diễn ra. Báo sai bắt buộc ghi lý do.
Âm thanh chỉ bật sau thao tác người dùng, chỉ báo sự kiện nguy hiểm mới;
không phát lại do refresh hoặc phát các sự kiện cũ vừa tải. Có thể tắt âm thanh.

## Model và xử lý nền

Nhận diện người dùng chung lần suy luận YOLO COCO với detector xe; ảnh người
không tạo vehicle track hoặc nhận diện danh tính người. Lỗi đánh giá người
khác với kết quả không có người.

Khói/lửa dùng `rabahdev/fire-smoke-yolov8n`, `best.pt`, AGPL-3.0:
- Revision `13017fe8af477c25f5298d168e2dfede4b000753`.
- SHA-256 `b91633799ceb052c814b4f8b77a37efc9a40f002d528df97d74463585fa4f28f`.
- Lớp `0=smoke`, `1=fire`; đầu vào 640, CPU, confidence 0,5.
- Đường dẫn đổi bằng `SAFETY_DETECTOR_WEIGHTS`. Bật khi chọn luật khói/lửa
  cho camera; backend nạp và kiểm tên lớp trước khi lưu cấu hình bật.

Bộ luật và model khói/lửa dùng hai worker nền riêng. Mỗi worker chỉ giữ frame
mới nhất cho tối đa tám camera; khói/lửa lấy mẫu tối đa một frame/giây theo
thời gian nguồn. Không dùng VLM để quyết định có phát cảnh báo không. Kết quả
trả muộn sau dừng nguồn/đổi phiên bị loại. Hàng đợi, frame bị bỏ, lỗi và độ trễ
có ở `/parking/safety/status`, tab An toàn và dữ liệu sức khỏe hệ thống.
Không bảo đảm suy luận mọi frame hoặc độ trễ cảnh báo cố định khi CPU quá tải.

## Gợi ý chỗ đỗ

1. Đặt quyền đề xuất cho từng ô: loại xe, cho khách vãng lai hoặc chỉ xe có
   quyền, và có loại ô đó khỏi gợi ý hay không. Mặc định không tự mở ô hợp đồng
   cho khách; ô public vẫn không được vượt quyền xe/hợp đồng đang được gán.
2. Nhập biển, loại xe và điểm vào trên sơ đồ 2000×1200.
3. Hệ thống chọn tối đa ba ô trống có quan sát hợp lệ trong 15 giây, không có
   phiên, không khóa, đúng quyền và không giao vùng nguy hiểm chưa hết.
4. Xếp theo khoảng cách tâm ô tới điểm vào, rồi giá giờ và mã ô. Tô xanh các
   lựa chọn trên sơ đồ. Khoảng cách là đơn vị sơ đồ, không phải mét/tuyến đi.
5. Chọn ô sẽ kiểm tra lại trạng thái; nếu thay đổi trả HTTP 409. Không tạo
   giữ chỗ, phiên đỗ hoặc miễn kiểm tra khi xe thực sự tới.

Ngày hợp đồng được kiểm tra tại thời gian UTC hiện tại. Không tự suy ra kích
thước vật lý ô/xe, chỗ sạc hay quyền ưu tiên từ video.

## Đề xuất vùng ô đỗ

Chọn camera, tải ảnh tham chiếu hoặc để trống để dùng video file. Tác vụ chạy
nền, tối đa bốn tác vụ chờ/đang chạy. Nguồn trực tiếp cần tải ảnh tham chiếu.
Video lấy tối đa 20 frame trong 10 giây đầu để tạo nền trung vị; ảnh giới hạn
cạnh 1280. Dùng Canny, Hough và contour tứ giác lồi, lọc diện tích, trùng vùng
và ROI đã cấu hình. Điểm hiển thị là xếp hạng hình học, không phải xác suất.

Chọn ứng viên, sửa đỉnh hoặc vẽ lại bốn điểm, nhập mã ô đã tạo, xác nhận rồi lưu.
Backend kiểm tra camera đã dừng, vùng hợp lệ/không chồng lấn và nguồn không đổi;
ứng viên chưa duyệt không ảnh hưởng bãi. Không ép tạo kết quả khi vạch không rõ.
Bóng đổ, biển quảng cáo hoặc đường bao xe có thể tạo ứng viên sai; chưa có
model phân biệt ngữ nghĩa vạch đỗ hay khả năng suy ra ô đang bị che.

## API, dữ liệu và kiểm tra

Các API dưới `/parking` dùng khóa hiện tại:
- `GET|POST /parking/safety/zones`.
- `GET /parking/safety/status` và `/parking/safety/events?camera_id=...&limit=50&offset=0`.
- `GET /parking/safety/events/{id}`, `/image`; `POST .../{id}/action`.
- `GET /parking/recommendations/preferences`; `PUT .../preferences/{spot_id}`.
- `POST /parking/recommendations` và `/confirm`: `{plate,kind,entry:[x,y],spot_id?}`.
- `POST /parking/layout-proposals?camera_id=...`: ảnh nhị phân hoặc body rỗng.
- `GET /parking/layout-proposals/{id}`, `/image`; `POST .../{id}/accept`.

Ảnh bằng chứng giữ bảy ngày từ lần chụp; sự kiện và lịch sử xử lý vẫn giữ lại.
Ảnh tốt hơn có thể thay ảnh đại diện cùng sự kiện, kèm lại thời điểm nguồn
để phát đúng video. Ảnh layout hết hạn sau bảy ngày; phải tạo đề xuất mới để duyệt.
Dọn ảnh khi khởi động, định kỳ trong quá trình đánh giá và khi tạo đề xuất mới.
Backup workspace bao gồm các ảnh được SQLite tham chiếu và kiểm SHA-256;
video nguồn vẫn sao lưu riêng. RTSP/webcam chưa có ghi hình để phát lại.

Bằng chứng cục bộ:
- 207 test pytest đạt; Ruff, syntax JavaScript và DOM đạt.
- `runs/safety/model-check/results.json`: model thật nạp đúng lớp và chạy trên
  ảnh trống, có nhánh COCO người; không phải đánh giá phát hiện cháy.
- `runs/safety/integration/results.json`: 10 frame video đường phố qua API,
  cảnh báo xe vào vùng đã đặt, năm tác vụ khói/lửa xử lý; dừng camera chuyển
  cảnh báo sang unknown, không tạo phiên hay tiền thu.
- `runs/safety/browser/`: Chrome trên desktop/mobile với fixture ghi rõ synthetic,
  kiểm tra bằng chứng, xác nhận, replay, bật âm thanh, gợi ý đúng quyền và duyệt
  vùng. Các ảnh/checkpoint/báo cáo thô ở ngoài Git.

Chưa có benchmark sự kiện gán nhãn tại bãi: không báo precision/recall cảnh báo,
số cảnh báo giả mỗi giờ hoặc khả năng giảm tai nạn. Muốn đánh giá, cần nhãn
người duyệt cho cả ca nguy hiểm và ca dễ nhầm như hơi nước, đèn pha, bóng đổ.

# Sao lưu database và ảnh duyệt OCR

`scripts/backup_workspace.py` tạo một archive ZIP gồm snapshot SQLite và các
ảnh gốc/crop được snapshot đó tham chiếu. Nhãn, lịch sử sửa, dự đoán, phiên đỗ,
hợp đồng và khoản đã thu nằm trong database nên được giữ cùng nhau.

Model, video nguồn và `.env` không nằm trong archive. Các ảnh không được
database tham chiếu cũng không được đưa vào backup. Cần giữ cấu hình và model
riêng để chạy lại dịch vụ sau khi khôi phục.

## Tạo và kiểm tra backup

Chạy từ thư mục gốc với môi trường Python 3.12:

```bash
source .venv-parking/bin/activate
python scripts/backup_workspace.py create --env-file .env.public-test \
  --output backups/parking-review-2026-11-18.zip

python scripts/backup_workspace.py verify \
  --archive backups/parking-review-2026-11-18.zip
```

Với cấu hình vận hành riêng, đổi `--env-file` hoặc dùng `--database` và
`--media-root`. Lệnh không ghi đè archive đã tồn tại; dùng tên mới mỗi lần.

Snapshot lấy qua SQLite Backup API, không sao chép trực tiếp một file database
đang ghi. Database dùng WAL cũng được đóng gói thành snapshot độc lập không
cần file `-wal`/`-shm`. Ảnh được đối chiếu SHA-256 với các bản ghi trong chính
snapshot; ảnh thiếu hoặc bị thay đổi làm backup thất bại trước khi công bố file.

Archive được kiểm tra trước khi xuất hiện ở đường dẫn đích. `verify` kiểm tra
manifest, tên/kích thước thành phần, checksum, SQLite integrity/foreign keys
và quan hệ tham chiếu ảnh. Nó dùng database tạm để kiểm tra, không thay đổi
database đang vận hành hoặc tạo một workspace khôi phục.

Giới hạn mặc định là 4 GiB dữ liệu giải nén, tối đa 100.000 thành phần và
manifest 8 MiB. Có thể tăng giới hạn dung lượng bằng `--max-bytes` ở cả ba lệnh.
Chừa dung lượng tạm cho snapshot database khi tạo/kiểm tra và toàn bộ dữ liệu
khi khôi phục.

Backup chứa dữ liệu khách hàng, nhãn và cấu hình camera trong SQLite, có thể
gồm URL đăng nhập camera. File mới có quyền `0600` trên hệ hỗ trợ quyền POSIX;
thư mục khôi phục có quyền `0700`. Bảo vệ archive như database gốc; không đưa
archive hoặc dữ liệu khôi phục vào Git.

## Khôi phục để kiểm tra

```bash
python scripts/backup_workspace.py restore \
  --archive backups/parking-review-2026-11-18.zip \
  --output runs/recovered-parking
```

Đích phải là thư mục chưa tồn tại. Lệnh kiểm tra mọi thành phần khi ghi vào
thư mục tạm, xác nhận database và ảnh khớp nhau rồi mới công bố thư mục đích.
Nó không ghi đè dữ liệu hiện có và không tự đổi `.env` hoặc khởi động camera.
Nếu kiểm tra thất bại, không có workspace khôi phục hoàn chỉnh được công bố.

Kết quả:

```text
runs/recovered-parking/
  database.sqlite3
  media/originals/...
  media/crops/...
  RESTORE_INFO.json
```

Để dùng bản khôi phục, dừng API hiện tại trước khi đổi cấu hình, kiểm tra
camera có `autostart` và đặt hai biến trỏ cùng một bản khôi phục:

```bash
PARKING_DATABASE_PATH="$PWD/runs/recovered-parking/database.sqlite3" \
OCR_REVIEW_ROOT="$PWD/runs/recovered-parking/media" \
python scripts/run_api.py --env-file .env.public-test
```

Giữ đường dẫn model/video phù hợp với máy đích. Không mở hai API process cùng
một database. Bản gốc vẫn được giữ nguyên để đối chiếu; khôi phục chỉ chứa dữ
liệu tại thời điểm snapshot, không gồm các lần sửa nhãn phát sinh sau đó.

## Ảnh duyệt bị thay đổi

API kiểm tra SHA-256 khi trả ảnh và trước khi chấp nhận sửa nhãn. Nếu ảnh hỏng
hoặc không còn khớp với lúc nhập dữ liệu, giao diện báo lỗi, giữ nút lưu bị
khóa; backend không tăng revision hoặc ghi lịch sử duyệt mới.

Khôi phục ảnh/database từ bản backup phù hợp rồi đối chiếu trước khi tiếp tục.
Không dùng gợi ý OCR để thay cho nhãn khi ảnh không còn kiểm chứng được.

## Kiểm tra đã thực hiện

- Test round-trip giữ ảnh, nhãn, lịch sử, dự đoán và khoản đã thu.
- Test archive sửa nội dung, thiếu ảnh được database tham chiếu, thành phần
  trùng, đường dẫn không hợp lệ, quá dung lượng và đích đã tồn tại.
- Test snapshot khi database nguồn đang dùng WAL, không cần đóng connection ghi.
- Đã tạo/verify/restore bộ thật gồm 77 mẫu OCR, 154 ảnh và một database.
  Fingerprint nhãn, checksum ảnh và báo cáo khoản đã thu khớp sau khôi phục;
  dữ liệu gốc vẫn có 77 mẫu chờ duyệt.

Bằng chứng cục bộ: `backups/workspace-check-002.zip`,
`runs/workspace_backup/restored-002/` và `runs/workspace_backup/roundtrip-002.json`.
Các bài kiểm tra này không chứng minh phục hồi sau mọi kiểu mất điện hoặc
khả năng truy cập camera trên một máy vật lý khác.

Ảnh đại diện tracking dưới `OCR_REVIEW_ROOT/tracking/` cũng được đưa vào snapshot
nếu có tham chiếu trong bảng `tracking_images`, và được kiểm SHA-256 khi verify/restore.
Video nguồn không nằm trong archive này; cần giữ hoặc sao lưu riêng để phát lại.

Snapshot cũng bao gồm ảnh trong bảng safety_images và layout_images nếu có,
với kiểm tra checksum. Lịch sử sự kiện nằm trong SQLite; video vẫn sao lưu riêng.

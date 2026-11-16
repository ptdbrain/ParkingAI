# Hướng dẫn bản mô phỏng bãi đỗ

## Phạm vi

Dashboard, quản lý vùng đỗ, hợp đồng, phiên đỗ, cảnh báo, hóa đơn và báo cáo
chạy không cần checkpoint. Hãng xe là dữ liệu nhập khi đăng ký; không được
suy luận từ biển số. Luồng camera/video, Re-ID, VLM và nhận diện
thực tế được hướng dẫn riêng trong [vận hành hệ thống](OPERATIONS.md). Thanh toán là ghi nhận thủ công đã thu,
không chuyển tiền hoặc xác thực với ngân hàng. Hóa đơn in là phiếu nội bộ,
không phải hóa đơn thuế điện tử.

## Chạy và dùng thử

1. Cài `requirements-dashboard.txt`, chạy `python scripts/run_api.py` từ repo.
2. Mở `/dashboard/`, nhấn **Tạo dữ liệu mẫu**. Nút không ghi đè dữ liệu đã có.
3. Trong **Bản đồ**, A01/B01 đánh dấu thuê, A02 đánh dấu mua. Nhấn **Đúng xe**
   để mở phiên. Đồng hồ và phí tạm tính cập nhật mỗi giây; tải lại trang vẫn giữ phiên.
4. Nhấn **Đỗ sai**. Một sự kiện liên tục chỉ tạo một cảnh báo. **Đã xử lý**
   xác nhận cảnh báo nhưng không làm biến mất xe đỗ sai trên bản đồ.
5. Nhấn **Checkout** để chốt phí. Chuyển sang **Phiên đỗ & hóa đơn**, chọn
   **Thu tiền**, nhập `cash`, `bank_transfer` hoặc `card`. Có thể thu sau, nhưng
   không thể thu trùng hoặc sửa số tiền khác tổng hóa đơn.
6. Chọn **Hóa đơn** rồi **In hóa đơn** để in phiếu giờ.
7. Trong **Hợp đồng**, tạo hợp đồng ở vị trí chưa có hợp đồng, chọn thuê/mua,
   biển số, hãng xe, khách hàng, ngày và phí tháng. Thuê phải có ngày kết thúc.
   **Gia hạn** chỉ dành cho hợp đồng thuê. Checkout trước khi hủy hoặc đổi xe.
8. **Lập phí tháng** theo `YYYY-MM`; thu từ **Hóa đơn thuê tháng**. Mỗi hợp
   đồng chỉ có một hóa đơn cho mỗi tháng. Tiền cọc chỉ là thông tin, không tự
   cộng vào doanh thu; quyền mua được ghi nhận, không xử lý thanh toán mua bán tài sản.
9. Trong **Báo cáo**, lọc từ ngày đến hết ngày (giờ Việt Nam), xem tổng theo
   ngày/tháng và xuất CSV. Chỉ cộng các khoản thực sự đã ghi nhận thu.

## Vùng đỗ và quy tắc

- Bật **Vẽ vùng mới**, kéo hình chữ nhật trên bản đồ, điền mã/tên rồi lưu.
  Nhấn vị trí hoặc **Sửa vùng** để chỉnh tọa độ/phí. Vùng không được chồng lấn,
  nằm trong bản đồ 2000×1200; tọa độ nhập theo `x1,y1,x2,y2`.
- Tiền đỗ giờ = đơn giá lúc mở phiên × số giờ làm tròn lên, tối thiểu một giờ.
  Phí thuê tháng và phí đỗ giờ được tính riêng; chưa tự miễn phí giờ theo hợp đồng.
- Hợp đồng hết hạn/chưa đến hạn không cấp quyền mở phiên đúng xe. Hủy hợp đồng
  trả vị trí về chưa bán/thuê và bỏ gán xe; dữ liệu lịch sử vẫn giữ lại.
- Thiếu nhận diện trong một ảnh không tự checkout, tránh chốt phí do OCR bỏ sót.
  Người dùng phải checkout rõ ràng; phiên đang mở có thể khác trạng thái nhìn thấy.
- Mô phỏng chỉ thay đổi vị trí được chọn. API ảnh `/parking/observe` xem ảnh như
  toàn bộ bản đồ hiện tại. Khi đã cấu hình camera, phải truyền `camera_id` và dùng vùng ảnh của camera đó; xem `OPERATIONS.md`.
- Lưu database bằng `PARKING_DATABASE_PATH`; thay file khác để tách demo với dữ liệu riêng.

## Kiểm tra

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
node --check frontend/app.js
```

Các test API và nghiệp vụ dùng SQLite tạm, không cần Torch/Ultralytics/checkpoint.
Các test tiền xử lý ảnh hiện có cần NumPy và OpenCV. Dashboard chỉ có phụ thuộc
trong `requirements-dashboard.txt`; AI thật còn cần `requirements-inference.txt`
và hai checkpoint được mô tả trong README.

### Kiểm thử giao diện bằng DOM

```bash
npm install --prefix frontend
python scripts/test_dashboard_dom.py
```

Runner khởi tạo server và database tạm, thử các nút mô phỏng, cảnh báo, checkout,
thanh toán, hợp đồng, phí tháng và thêm vùng đỗ rồi tự dừng server. Đây là kiểm
thử DOM/JavaScript, không thay thế kiểm tra bố cục bằng trình duyệt thật.

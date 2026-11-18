# Kiểm thử bằng model và dữ liệu công khai

Các lệnh dưới đây chạy từ thư mục gốc, dùng Python 3.12 và database riêng.
Profile này dùng YOLO11n + CCT ONNX để thử tích hợp khi chưa có checkpoint
CRNN của dự án. Backend mặc định vẫn là CRNN; trọng số công khai không phải
checkpoint đã huấn luyện riêng cho bãi xe Việt Nam.

## Chuẩn bị

```bash
python3.12 scripts/bootstrap.py --inference --dev
source .venv-parking/bin/activate
python scripts/fetch_public_assets.py --ollama
python scripts/setup_reid.py
python scripts/setup_test_ollama.py
cp -n docs/public_test.env.example .env.public-test
```

Ollama riêng dùng bản Linux x86-64 chính thức, cần chương trình `zstd` để giải
nén. Không cần Docker hoặc sudo; bản đã giải nén nằm trong `artifacts/tools/ollama/`.
Riêng archive Ollama khoảng 1,55 GB, thư mục giải nén khoảng 2,4 GB và model
Qwen3-VL khoảng 3,34 GB. Chừa thêm dung lượng cho tệp tải dở, ảnh và báo cáo.

Khởi động Ollama ở terminal riêng; giữ terminal này trong lúc chạy VLM:

```bash
python scripts/setup_test_ollama.py --serve
```

Ở terminal khác, tải model rồi chạy test:

```bash
source .venv-parking/bin/activate
python scripts/setup_test_ollama.py --pull
# Nếu kết nối IPv6 chậm: dừng lệnh pull trên rồi dùng đường tải IPv4 có checksum.
# python scripts/setup_test_ollama.py --pull --ipv4
YOLO_AUTOINSTALL=false OMP_NUM_THREADS=2 python scripts/test_public_system.py \
  --vlm --camera-count 4 --load-seconds 10 --output runs/public_test/my-run
python scripts/test_vietnam_public_models.py --output runs/public_test/my-vietnam-run
```

Mỗi lần chạy phải dùng thư mục kết quả mới. Bỏ `--vlm` để kiểm tra các phần còn
lại khi chưa có Ollama; báo cáo sẽ ghi `not_requested`, không xác nhận VLM.
Bài Việt Nam dùng COCO đã có tại `datasets/test/_annotations.coco.json`;
script tải không thay đổi hoặc tự tạo bộ dữ liệu này.

## Những gì được kiểm tra

- 36 ảnh OpenALPR có nhãn vị trí và chuỗi ký tự: IoU ≥ 0,5, đọc đúng toàn
  biển, OCR trên crop nhãn gốc, CER và thời gian suy luận.
- FastAPI với model thật: nhận biển, tạo phiên đúng ô, tránh phiên trùng,
  cảnh báo sai xe/hết hợp đồng, tính phí 90 phút, chặn thanh toán lặp,
  sao lưu và khôi phục SQLite.
- Worker đọc video thật, snapshot JPEG, dừng worker và phát lại cùng một
  video qua bốn camera cấu hình độc lập. Đây là bài tải ngắn, chưa phải chạy bền.
- Re-ID tạo vector 512 chiều chuẩn hóa; VLM trả JSON đúng schema từ ảnh toàn xe.
  Khi dùng `--vlm`, 30 lần gửi ảnh lặp qua hàng đợi phải chỉ tạo một lần phân tích.
  Các kiểm tra này chưa đo độ chính xác định danh hoặc mô tả trên tập có nhãn.
- Detector COCO tích hợp vào pipeline kiểm tra hiện diện xe độc lập với biển.
  Hai khung hình lỗi trước đây phải có trạng thái `vehicle_present`, không phải `empty`.

`results.json`, ảnh đánh dấu và database thử nằm trong thư mục `--output`.
`passed` chỉ xác nhận các bước tích hợp đã chạy qua; không đặt ngưỡng đạt
accuracy. Với COCO Việt Nam chỉ tính chất lượng bbox; tên file không thay thế
nhãn OCR do người kiểm tra.

## Chạy bền và đối chiếu OCR

```bash
OMP_NUM_THREADS=2 python scripts/soak_public_system.py --duration 3600 \
  --cameras 4 --output runs/public_test/soak-one-hour
python scripts/tune_public_ocr.py --output runs/public_test/ocr-comparison
```

Bài chạy bền dùng video thật lặp lại, giả lập lỗi đọc mỗi 45 giây và dựng lại
dịch vụ camera mỗi 180 giây. Theo dõi RSS, số luồng và số frame; kiểm tra phiên
mở từ ảnh thật không bị đóng/nhân đôi và doanh thu giữ nguyên. Mặc định dừng
nếu camera không tiến triển trong 30 giây hoặc RSS vượt 2.048 MiB; điều chỉnh
ngân sách bằng `--max-rss-mib`. Có `progress.json` trong khi chạy, `results.json`
khi kết thúc. Đây là kiểm tra decoder/worker, chưa kiểm tra RTSP vật lý hoặc
mất điện. Re-ID/VLM không chạy trong bài này; dùng bài `--vlm` riêng ở trên.

Đối chiếu OCR thử bốn mức padding và cách ghép hai dòng trên nhãn OpenALPR.
Chọn theo một nửa ảnh validation; nửa còn lại chỉ dùng đối chiếu. Các ảnh đã
được kiểm tra trước đó nên đây không phải tập test độc lập. Script không
tự sửa `.env` hoặc bật cách xử lý hai dòng trong runtime.

## Mở dashboard với model thật

```bash
python scripts/run_api.py --env-file .env.public-test
```

Mở `http://127.0.0.1:8088/dashboard/`, dùng khóa thử `public-test-only`.
Database là `runs/public_test/dashboard.sqlite3`; video nằm trong `videos/public/`.
Chọn nguồn video tương đối `pexels-mike-bird-2103099-1080p.mp4`, vẽ ROI và
đăng ký biển số phù hợp. Video đường cao tốc chỉ thử luồng xử lý; muốn đánh giá
bãi đỗ cần video có nhãn xe vào/ra và vùng đỗ thực tế. Khóa này chỉ dùng cục bộ.
Profile thử không sửa `.env`; biến đã export trong shell vẫn được ưu tiên.
Dừng API và Ollama bằng Ctrl-C sau khi thử.

## Nguồn gốc, giấy phép và giới hạn

[Danh mục tải](public_test_assets.json) ghi URL, revision, kích thước, SHA-256
và giấy phép. `runs/public_test/downloads.json` ghi kết quả xác minh từng tệp.
Model/dataset/video, cache Ollama và kết quả được Git bỏ qua.

| Tài nguyên | Nguồn | Giấy phép công bố |
| --- | --- | --- |
| Detector biển YOLO11n | [morsetechlab](https://huggingface.co/morsetechlab/yolov11-license-plate-detection) | AGPL-3.0 |
| CCT XS v2 global OCR | [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) | MIT |
| 36 ảnh và nhãn | [OpenALPR benchmarks](https://github.com/openalpr/benchmarks) | AGPL-3.0 của repository |
| Video Mike Bird, 60 giây 1080p | [Pexels](https://www.pexels.com/video/traffic-flow-in-the-highway-2103099/) | [Pexels License](https://www.pexels.com/license/) |
| Detector xe YOLO11n | [Ultralytics assets](https://github.com/ultralytics/assets/releases/tag/v8.3.0) | AGPL-3.0 |
| VLM Qwen3-VL 4B Instruct | [Ollama model library](https://ollama.com/library/qwen3-vl:4b-instruct) | Apache-2.0 của model |

Model card detector công khai cảnh báo dữ liệu train/test thượng nguồn có
trùng lặp. Chưa xác minh độc lập ảnh thử có nằm trong dữ liệu huấn luyện hay
không; các số đo chỉ là chẩn đoán trên mẫu này. Đọc [kết quả đã chạy](PUBLIC_TEST_RESULTS.md)
để biết giới hạn hiện tại và các bài kiểm tra còn cần trước khi triển khai.

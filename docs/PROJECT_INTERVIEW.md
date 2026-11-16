# Mô tả dự án theo dạng phỏng vấn

> Ghi chú: tài liệu này mô tả giai đoạn xây dựng phần ANPR và dữ liệu huấn luyện.
> Các nhận định về phạm vi/môi trường ở thời điểm rebuild là lịch sử; kiến trúc
> camera, Re-ID/VLM và vận hành hiện tại xem [OPERATIONS.md](OPERATIONS.md).

## 1. Dự án của bạn giải quyết bài toán gì?

Dự án là hệ thống nhận diện biển số xe tự động, thường gọi là ANPR hoặc ALPR. Đầu vào là một ảnh có thể chứa một hoặc nhiều phương tiện. Đầu ra là danh sách biển số, bounding box của từng biển, confidence phát hiện và confidence OCR.

Tôi chia bài toán thành hai model độc lập:

1. Detector tìm vị trí biển số.
2. OCR đọc chuỗi ký tự trong crop biển số.

Tôi không để OCR đọc trực tiếp toàn ảnh vì biển số thường chỉ chiếm một vùng nhỏ. Detector giúp loại bỏ phần lớn nền, còn OCR tập trung vào vùng ký tự.

## 2. Vì sao dự án cũ được bỏ đi?

Dự án cũ chứa nhiều bài toán không còn thuộc phạm vi yêu cầu: quản lý bãi đỗ, camera đa luồng, slot, Re-ID, VLM, database và dashboard. Những module đó làm tăng coupling và khiến việc đánh giá mô hình biển số không rõ ràng.

Phiên bản mới chỉ giữ:

```text
image -> license plate detector -> crop -> OCR -> structured result
```

Dataset gốc vẫn được giữ để không mất dữ liệu.

## 3. Model phát hiện biển số là gì?

Tôi dùng `YOLO11n` của Ultralytics, sau đó fine-tune về một lớp duy nhất là `license_plate`.

Tôi chọn bản `n`, tức nano, vì:

- Số tham số thấp, phù hợp chạy real-time.
- Dễ deploy trên CPU hoặc GPU phổ thông.
- Input 640x640 đủ cân bằng giữa tốc độ và khả năng tìm vật thể nhỏ.
- Có thể export sang ONNX, OpenVINO hoặc TensorRT sau này.
- YOLO11n ổn định và tương thích với dòng Ultralytics 8.x đang dùng trong dự án.

Theo benchmark COCO chính thức của Ultralytics, YOLO11n có khoảng `2.6M` tham số, `6.5B` FLOPs và đạt `39.5 mAP50-95` trên COCO ở kích thước 640. Đây chỉ là benchmark model nền trên COCO, không phải accuracy của dự án biển số.

Nguồn:

- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11)
- [Official YOLO11 model configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/11/yolo11.yaml)

## 4. Kiến trúc YOLO11n hoạt động như thế nào?

Kiến trúc detector có thể giải thích thành ba phần.

### Backbone

Backbone nhận ảnh 640x640 và giảm dần kích thước không gian bằng các lớp convolution stride 2.

Các block quan trọng:

- `Conv`: trích đặc trưng và downsample.
- `C3k2`: block convolution hiệu quả để học đặc trưng cục bộ với số tham số thấp.
- `SPPF`: gom thông tin ở nhiều receptive field mà không tăng chi phí quá lớn.
- `C2PSA`: attention giúp model ưu tiên vùng đặc trưng quan trọng.

Backbone tạo ra feature map ở nhiều độ phân giải.

### Neck

Neck dùng upsample và concat để trộn:

- Đặc trưng sâu: giàu ngữ nghĩa nhưng độ phân giải thấp.
- Đặc trưng nông: giữ chi tiết vị trí và cạnh tốt hơn.

Việc trộn nhiều mức đặc trưng quan trọng với biển số vì biển số thường là vật thể nhỏ.

### Detection head

YOLO11 tạo dự đoán ở ba mức:

- P3, stride 8: ưu tiên vật thể nhỏ.
- P4, stride 16: vật thể trung bình.
- P5, stride 32: vật thể lớn.

Với dự án này, đầu ra class được đổi từ 80 lớp COCO thành một lớp `license_plate`. Model trả về bounding box và confidence.

## 5. Detector được huấn luyện như thế nào?

Tôi dùng transfer learning:

1. Khởi tạo từ `yolo11n.pt` đã pretrain trên COCO.
2. Thay nhiệm vụ thành one-class detection.
3. Fine-tune trên dữ liệu biển số.
4. Chọn `best.pt` từ validation.
5. Đánh giá lại trên test split.

Lệnh:

```powershell
python training/train_detector.py `
  --data dataset/processed/anpr_detection/data.yaml `
  --base-model yolo11n.pt `
  --epochs 100 `
  --imgsz 640 `
  --batch-size 16 `
  --device 0
```

Script lưu:

- `precision`
- `recall`
- `mAP@0.5`
- `mAP@0.5:0.95`

## 6. Dữ liệu detector hiện có bao nhiêu?

Sau khi remap về một lớp:

| Thành phần | Số lượng |
|---|---:|
| Tổng ảnh | 3.492 |
| Bounding box biển số | 3.431 |
| Ảnh âm không có box biển số | 74 |
| Annotation lớp khác bị loại | 980 |
| Train images | 2.775 |
| Validation images | 398 |
| Test images | 319 |

Ảnh âm vẫn được giữ. Chúng giúp detector học rằng không phải vùng sáng hoặc hình chữ nhật nào cũng là biển số.

## 7. OCR sử dụng model gì?

OCR dùng model tự xây dựng theo hướng `CRNN-BiLSTM-CTC`.

CRNN phù hợp vì biển số là một chuỗi ký tự theo chiều ngang. Model không cần detect riêng từng ký tự và cũng không cần biết ký tự thứ nhất bắt đầu chính xác ở pixel nào.

Ý tưởng CRNN gốc kết hợp ba bước trong một mạng:

1. Feature extraction.
2. Sequence modeling.
3. Transcription.

Nguồn: [CRNN paper by Shi, Bai and Yao](https://arxiv.org/abs/1507.05717).

## 8. Kiến trúc OCR cụ thể trong code là gì?

Đầu vào OCR là ảnh grayscale `1 x 32 x 160`.

### CNN encoder

```text
Conv 1->32, 3x3 + BatchNorm + ReLU + MaxPool
Conv 32->64, 3x3 + BatchNorm + ReLU + MaxPool
Conv 64->128, 3x3 + BatchNorm + ReLU
Adaptive average pool theo chiều cao
```

Hai lần pooling làm chiều rộng giảm từ 160 xuống khoảng 40 time step. Chiều cao được ép về 1. Feature map sau đó được xem như một chuỗi:

```text
T = 40 time steps
D = 128 features mỗi time step
```

### Sequence model

Chuỗi được đưa qua:

```text
2-layer Bidirectional LSTM
hidden size = 128 mỗi hướng
output size = 256 mỗi time step
```

LSTM thuận đọc từ trái sang phải. LSTM nghịch đọc từ phải sang trái. Vì vậy dự đoán một ký tự có thể dùng ngữ cảnh ở cả hai phía.

### Classifier

Mỗi time step được đưa qua:

```text
Linear 256 -> 37
```

`37` lớp gồm:

- 10 chữ số.
- 26 chữ cái Latin viết hoa.
- 1 CTC blank.

Tổng số tham số của CRNN theo cấu hình hiện tại xấp xỉ `762.085`, gồm khoảng:

- CNN: 93.120.
- BiLSTM: 659.456.
- Classification head: 9.509.

## 9. CTC là gì và vì sao cần dùng?

CTC giải quyết trường hợp input có nhiều time step hơn số ký tự đầu ra và không có alignment ký tự-pixel.

Ví dụ model có thể sinh:

```text
blank, 5, 5, blank, 1, A, A, blank, 1, 2, 3, 4, 5
```

CTC decoder gộp ký tự lặp liên tiếp và xóa blank để thu được:

```text
51A12345
```

Nhờ đó dataset chỉ cần nhãn toàn chuỗi, không cần bounding box cho từng ký tự. PyTorch mô tả CTCLoss là loss giữa chuỗi thời gian chưa phân đoạn và target sequence, bằng cách tổng hợp xác suất của các alignment hợp lệ.

Nguồn: [PyTorch CTCLoss documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.CTCLoss.html).

## 10. Ảnh biển số được tiền xử lý thế nào?

Pipeline OCR:

1. Nhận crop BGR từ detector.
2. Chuyển grayscale.
3. Resize giữ nguyên tỷ lệ.
4. Pad nền trắng thành 32x160.
5. Chuẩn hóa pixel về khoảng `[-1, 1]`.

Tôi không kéo giãn trực tiếp ảnh về 32x160 vì kéo giãn có thể làm thay đổi hình dạng ký tự.

## 11. OCR được huấn luyện như thế nào?

Loss là `CTCLoss(blank=0, zero_infinity=True)`.

Optimizer:

```text
AdamW
learning rate = 1e-3
weight decay = 1e-4
gradient clipping = 5.0
```

Learning rate được giảm khi exact plate accuracy không cải thiện.

Checkpoint tốt nhất được chọn theo thứ tự:

1. Exact plate accuracy.
2. Character accuracy.
3. Validation loss.

Điều này phù hợp hơn việc chỉ chọn theo loss, vì mục tiêu cuối cùng là đọc đúng cả biển.

## 12. Độ chính xác hiện tại là bao nhiêu?

Chưa có số accuracy thực nghiệm hợp lệ.

Lý do:

- Workspace không có `models/detector/best.pt`.
- Workspace không có `models/ocr/crnn_best.pt`.
- Conda `eps` hiện chưa cài Torch và Ultralytics.
- Vì vậy chưa có lần train hoàn chỉnh để đo trên test set.

Không nên nói model đạt 90% hoặc 95% nếu chưa có file metric được tạo từ test split.

Benchmark COCO `39.5 mAP50-95` của YOLO11n chỉ chứng minh năng lực model nền trên COCO, không thể dùng làm accuracy biển số của dự án.

## 13. Dữ liệu OCR hiện tại có vấn đề gì?

Manifest gốc có 3.122 dòng, nhưng phần lớn nhãn chỉ dài 4 hoặc 5 ký tự. Nhiều nhãn là phần số cuối chứ không phải toàn bộ biển.

Sau khi chỉ giữ nhãn dài 7–10 ký tự:

| Split | Số crop |
|---|---:|
| Train | 119 |
| Validation | 15 |
| Test | 8 |
| Tổng | 142 |

2.980 dòng bị loại vì nhãn không đầy đủ hoặc không phù hợp.

Đây là giới hạn lớn nhất của dự án. `142` mẫu không đủ đại diện cho:

- Nhiều tỉnh/thành.
- Biển một dòng và hai dòng.
- Xe máy và ô tô.
- Ban ngày và ban đêm.
- Góc nghiêng.
- Mờ chuyển động.
- Chói sáng hoặc che khuất.

## 14. Vậy đánh giá accuracy bằng chỉ số nào?

### Detector

- Precision: trong các box model dự đoán, bao nhiêu box đúng.
- Recall: trong các biển số thật, model tìm được bao nhiêu.
- mAP@0.5: AP với IoU threshold 0.5.
- mAP@0.5:0.95: trung bình AP trên nhiều IoU threshold, nghiêm ngặt hơn.

### OCR

- Exact plate accuracy:

```text
số biển đọc đúng toàn bộ / tổng số biển
```

- Character accuracy:

```text
1 - tổng edit distance / tổng số ký tự ground truth
```

Exact accuracy quan trọng hơn vì sai một ký tự vẫn có thể xác định nhầm xe.

### End-to-end

Một mẫu chỉ đúng khi:

1. Detector tìm đúng biển.
2. Bounding box đủ tốt để crop không mất ký tự.
3. OCR đọc đúng toàn chuỗi.

Do đó end-to-end accuracy thường thấp hơn accuracy của từng model riêng.

## 15. Mục tiêu accuracy hợp lý là gì?

Các số sau là mục tiêu nghiệm thu, không phải kết quả hiện tại:

| Chỉ số | Mục tiêu sau khi bổ sung dữ liệu |
|---|---:|
| Detector recall | >= 0.90 |
| Detector mAP@0.5 | >= 0.90 |
| OCR character accuracy | >= 0.95 |
| OCR exact plate accuracy | >= 0.85 |
| End-to-end exact accuracy | >= 0.80 |

Chỉ nên áp dụng mục tiêu này sau khi có tối thiểu vài nghìn crop OCR được gán nhãn đầy đủ và test set độc lập theo camera.

## 16. Confidence cuối cùng được hiểu thế nào?

Hệ thống trả hai confidence riêng:

- `detection_confidence`: độ tin cậy vùng ảnh là biển số.
- `ocr_confidence`: trung bình xác suất các ký tự được giữ sau CTC decoding.

Không nhân hai số lại trong code vì chúng biểu diễn hai giai đoạn khác nhau. Ứng dụng có thể đặt rule:

```text
detection_confidence >= 0.25
ocr_confidence >= 0.80
```

Nếu OCR confidence thấp, hệ thống vẫn có thể lưu crop để nhân viên kiểm tra hoặc dùng làm hard sample cho lần train sau.

## 17. Vì sao không dùng một model end-to-end duy nhất?

Hai-stage có các lợi ích:

- Dễ thay detector hoặc OCR độc lập.
- Dễ đo lỗi thuộc giai đoạn nào.
- Có thể train detector bằng dữ liệu chỉ có bbox.
- Có thể train OCR bằng crop từ nguồn khác.
- Nhẹ hơn VLM và dễ deploy edge.

Nhược điểm là lỗi detector truyền sang OCR. Nếu crop mất ký tự thì OCR không thể sửa được.

## 18. Các trường hợp model dễ sai

- Biển quá nhỏ.
- Ảnh rung hoặc motion blur.
- Góc nhìn xiên mạnh.
- Chói đèn, phản xạ hoặc thiếu sáng.
- Biển bẩn, cong, che khuất.
- Biển hai dòng nhưng dữ liệu chủ yếu là một dòng.
- Ký tự dễ nhầm: `0/O`, `1/I`, `5/S`, `8/B`.
- Detector crop sát làm mất ký tự ngoài cùng.

Pipeline có `crop_padding_ratio=0.05` để giảm nguy cơ crop quá sát.

## 19. Có thể cải thiện dự án như thế nào?

Thứ tự ưu tiên:

1. Gán nhãn đầy đủ thêm dữ liệu OCR.
2. Chia train/val/test theo camera hoặc ngày quay để tránh leakage.
3. Bổ sung ảnh đêm, mưa, góc nghiêng, xe máy và biển hai dòng.
4. Dùng perspective rectification trước OCR.
5. Thêm augmentation blur, brightness, perspective và compression.
6. Dùng beam search hoặc rule biển số Việt Nam sau CTC.
7. Export detector sang ONNX/OpenVINO khi cần CPU edge.
8. Đo latency từng stage trên thiết bị triển khai thật.

## 20. Nếu được hỏi đóng góp kỹ thuật chính của bạn là gì?

Câu trả lời ngắn:

> Tôi thiết kế lại hệ thống thành pipeline ANPR hai giai đoạn có boundary rõ ràng. Detector YOLO11n được fine-tune một lớp để định vị biển số. OCR là CRNN gồm CNN, hai lớp BiLSTM và CTC, nên đọc được chuỗi mà không cần tách ký tự. Tôi chuẩn hóa lại dataset, loại nhãn OCR không đầy đủ, bổ sung metric exact-match và character accuracy, đồng thời tách inference qua adapter để CLI và API dùng chung một pipeline.

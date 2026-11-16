# Model artifacts

Generated checkpoints are ignored by Git.

- `models/detector/best.pt`: YOLO11n license plate detector.
- `models/detector/metrics.json`: detector test metrics.
- `models/ocr/crnn_best.pt`: CRNN-BiLSTM-CTC OCR checkpoint.
- `models/ocr/metrics.json`: OCR validation history and best metrics.

- `models/reid/vehicle-reid-0001.onnx`: optional OSNet vehicle appearance model, installed with `python scripts/setup_reid.py`.

Re-ID model provenance, checksum and license: [Open Model Zoo](https://github.com/openvinotoolkit/open_model_zoo/tree/master/models/public/vehicle-reid-0001).
VLM runs in Ollama; setup and operating instructions are in [OPERATIONS.md](../docs/OPERATIONS.md).

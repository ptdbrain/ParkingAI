FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv/parking
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt requirements-inference.txt ./
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-inference.txt
COPY app ./app
COPY training ./training
COPY scripts ./scripts
COPY frontend/index.html frontend/app.js frontend/styles.css frontend/ocr-review.js frontend/runtime-ui.js frontend/tracking-ui.js frontend/safety-ui.js ./frontend/
RUN useradd --create-home --uid 10001 parking && mkdir -p /data /models /videos /review-media /datasets \
    && chown parking:parking /data /review-media
USER parking
ENV PARKING_HOST=0.0.0.0 PARKING_DATABASE_PATH=/data/parking.sqlite3 \
    ANPR_DETECTOR_WEIGHTS=/models/detector/best.pt ANPR_OCR_WEIGHTS=/models/ocr/crnn_best.pt \
    REID_WEIGHTS=/models/reid/vehicle-reid-0001.onnx CAMERA_MEDIA_ROOT=/videos PARKING_ENABLE_DEMO=false \
    VEHICLE_DETECTOR_WEIGHTS=/models/public/yolo11n.pt OCR_REVIEW_ROOT=/review-media
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=3)"
CMD ["python", "scripts/run_api.py"]

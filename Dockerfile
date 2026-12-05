# ==============================================================================
# Facelog APTIVA Production Dockerfile (MobileFaceNet ArcFace ONNX)
# Dipecah menjadi layer kecil agar docker push stabil dan cache build optimal.
# ==============================================================================
FROM docker.io/library/python:3.11-slim AS stage-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2 \
    PORT=8001 \
    WEB_CONCURRENCY=2

WORKDIR /app

# Layer 1: Library sistem OS
FROM stage-base AS stage-apt
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libopenjp2-7 \
    libtiff6 \
    libwebp7 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Layer 2: Web framework & Pillow
FROM stage-apt AS stage-web
RUN pip install --no-cache-dir fastapi uvicorn python-multipart Pillow

# Layer 3: Numpy
FROM stage-web AS stage-numpy
RUN pip install --no-cache-dir numpy

# Layer 4: OpenCV Headless
FROM stage-numpy AS stage-opencv
RUN pip install --no-cache-dir "opencv-python-headless>=4.10.0.84,<5.0.0"

# Layer 5: ONNX Runtime
FROM stage-opencv AS stage-onnx
RUN pip install --no-cache-dir onnxruntime

# Layer akhir: Kode aplikasi & model read-only
FROM stage-onnx AS final
COPY requirements.txt .
COPY config/ ./config/
COPY artifacts/ ./artifacts/
COPY src/ ./src/
COPY app/ ./app/
COPY tests/ ./tests/

RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app \
    && chmod -R a-w /app/artifacts

USER appuser

RUN python tests/test_inference.py

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --workers ${WEB_CONCURRENCY}"]

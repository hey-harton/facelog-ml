# Facelog APTIVA Model API (`facelog-mobilefacenet:0.1`)

Layanan inferensi pengenalan wajah *stateless* berbasis **FastAPI + ONNX Runtime (CPU)** menggunakan model **MobileFaceNet ArcFace (512-D)**, dirancang khusus untuk terhubung dengan backend Laravel APTIVA (`App\Services\FaceVerifier`).

## Struktur Direktori
- `app/` — FastAPI app, schema Pydantic, dan router (`/health`, `/embed`, `/verify`)
- `src/` — Pipeline inferensi murni (`detector.py`, `embedder.py`, `pipeline.py`)
- `artifacts/` — Model ONNX (`face_embedder.onnx`, read-only) & `model_metadata.json`
- `config/` — Konfigurasi terpusat (`api_config.json`, `logging.conf`)
- `tests/` — Smoke test inferensi, uji API, dan uji keamanan

## Jalankan Secara Lokal
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8001
```

## Jalankan via Docker
```powershell
docker compose up --build -d
```

## Integrasi dengan Laravel APTIVA
Pastikan `.env` pada backend Laravel APTIVA mengarah ke layanan ini:
```env
FACE_SERVICE_URL=http://127.0.0.1:8001
FACE_REQUIRED=true
```

### Kontrak Endpoint
- `GET /health` → `{"status": "ok", "model": "facelog-mobilefacenet:0.1", "embedding_dim": 512, "threshold": 0.62}`
- `POST /embed` (`multipart/form-data`: `photo`) → `{"embedding": [float, ...]}` (512-D L2-normalized)
- `POST /verify` (`multipart/form-data`: `photo`, `embeddings` JSON string) → `{"match": bool, "distance": float, "threshold": float}`
- Error kode kompatibel dengan `FaceVerifier.php`: `400 invalid_image`, `422 no_face`, `422 multiple_faces`, `422 spoof`.

## Pengujian
```powershell
.\.venv\Scripts\python.exe tests/test_inference.py
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

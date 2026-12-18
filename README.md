# Facelog Flash APTIVA Model API (`facelog-flash:1.0`)

Layanan inferensi pengenalan wajah *stateless* berbasis **FastAPI + ONNX Runtime (CPU)** hasil penggabungan (*merger*):
- **Core Model & Evaluasi (*Open-Set*):** `mobilefacenet.onnx` (`13.00 MB`, *pretrained* `w600k_mbf`) + detektor **SCRFD `det_500m.onnx`** (`2.41 MB`) dengan ***5-point landmark alignment*** ke `112 × 112`.
- **Sistem Serving & Integrasi APTIVA:** FastAPI + ONNX Runtime CPU (`/health`, `/embed`, `/verify`), *Web Testing Console* (`/` & `/docs`), Docker/CI-CD, dan kontrak penuh **`FaceVerifier.php`**.

## Hasil Evaluasi Core Model (`10` Identitas Unseen, `3.800` Pasangan)
- **AUC:** `0.9715` | **EER:** `6.32%`
- **Akurasi 10-Fold:** `95.79% ± 0.68%`
- **Identifikasi:** Top-1 **`98.10%`**, Top-5 **`99.52%`**
- **TAR @ FAR=0.1:** `94.26%` | **TAR @ FAR=0.01:** `92.63%` | **TAR @ FAR=0.001:** `90.53%`

## Struktur Direktori
- `app/` — FastAPI app, schema Pydantic, router API (`/health`, `/embed`, `/verify`), dan *Web Testing Console* (`pages.py` + `static/`)
- `src/` — Pipeline inferensi (`detector.py` SCRFD 5-point alignment, `embedder.py`, `pipeline.py`)
- `artifacts/` — `face_embedder.onnx` (`mobilefacenet.onnx`), `det_500m.onnx`, `mobilefacenet.tflite`, `pretrained.pt`, `model_config.json`, dan `model_metadata.json`
- `config/` — Konfigurasi terpusat (`api_config.json`, `logging.conf`)
- `tests/` — Smoke test inferensi ONNX, uji kontrak API, dan uji keamanan

## Jalankan Secara Lokal
```powershell
Set-Location D:\my-project\repository-model\facelog-model\facelog-flash
D:\my-project\repository-model\facelog-model\facelog-v0.0\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8001 --reload
```
- **Web Testing Console:** `http://127.0.0.1:8001/` atau `http://127.0.0.1:8001/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8001/openapi.json`
- **Healthcheck:** `http://127.0.0.1:8001/health`

## Jalankan via Docker Compose
```powershell
docker compose up --build -d
```

## Integrasi dengan Laravel APTIVA (`FaceVerifier.php`)
Pastikan `.env` pada backend Laravel APTIVA mengarah ke layanan ini:
```env
FACE_SERVICE_URL=http://127.0.0.1:8001
FACE_REQUIRED=true
```
*(Untuk Docker/Podman Compose, gunakan `http://face-app:8001`.)*

### Kontrak Endpoint
- `GET /health` → `{"status": "ok", "model": "facelog-flash:1.0", "embedding_dim": 512, "threshold": 0.62}`
- `POST /embed` (`multipart/form-data`: `photo`) → `{"embedding": [float, ...]}` (512-D L2-normalized)
- `POST /verify` (`multipart/form-data`: `photo`, `embeddings` JSON string) → `{"match": bool, "distance": float, "threshold": float}`
- Error kode kompatibel dengan `FaceVerifier.php`: `400 invalid_image`, `422 no_face`, `422 multiple_faces`, `422 spoof`.

## Pengujian
```powershell
D:\my-project\repository-model\facelog-model\facelog-v0.0\.venv\Scripts\python.exe tests/test_inference.py
D:\my-project\repository-model\facelog-model\facelog-v0.0\.venv\Scripts\python.exe -m pytest tests/ -v
```

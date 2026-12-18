# Facelog APTIVA Model API (`facelog-mobilefacenet:1.0`)

Layanan inferensi pengenalan wajah *stateless* berbasis **FastAPI + ONNX Runtime (CPU)** yang menggabungkan:
- **Arsitektur serving ringan `facelog-model`** (tanpa TensorFlow/DeepFace, aman di RAM `512 MB`, *Web Testing Console* di `/` & `/docs`).
- **Bobot *pretrained* MobileFaceNet ArcFace `w600k_mbf.onnx`** (`12.99 MB`, `InsightFace buffalo_s`, WebFace600K, `512-D` L2-normalized).

Model hasil *train from scratch* sebelumnya (`v0.1`, `4.58 MB`) tetap disimpan sebagai cadangan/benchmark di `artifacts/face_embedder_v0.1_scratch.onnx`.

## Perbandingan Singkat

| Aspek | `DeepFace (Facenet512)` | `facelog-mobilefacenet:0.1` (*scratch*) | `facelog-mobilefacenet:1.0` (*aktif*) |
| :--- | :--- | :--- | :--- |
| **Sumber Bobot** | Pretrained | From scratch (VGGFace2 200 kelas) | Pretrained MobileFaceNet ArcFace (`w600k_mbf`, WebFace600K) |
| **Runtime** | TensorFlow + tf-keras (berat) | ONNX Runtime CPU | ONNX Runtime CPU |
| **Ukuran Model** | Besar (gambar Docker >1.5 GB) | `4.58 MB` | `12.99 MB` |
| **Kompatibilitas Laravel** | `FaceVerifier.php` | `FaceVerifier.php` | `FaceVerifier.php` (*drop-in*) |

## Struktur Direktori
- `app/` — FastAPI app, schema Pydantic, router API (`/health`, `/embed`, `/verify`), dan halaman uji (`pages.py` + `static/`)
- `src/` — Pipeline inferensi murni (`detector.py`, `embedder.py`, `pipeline.py`)
- `artifacts/` — Model ONNX aktif (`face_embedder.onnx` = `w600k_mbf.onnx`), cadangan `face_embedder_v0.1_scratch.onnx`, dan `model_metadata.json`
- `config/` — Konfigurasi terpusat (`api_config.json`, `logging.conf`)
- `tests/` — Smoke test inferensi ONNX, uji kontrak API, dan uji keamanan

## Jalankan Secara Lokal
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```
- **Web Testing Console:** `http://127.0.0.1:8001/` atau `http://127.0.0.1:8001/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8001/openapi.json`
- **Healthcheck:** `http://127.0.0.1:8001/health`

## Beralih ke Model `v0.1` (Scratch)
Untuk memakai model hasil *training from scratch* sebagai pembanding/fallback tanpa mengganti kode, cukup set environment variable:
```env
FACE_MODEL_PATH=artifacts/face_embedder_v0.1_scratch.onnx
```

## Jalankan via Docker Compose
```powershell
docker compose up --build -d
```

## Integrasi dengan `APTIVA` (`APTIVA\APTIVA\backend\app\Services\FaceVerifier.php`)
Tidak perlu mengubah kode Laravel, React, atau Flutter. Cukup matikan `backend/app/face_service/main.py` (DeepFace) lalu arahkan `.env` backend Laravel ke layanan ini:
```env
FACE_SERVICE_URL=http://127.0.0.1:8001
FACE_REQUIRED=true
```
*(Untuk Docker/Podman Compose, gunakan nama service Compose, mis. `http://face-app:8001`.)*

### Kontrak Endpoint
- `GET /health` → `{"status": "ok", "model": "facelog-mobilefacenet:1.0", "embedding_dim": 512, "threshold": 0.62}`
- `POST /embed` (`multipart/form-data`: `photo`) → `{"embedding": [float, ...]}` (512-D L2-normalized)
- `POST /verify` (`multipart/form-data`: `photo`, `embeddings` JSON string) → `{"match": bool, "distance": float, "threshold": float}`
- Error kode kompatibel dengan `FaceVerifier.php`: `400 invalid_image`, `422 no_face`, `422 multiple_faces`, `422 spoof`.

## Pengujian
```powershell
.\.venv\Scripts\python.exe tests/test_inference.py
.\.venv\Scripts\python.exe -m pytest tests/ -v
```

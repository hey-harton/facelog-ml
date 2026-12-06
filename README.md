# Facelog APTIVA Model API (`facelog-mobilefacenet:0.1`)

Layanan inferensi pengenalan wajah *stateless* berbasis **FastAPI + ONNX Runtime (CPU)** menggunakan model **MobileFaceNet ArcFace (512-D)**, lengkap dengan **Web Testing Console** dan siap dihubungkan ke backend Laravel APTIVA (`App\Services\FaceVerifier`).

## Struktur Direktori
- `app/` — FastAPI app, schema Pydantic, router API (`/health`, `/embed`, `/verify`), dan halaman uji (`pages.py` + `static/`)
- `src/` — Pipeline inferensi murni (`detector.py`, `embedder.py`, `pipeline.py`)
- `artifacts/` — Model ONNX (`face_embedder.onnx`, *read-only*) & `model_metadata.json`
- `config/` — Konfigurasi terpusat (`api_config.json`, `logging.conf`)
- `tests/` — Smoke test inferensi ONNX, uji kontrak API, dan uji keamanan
- `.github/workflows/deploy.yml` — CI/CD otomatis: test, build Docker image, push ke GitHub Container Registry (`ghcr.io`), dan trigger deploy Render (opsional)

## Jalankan Secara Lokal
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-dev.txt
.\.venv\Scripts\uvicorn app.main:app --host 127.0.0.1 --port 8001 --reload
```
- **Web Testing Console:** `http://127.0.0.1:8001/` atau `http://127.0.0.1:8001/docs`
- **OpenAPI JSON:** `http://127.0.0.1:8001/openapi.json`
- **Healthcheck:** `http://127.0.0.1:8001/health`

> Untuk akses dari HP di jaringan Wi-Fi yang sama (mode upload foto), jalankan dengan `--host 0.0.0.0`. Untuk live webcam di HP, gunakan HTTPS (mis. deploy ke Render atau tunnel HTTPS).

## Jalankan via Docker Compose
```powershell
docker compose up --build -d
```

## CI/CD & GitHub Container Registry (GHCR)
Setiap `push` ke branch `main`, workflow [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) otomatis:
1. Menjalankan `python tests/test_inference.py` dan `pytest tests/ -v`.
2. Membangun Docker image lalu mem-push ke `ghcr.io/<owner>/facelog-model:latest` dan `:sha-<commit>`.
3. Memicu redeploy Render secara otomatis jika secret `RENDER_DEPLOY_HOOK_URL` diisi di **Settings → Secrets and variables → Actions** GitHub.

## Deploy ke Render (Docker)
1. Buat **New Web Service** dari repositori ini, pilih **Runtime: Docker**, dan biarkan **Root Directory kosong**.
2. Set **Health Check Path** ke `/health`.
3. Tambahkan **Environment Variables**:
   - `WEB_CONCURRENCY=1` *(aman untuk Free Tier 512 MB RAM)*
   - `FACE_THRESHOLD=0.62`
   - `CORS_ORIGINS=https://<nama-service>.onrender.com` *(tambahkan URL Laravel jika perlu, pisahkan koma)*

## Integrasi dengan Laravel APTIVA
Pastikan `.env` pada backend Laravel APTIVA mengarah ke layanan ini:
```env
FACE_SERVICE_URL=http://127.0.0.1:8001
FACE_REQUIRED=true
```
*(Untuk produksi di Render, ganti `FACE_SERVICE_URL` dengan URL HTTPS Render Anda.)*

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

# VisionTrack 2.0: Intelligent Traffic Monitoring, Multi-Object Tracking & Analytics Platform

[![Python 3.11 | 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.18%2B-5A67D8.svg)](https://onnxruntime.ai/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green.svg)](https://opencv.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLO26n%20%2F%20YOLOv8-purple.svg)](https://github.com/ultralytics/ultralytics)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![PostgreSQL + Redis](https://img.shields.io/badge/PostgreSQL%20%7C%20Redis-RQ%20Workers-336791.svg)](docker-compose.yml)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2.svg)](https://mlflow.org/)
[![Tests](https://img.shields.io/badge/pytest-65%20passed-brightgreen.svg)](tests/)

**VisionTrack 2.0** is a production-oriented Computer Vision and Intelligent Transportation System (ITS) engineered for real-time vehicle and pedestrian detection, Kalman + ByteTrack two-stage multi-object tracking, multi-line directional counting, spatial density heatmaps, asynchronous RQ background video processing with PostgreSQL persistence and WebSocket live telemetry, and ONNX Runtime inference optimization.

---

## 1. System Architecture

VisionTrack strictly decouples **computer vision & analytics logic** (`src/detection.py`, `src/tracking/`, `src/analytics/`, `src/pipeline.py`, `src/deployment/`) from **API serving** (`src/api/`), **asynchronous worker queues** (`src/workers/`), **database persistence** (`src/database/`), and the **5-section operator UI** (`dashboard.py`).

```mermaid
flowchart TB
    subgraph Clients["Client & Operator Interfaces"]
        UI["Streamlit 5-Section Platform<br/>(dashboard.py :8501)"]
        API_Client["REST & WebSocket Clients<br/>(/docs | /ws/jobs/{id})"]
        CLI["Unified CLI<br/>(main.py --mode image|video|demo)"]
    end

    subgraph App["Application Layer (FastAPI :8000)"]
        FastAPI["FastAPI + Pydantic v2<br/>Sync v1 Endpoints + Async v2 Routes<br/>(/jobs, /analytics, /ws)"]
    end

    subgraph QueueStore["Queue & Persistent Storage"]
        Redis["Redis 7<br/>RQ Queue (visiontrack_video)<br/>JSON Pub/Sub Progress & Cancel Flags"]
        PG["PostgreSQL 16 + Alembic<br/>VideoJob & JobAnalyticsEvent Records"]
    end

    subgraph Worker["Independent Background Worker (RQ)"]
        W["VideoWorker (src/workers/video_worker.py)<br/>Process-Cached PyTorch / ONNX Backend"]
        Core["CV & Analytics Engine<br/>ByteTrack (Kalman + 2-Stage Association)<br/>MultiLineCounter + DensityHeatmap + Stats + Events"]
    end

    subgraph Offline["Training, Evaluation & ONNX Optimization"]
        Prep["KITTI-to-YOLO Pipeline<br/>(prepare_dataset.py + src/dataset/)"]
        Train["Configurable Trainer + Colab GPU<br/>(src/training/ + MLflow)"]
        Eval["Detection & CLEAR MOT Eval<br/>(src/evaluation/)"]
        ONNX["ONNX Exporter + Parity + Benchmark<br/>(src/deployment/)"]
    end

    UI -->|REST / Upload| FastAPI
    API_Client --> FastAPI
    UI -->|Local Inference| Core
    CLI --> Core

    FastAPI --> PG
    FastAPI --> Redis
    Redis -->|Dequeue job_id| W
    FastAPI <-->|Pub/Sub Live Progress| Redis
    W --> Core
    W --> PG
    W -->|Publish JSON Progress| Redis

    Prep --> Train --> Eval
    ONNX -.->|yolo26n.onnx 2.41x CPU Speedup| W
```

### Per-Frame Video Processing & Analytics Pipeline

```mermaid
flowchart LR
    F["Video Frame (BGR)"] --> D["1. Detect<br/>PyTorch YOLODetector or<br/>Standalone ONNXDetector"]
    D --> K["2. Predict<br/>8-State Kalman Filter<br/>[cx, cy, a, h, vx, vy, va, vh]"]
    K --> A["3. Associate (ByteTrack)<br/>Stage 1: High-Conf Hungarian<br/>Stage 2: Low-Conf Occlusion Recovery"]
    A --> C["4. Count (MultiLineCounter)<br/>2D Cross-Product Direction<br/>Per-Line Deduplication"]
    C --> AN["5. Analytics<br/>DensityHeatmap + TrafficStats +<br/>Rising-Edge EventProcessor"]
    AN --> H["6. Export & Persist<br/>Annotated MP4 + Heatmap PNG +<br/>PostgreSQL JSON & WebSocket Events"]
```

---

## 2. Core Capabilities

1. **Detection & ONNX Runtime Optimization (`src/detection.py`, `src/deployment/`)**:
   * Wraps Ultralytics YOLO (`yolo26n.pt` or custom `weights/best.pt` / `VISIONTRACK_MODEL_PATH`) with strict weight resolution (no silent architecture substitution).
   * Exports `.pt -> .onnx` (`onnx.checker.check_model`), validates PyTorch vs ONNX bounding-box parity (`validate_onnx_parity`), provides a standalone zero-PyTorch `ONNXDetector` (`letterbox` -> `InferenceSession` -> `cv2.dnn.NMSBoxes`), and dynamically checks execution providers (`resolve_onnx_providers`).
2. **Kalman Filter + ByteTrack Multi-Object Tracking (`src/tracking/`)**:
   * **8-state constant-velocity Kalman Filter (`kalman_filter.py`)** predicting `[cx, cy, a, h, vx, vy, va, vh]` with bounding-box-height-scaled `Q` and `R` noise covariances.
   * **Two-stage association (`association.py`, `tracker.py`)** matching high-confidence detections first and recovering occluded objects from low-confidence detections via SciPy Hungarian matching (`ByteTrackTracker`), while keeping `SimpleTracker` intact as a baseline.
   * Evaluated cleanly using **CLEAR MOT (`tracking_metrics.py`)** metrics (`TP`, `FP`, `FN`, `id_switches`, `MOTA`) on identity-annotated sequences.
3. **Traffic Analytics Engine (`src/analytics/`, `src/tracking/counter.py`, `configs/counting_config.yaml`)**:
   * **Multi-line directional counting (`MultiLineCounter`)** using 2D cross-product orientation tests (supports horizontal, vertical, and angled gates) with per-line deduplication, alongside the preserved single-line `VehicleCounter`.
   * **Spatial Density Heatmaps (`DensityHeatmap`)** with Gaussian-smoothed foreground-masked `COLORMAP_JET` overlays and congestion level classification.
   * **Time-Window Flow Stats (`TrafficStatsAggregator`)** computing deterministic video-time `vehicles/min` flow rates and active track averages, plus **rising-edge `EventProcessor`** emitting `line_crossing` and `congestion_alert` JSON logs.
4. **Asynchronous Backend & Persistence (`src/database/`, `src/workers/`, `src/api/`)**:
   * **PostgreSQL + SQLAlchemy 2.0 + Alembic migrations** persisting `VideoJob` metadata, progress, and `JobAnalyticsEvent` records via `JobRepository`.
   * **Redis + RQ (`visiontrack_video`)** coordinating an independent `VideoWorker` that loads weights once per worker process, streams frame progress over Redis Pub/Sub to **WebSocket (`WS /ws/jobs/{job_id}`)** clients, and supports cooperative cancellation (`DELETE /jobs/{job_id}`).
   * Preserves all synchronous v1 routes (`/`, `/health`, `/detect/image`, `/track/video`).
5. **5-Section Operator Platform (`dashboard.py`, `src/dashboard_helpers.py`)**:
   * Interactive Streamlit UI featuring **Overview**, **Video Monitoring** (async RQ queue + local video/image/demo studio), **Traffic Analytics** (heatmaps, multi-line counts, flow charts, event logs), **Historical Reports** (with `.csv` download), and **Model Performance** (PyTorch vs ONNX latency/memory charts).

---

## 3. Repository Layout

```text
VisionTrack/
├── .github/workflows/ci.yml            # GitHub Actions CI running full pytest suite
├── alembic/                            # Alembic migration scripts (bb46137be9be)
├── configs/
│   ├── counting_config.yaml            # Normalized multi-line tripwires & analytics settings
│   ├── dataset.yaml                    # KITTI paths, 5-class mapping, split bounds
│   ├── traffic_kitti.yaml              # Ultralytics dataset YAML
│   └── train_config.yaml               # Training hyperparameters (50 epochs, patience=10)
├── data/
│   ├── processed/kitti_yolo/           # Deterministic 80/10/10 split labels & manifests
│   └── samples/bus.jpg                 # Benchmark test image
├── docs/
│   ├── DEVELOPMENT_LOG.md              # Engineering session logs & test/benchmark records
│   └── IMPLEMENTATION_STATUS.md        # Milestone verification checklist
├── notebooks/
│   └── kitti_traffic_training_colab.ipynb  # Google Colab GPU fine-tuning & evaluation notebook
├── outputs/
│   ├── dataset_summary.md              # KITTI label & class-imbalance audit report
│   └── deployment_benchmark.json       # Measured PyTorch vs ONNX CPU benchmark & parity
├── src/
│   ├── analytics/                      # DensityHeatmap, TrafficStatsAggregator, EventProcessor
│   ├── api/                            # FastAPI app, schemas, routes/ (jobs, analytics, websocket)
│   ├── database/                       # SQLAlchemy engine, models, JobRepository
│   ├── deployment/                     # ONNX export, parity check, ONNXDetector, benchmarks
│   ├── dataset/                        # KITTI downloader, converter, splitter, validator
│   ├── evaluation/                     # Detection metrics (mAP/confusion) & CLEAR MOT tracking eval
│   ├── tracking/                       # KalmanFilter, ByteTrack association, counters, trackers
│   ├── training/                       # Trainer & MLflow SQLite tracker
│   ├── workers/                        # Redis/RQ queue, JobManager, independent VideoWorker
│   ├── dashboard_helpers.py            # Dashboard REST client & CSV serializers
│   ├── detection.py                    # YOLODetector, Detection, DetectionResult
│   ├── pipeline.py                     # VideoPipeline, multi-line HUD renderer
│   └── utils.py                        # Logging, device detection, Timer
├── tests/                              # 65 automated unit & integration tests
├── alembic.ini                         # Alembic config wired to DATABASE_URL
├── .env.example                        # Environment variable template
├── dashboard.py                        # 5-section Streamlit operator UI
├── main.py                             # Unified CLI (--mode image | video | demo)
├── prepare_dataset.py                  # KITTI dataset conversion & audit CLI
├── requirements.txt                    # Python dependencies
├── Dockerfile                          # Multi-purpose container image (API, Worker, Dashboard)
└── docker-compose.yml                  # 5-service stack: postgres, redis, api, worker, dashboard
```

---

## 4. Quickstart & Usage

### Local Setup (Python Virtual Environment)

```powershell
# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

Copy `.env.example` to `.env` when running against PostgreSQL and Redis locally. Without `DATABASE_URL` set, local runs fall back cleanly to SQLite (`sqlite:///./visiontrack.db`).

### 1. Full Docker Compose Stack (6 Services: API + Worker + React UI + Streamlit + Postgres + Redis)

```powershell
docker compose up --build
```

* **React Control-Room UI (Vite + Tailwind + Recharts)**: `http://localhost:3000`
* **FastAPI API & Swagger Docs**: `http://localhost:8000/docs` *(automatically runs `alembic upgrade head` on startup)*
* **Streamlit 5-Section UI**: `http://localhost:8501`
* **RQ Background Worker**: `visiontrack_worker` consuming `visiontrack_video` jobs from Redis (`6379`) and persisting results in PostgreSQL (`5432`).

### 2. Local Development Services

```powershell
# Apply database migrations (SQLite fallback or configured PostgreSQL)
.\.venv\Scripts\alembic upgrade head

# Start FastAPI microservice
.\.venv\Scripts\uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload

# Start React UI dev server (proxies /api -> http://127.0.0.1:8000)
npm --prefix frontend run dev

# Start RQ background video worker (Linux/Docker/WSL with Redis running)
# rq worker -u redis://localhost:6379/0 visiontrack_video

# Optional: Start Streamlit 5-section operator dashboard
.\.venv\Scripts\streamlit run dashboard.py
```

#### REST & WebSocket API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata and docs/health URLs |
| `GET` | `/health` | System status (`healthy` / `degraded`), device, `model_loaded`, uptime |
| `GET` | `/samples/bus` | Serves bundled sample image (`data/samples/bus.jpg`) for UI previews |
| `POST` | `/detect/image` | Upload JPEG/PNG $\to$ JSON detections, class counts, optional base64 preview *(v1)* |
| `POST` | `/track/video` | Synchronous short-clip tracking & directional counts *(v1)* |
| `POST` | `/jobs/video` | Upload video for async RQ queue processing $\to$ `202 Accepted` (`job_id`) |
| `GET` | `/jobs/{job_id}` | Current job status, progress `[0.0, 1.0]`, timestamps |
| `GET` | `/jobs/{job_id}/results` | Final counts, multi-line/density/time-window/event analytics, output paths |
| `GET` | `/jobs/{job_id}/media/stream` | Browser-compatible MJPEG stream of the annotated tracking video |
| `GET` | `/jobs/{job_id}/media/video` | Download completed annotated `.mp4` video |
| `GET` | `/jobs/{job_id}/media/heatmap` | Download/view generated spatial density heatmap `.png` |
| `DELETE` | `/jobs/{job_id}` | Cooperatively cancel a queued or running job |
| `GET` | `/analytics/summary` | Global aggregated job and directional vehicle totals |
| `GET` | `/analytics/trends` | Recent completed jobs ordered newest-first (`?limit=20`) |
| `GET` | `/analytics/benchmarks` | Serves PyTorch vs ONNX deployment benchmarks & KITTI eval JSONs |
| `WS` | `/ws/jobs/{job_id}` | Live JSON progress stream from Redis Pub/Sub until terminal state |

*Backend & Model Configuration*:
* `VISIONTRACK_BACKEND=pytorch` *(default)* or `onnx` (`VISIONTRACK_ONNX_PATH=models/yolo26n.onnx`)
* `VISIONTRACK_MODEL_PATH=weights/best.pt` *(optional explicit weight override)*

### 3. Unified CLI (`main.py`)

```powershell
.\.venv\Scripts\python main.py --mode image --source data/samples/bus.jpg
.\.venv\Scripts\python main.py --mode video --source path/to/traffic.mp4 --conf 0.25 --tripwire-y 240
.\.venv\Scripts\python main.py --mode demo
```

---

## 5. Benchmarks & Verification

### Custom 5-Class KITTI Model Evaluation ([kitti_eval_comparison.md](outputs/kitti_eval_comparison.md))

Evaluated on the **749 held-out KITTI test images** (`Tesla T4 GPU`, `imgsz=640`, `50` training epochs):

| Metric | Pretrained Baseline (`yolo26n.pt` COCO-mapped) | Fine-Tuned Custom (`models/best.pt`) | Delta |
| :--- | :---: | :---: | :---: |
| **mAP@50** | `0.2753` | **`0.8706`** | **`+0.5953`** |
| **mAP@50:95** | `0.1420` | **`0.5988`** | **`+0.4568`** |
| **Precision** | `0.3562` | **`0.9047`** | **`+0.5485`** |
| **Recall** | `0.3326` | **`0.7998`** | **`+0.4672`** |
| **Model Size** | `5.29 MB` | `5.17 MB` | `-0.12 MB` |

**Per-Class AP@50**: `car: 0.9442` (`+0.2202`) · `truck: 0.9429` (`+0.8315`) · `bus: 0.9074` (`+0.8314`) · `cyclist: 0.8194` (`+0.8161`) · `pedestrian: 0.7393` (`+0.2775`).

### PyTorch vs ONNX Runtime Benchmarks

* **Local CPU (`13th Gen Intel Core i5-1334U`, `yolo26n.pt` $\to$ `yolo26n.onnx`, [deployment_benchmark.json](outputs/deployment_benchmark.json))**:
  * PyTorch: `522.91 ms` mean (`P95 646.10 ms`, `1.91 FPS`) $\to$ **ONNX Runtime: `216.97 ms` mean (`P95 271.67 ms`, `4.61 FPS`)** (**`2.41x` CPU speedup**, `5/5` parity match, `mean_iou = 0.9826`).
* **Kaggle Tesla T4 GPU (`best.pt` $\to$ `best.onnx` `[1, 9, 8400]`, [kitti_deployment_benchmark.json](outputs/kitti_deployment_benchmark.json))**:
  * PyTorch: `24.67 ms` (`P95 32.24 ms`, `40.54 FPS`) $\to$ **ONNX Runtime: `18.11 ms` (`P95 18.41 ms`, `55.22 FPS`)** (**`1.362x` GPU speedup**, `2/2` parity match, `mean_iou = 0.8779`).

### Automated Test Suite (**66 / 66 Passing**)

```powershell
.\.venv\Scripts\pytest -v
```

| Test Module | Coverage |
| :--- | :--- |
| `tests/test_detection.py` | Path validation, `Timer`, CPU YOLO inference, explicit missing-weights guard |
| `tests/test_dataset_pipeline.py` & `tests/test_converter.py` | KITTI parsing, clamping, round-trip invariance, splits, `prepare_dataset` & audit |
| `tests/test_training_pipeline.py` | IoU edge cases, training YAML schema, device resolution, empty-dataset guard |
| `tests/test_evaluation.py` | `mAP@50`, `mAP@50:95`, confusion matrix, COCO-to-KITTI map, loss CSV, MLflow |
| `tests/test_tracking_pipeline.py` | `SimpleTracker` IoU cost matrix, Hungarian matching, `VehicleCounter` |
| `tests/test_kalman_tracker.py` | Kalman state updates, crossing IDs, occlusion + low-conf recovery, CLEAR MOT |
| `tests/test_pipeline.py` | Trajectory trail rendering, HUD overlay, synthetic MP4 `VideoPipeline` |
| `tests/test_analytics.py` | Multi-line YAML gates, `DensityHeatmap`, `TrafficStatsAggregator`, `EventProcessor` |
| `tests/test_api.py` & `tests/test_jobs_api.py` | Sync v1 endpoints + Async v2 job/analytics REST & WebSocket integration tests |
| `tests/test_deployment.py` | ONNX export, `onnx.checker`, standalone `ONNXDetector`, parity & benchmarks |
| `tests/test_dashboard.py` | Dashboard REST client, CSV export serialization, `dashboard.py` compile check |

### Security & Request Guard Configuration
* `VISIONTRACK_API_KEY`: Optional API key enforced via `X-API-Key` header (or `?api_key=` for WebSockets) on mutating/compute/analytics endpoints when set.
* `CORS_ALLOWED_ORIGINS`: Comma-separated explicit origins allowed by CORS (defaults to `http://localhost:5173,http://localhost:3000`).
* `MAX_IMAGE_UPLOAD_MB` / `MAX_VIDEO_UPLOAD_MB`: Chunked upload limits returning `HTTP 413` when exceeded (defaults: `10` / `200`).

### Known Limitations & Engineering Notes
* **KITTI Split Leakage Caveat:** The published KITTI benchmark (`0.8706 mAP@50`) used a deterministic frame-level random split (`seed=42`). Because KITTI contains consecutive driving frames, sequence-level similarity can exist across splits. `src/dataset/split.py` now supports `group_key` for sequence-grouped splitting when sequence IDs are available.
* **Class Imbalance & Domain Shift:** KITTI exhibits a `61.9x` class imbalance (`car`: `79.9%` vs. `bus`: `1.3%`). The fine-tuned dashcam detector excels on KITTI-like views (`bus AP@50: 0.9074`) but missed the close-up front bus on `data/samples/bus.jpg` (detected pedestrians only).
* **ONNX Parity Sample Size:** Fine-tuned `best.onnx` parity on Tesla T4 was checked on 2 detections in 1 image (`outputs/kitti_deployment_benchmark.json`). Local `yolo26n.onnx` parity passed `5/5` (`mean_iou=0.9826`).
* **Tracking Evaluation:** CLEAR MOT metrics (`src/evaluation/tracking_metrics.py`) are currently verified on synthetic sequences rather than a real identity-annotated dataset (e.g., KITTI Tracking / MOT17).
* **Live Multi-Container Compose Verification:** Host ports are parameterized in `docker-compose.yml` (`5433` / `6380` / `8001`); run `docker compose up --build` in Docker Desktop to verify end-to-end Postgres + Redis + RQ worker networking locally.

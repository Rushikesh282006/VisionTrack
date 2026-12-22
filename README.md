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

### 1. Full Docker Compose Stack (API + Worker + Dashboard + Postgres + Redis)

```powershell
docker compose up --build
```

* **FastAPI API & Swagger Docs**: `http://localhost:8000/docs` *(automatically runs `alembic upgrade head` on startup)*
* **Streamlit 5-Section UI**: `http://localhost:8501`
* **RQ Background Worker**: `visiontrack_worker` consuming `visiontrack_video` jobs from Redis (`6379`) and persisting results in PostgreSQL (`5432`).

### 2. Local Development Services

```powershell
# Apply database migrations (SQLite fallback or configured PostgreSQL)
.\.venv\Scripts\alembic upgrade head

# Start FastAPI microservice
.\.venv\Scripts\uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload

# Start RQ background video worker (Linux/Docker/WSL with Redis running)
# rq worker -u redis://localhost:6379/0 visiontrack_video

# Start Streamlit 5-section operator dashboard
.\.venv\Scripts\streamlit run dashboard.py
```

#### REST & WebSocket API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata and docs/health URLs |
| `GET` | `/health` | System status (`healthy` / `degraded`), device, `model_loaded`, uptime |
| `POST` | `/detect/image` | Upload JPEG/PNG $\to$ JSON detections, class counts, latency *(v1)* |
| `POST` | `/track/video` | Synchronous short-clip tracking & directional counts *(v1)* |
| `POST` | `/jobs/video` | Upload video for async RQ queue processing $\to$ `202 Accepted` (`job_id`) |
| `GET` | `/jobs/{job_id}` | Current job status, progress `[0.0, 1.0]`, timestamps |
| `GET` | `/jobs/{job_id}/results` | Final counts, multi-line/density/time-window/event analytics, output paths |
| `DELETE` | `/jobs/{job_id}` | Cooperatively cancel a queued or running job |
| `GET` | `/analytics/summary` | Global aggregated job and directional vehicle totals |
| `GET` | `/analytics/trends` | Recent completed jobs ordered newest-first (`?limit=20`) |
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

### PyTorch vs ONNX Runtime CPU Benchmark ([deployment_benchmark.json](outputs/deployment_benchmark.json))

Measured on local CPU (`13th Gen Intel Core i5-1334U`, `640x640`, `data/samples/bus.jpg`, `3` warmup runs, `15` timed runs, `CPUExecutionProvider`):

| Backend | Weights | Size | Mean Latency | P95 Latency | FPS | Process RSS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **PyTorch (`YOLODetector`)** | `models/yolo26n.pt` | `5.29 MB` | `522.91 ms` | `646.10 ms` | `1.91` | `605.22 MB` |
| **ONNX Runtime (`ONNXDetector`)** | `models/yolo26n.onnx` | `9.43 MB` | **`216.97 ms`** | **`271.67 ms`** | **`4.61`** | `692.80 MB` *(cumulative)* |

* **Speedup**: **`2.41x` faster** mean CPU inference (`522.91 ms` $\to$ `216.97 ms`).
* **Prediction Parity**: `5 / 5` detections matched (`match_rate = 1.0`, `mean_iou = 0.9826`, `max_conf_diff = 0.0996`).

### Automated Test Suite (**65 / 65 Passing**)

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

### Pending External Verification
* **Custom 5-Class KITTI GPU Training**: Run [notebooks/kitti_traffic_training_colab.ipynb](notebooks/kitti_traffic_training_colab.ipynb) on Google Colab GPU to produce fine-tuned `weights/best.pt` and pretrained vs fine-tuned `kitti_eval_comparison.json`.
* **Live Multi-Container Compose Verification**: Run `docker compose up --build` in Docker Desktop to verify end-to-end Postgres + Redis + RQ worker container networking.

# VisionTrack: Intelligent Traffic Monitoring, Multi-Object Tracking & Analytics Platform

[![Python 3.11 | 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-orange.svg)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.8%2B-green.svg)](https://opencv.org/)
[![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLO26n%20%2F%20YOLOv8-purple.svg)](https://github.com/ultralytics/ultralytics)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)](https://streamlit.io/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment%20Tracking-0194E2.svg)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/pytest-43%20passed-brightgreen.svg)](tests/)

**VisionTrack** is an end-to-end Computer Vision and Intelligent Transportation System (ITS) engineered for vehicle and pedestrian detection, multi-object tracking (MOT), virtual tripwire flow counting, live heads-up display (HUD) video analytics, reproducible dataset preparation, MLflow experiment tracking, and containerized microservice deployment.

---

## 1. System Architecture

VisionTrack separates **inference/tracking/analytics core modules** (`src/`) from **serving interfaces** (FastAPI, Streamlit, CLI) and **offline training/evaluation workflows** (KITTI preparation, Google Colab GPU fine-tuning, MLflow tracking).

```mermaid
flowchart TB
    subgraph Clients["Client & Operator Interfaces"]
        UI["Streamlit Dashboard<br/>(dashboard.py :8501)"]
        API_Client["REST / Swagger Clients<br/>(/docs)"]
        CLI["Unified CLI<br/>(main.py --mode image|video|demo)"]
    end

    subgraph Serving["Application & Serving Layer"]
        FastAPI["FastAPI Service<br/>(src/api/app.py :8000)<br/>Lifespan Cache + Pydantic v2"]
    end

    subgraph Core["Core Computer Vision & Analytics Engine (src/)"]
        Det["YOLODetector<br/>(src/detection.py)<br/>Explicit Weight Resolution"]
        Track["SimpleTracker<br/>(src/tracking/tracker.py)<br/>IoU Cost + SciPy Hungarian"]
        Count["VehicleCounter<br/>(src/tracking/counter.py)<br/>CCW Tripwire Intersection"]
        Pipe["VideoPipeline & HUD<br/>(src/pipeline.py)<br/>Trails + Alpha Banner + MP4/Stream"]
    end

    subgraph Offline["Data Engineering, Training & Evaluation"]
        Prep["KITTI-to-YOLO Pipeline<br/>(prepare_dataset.py + src/dataset/)"]
        Train["Configurable Trainer & Colab GPU<br/>(src/training/train.py + notebooks/)"]
        MLflow["MLflow SQLite Tracker<br/>(src/training/experiment_tracker.py)"]
        Eval["Detection Metrics & Benchmarks<br/>(src/evaluation/detection_metrics.py)"]
    end

    subgraph Storage["Artifacts, Models & Outputs"]
        Weights["Model Checkpoints<br/>(models/yolo26n.pt | weights/best.pt)"]
        Outputs["Annotated Media & Reports<br/>(outputs/)"]
    end

    UI --> Pipe
    UI --> Det
    CLI --> Pipe
    CLI --> Det
    API_Client --> FastAPI
    FastAPI --> Det
    FastAPI --> Pipe

    Pipe --> Det
    Det --> Track
    Track --> Count
    Count --> Pipe

    Weights -.-> Det
    Pipe --> Outputs

    Prep --> Train
    Train --> MLflow
    Train --> Eval
    Eval --> Outputs
    Train -.-> Weights
```

### Per-Frame Video Processing Pipeline

```mermaid
flowchart LR
    F["Video Frame (BGR)"] --> D["1. Detect<br/>YOLODetector.predict"]
    D --> M["2. Associate<br/>1 - IoU Cost Matrix<br/>SciPy Hungarian Matching"]
    M --> L["3. Track Lifecycle<br/>New -> Tracked -> Lost -> Removed"]
    L --> C["4. Tripwire Count<br/>CCW Segment Intersection<br/>Incoming vs Outgoing"]
    C --> H["5. Render HUD<br/>Motion Trails + Alpha Banner"]
    H --> O["MP4 Export & Live Callback"]
```

---

## 2. Core Capabilities

1. **Explicit Object Detection (`src/detection.py`)**:
   * Wraps Ultralytics YOLO (`yolo26n.pt` pretrained COCO weights or fine-tuned `weights/best.pt` / `VISIONTRACK_MODEL_PATH`) with structured `Detection` and `DetectionResult` dataclasses, per-request `conf_threshold` overrides, and strict error handling (no silent architecture substitution unless explicitly opted in).
2. **Multi-Object Tracking (`src/tracking/tracker.py`)**:
   * Computes $(M \times N)$ $1 - \text{IoU}$ cost matrices and performs cost-gated bipartite assignment via `scipy.optimize.linear_sum_assignment` (with a pure-NumPy greedy fallback when SciPy is unavailable).
   * Coordinates a 4-stage track state machine (`New` $\to$ `Tracked` $\to$ `Lost` $\to$ `Removed`) with 30-point centroid trajectory history.
3. **Directional Virtual Tripwire Counting (`src/tracking/counter.py`)**:
   * Uses 2D counter-clockwise (`ccw`) segment intersection tests between consecutive track centroids and the configurable virtual tripwire, classifying `incoming` vs. `outgoing` crossings per object class with `counted_ids` deduplication.
4. **Real-Time Video Pipeline & HUD (`src/pipeline.py`)**:
   * Combines detection, tracking, directional counting, yellow trajectory polylines, and an alpha-blended telemetry banner (`FPS`, active tracks, incoming/outgoing/total counts), supporting both MP4 export and per-frame UI streaming via `frame_callback`.
5. **Interactive Operator Dashboard (`dashboard.py`)**:
   * Streamlit UI with `@st.cache_resource` model caching, dynamic model class resolution, confidence/tripwire sliders, live frame-by-frame video streaming, category bar charts, MP4 download, and a synthetic traffic demo studio.
6. **Production REST API (`src/api/app.py`, `src/api/schemas.py`)**:
   * FastAPI microservice with `lifespan` model initialization, CORS middleware, and Pydantic v2 request/response contracts (`/`, `/health`, `/detect/image`, `/track/video`).
7. **KITTI Dataset Engineering, Training & Evaluation (`src/dataset/`, `src/training/`, `src/evaluation/`)**:
   * Deterministic `80/10/10` (`seed=42`) KITTI-to-YOLO conversion with leakage checks, bounding-box clamping, imbalance auditing (`outputs/dataset_summary.md`), SQLite-backed MLflow experiment logging, and `mAP@50`, `mAP@50:95`, per-class AP, confusion matrix, and latency benchmarking.
8. **Containerization & CI (`Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`)**:
   * Multi-service Docker Compose orchestration (`api` + `dashboard` sharing `./outputs`) and automated GitHub Actions CI running `pytest -v`.

---

## 3. Repository Layout

```text
VisionTrack/
├── .github/workflows/ci.yml          # GitHub Actions CI pipeline (pytest -v)
├── configs/
│   ├── dataset.yaml                  # KITTI paths, 5-class mapping, split & validation bounds
│   ├── traffic_kitti.yaml            # Ultralytics YOLO dataset config
│   └── train_config.yaml             # Training hyperparameters (50 epochs, patience=10, AdamW)
├── data/
│   ├── raw/kitti/                    # Raw KITTI annotations (images acquired in Colab)
│   ├── processed/kitti_yolo/         # Split manifests & YOLO labels (train, val, test)
│   └── samples/bus.jpg               # Sample benchmark image
├── docs/
│   ├── DEVELOPMENT_LOG.md            # Engineering session log & test records
│   └── IMPLEMENTATION_STATUS.md      # VisionTrack 2.0 milestone status tracker
├── models/                           # Local model checkpoints (*.pt gitignored)
├── notebooks/
│   └── kitti_traffic_training_colab.ipynb  # Google Colab GPU training & evaluation notebook
├── outputs/
│   ├── bus_detected.jpg              # Sample annotated image output
│   ├── traffic_tracked.mp4           # Sample tracked video output
│   └── dataset_summary.md            # Verified KITTI dataset audit & class-imbalance report
├── src/
│   ├── api/                          # FastAPI app (app.py) and Pydantic schemas (schemas.py)
│   ├── dataset/                      # KITTI downloader, converter, splitter, validator, visualizer
│   ├── evaluation/                   # Detection metrics (mAP, confusion matrix, latency, model diff)
│   ├── tracking/                     # MOT tracker (tracker.py) & tripwire counter (counter.py)
│   ├── training/                     # Trainer (train.py), IoU (metrics.py), MLflow tracker
│   ├── detection.py                  # YOLODetector, Detection, DetectionResult
│   ├── pipeline.py                   # VideoPipeline, draw_track_trail, render_pipeline_hud
│   └── utils.py                      # Logging, device manager, path validation, Timer
├── tests/                            # 43 automated unit & integration tests
├── dashboard.py                      # Streamlit operator web UI
├── main.py                           # Unified CLI (--mode image | video | demo)
├── prepare_dataset.py                # KITTI dataset preparation & validation runner
├── pytest.ini                        # Pytest path & discovery config
├── requirements.txt                  # Python dependencies
├── Dockerfile                        # python:3.11-slim container image
└── docker-compose.yml                # Multi-container API + Dashboard orchestration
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

### 1. Interactive Web Dashboard (Streamlit)

```powershell
.\.venv\Scripts\streamlit run dashboard.py
```

Open **`http://localhost:8501`** for:
* **Image Detection**: Upload images or run on `data/samples/bus.jpg` with confidence tuning and class charts.
* **Video Tracking**: Upload `.mp4`/`.avi`/`.mov` footage, watch live frame-by-frame tracking & tripwire counts, and download the annotated `.mp4`.
* **Live Synthetic Demo**: Generate a 60-frame highway sequence and stream tracking telemetry in real time.

### 2. REST API Microservice (FastAPI)

```powershell
.\.venv\Scripts\uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Interactive Swagger docs are available at **`http://127.0.0.1:8000/docs`**.

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service metadata and docs/health URLs |
| `GET` | `/health` | System status (`healthy` / `degraded`), device, `model_loaded`, uptime |
| `POST` | `/detect/image` | Upload JPEG/PNG + `conf_threshold` $\to$ JSON bounding boxes, counts, latency |
| `POST` | `/track/video` | Upload video + `tripwire_ratio` + `max_frames` $\to$ directional counts & FPS |

*Optional model selection*: Set `VISIONTRACK_MODEL_PATH=path/to/weights.pt` or place fine-tuned weights at `weights/best.pt` (checked before `models/yolo26n.pt`).

### 3. Unified CLI (`main.py`)

```powershell
# Single-image detection
.\.venv\Scripts\python main.py --mode image --source data/samples/bus.jpg

# Video tracking & virtual tripwire counting
.\.venv\Scripts\python main.py --mode video --source path/to/traffic.mp4 --conf 0.25 --tripwire-y 240

# Synthetic traffic demo
.\.venv\Scripts\python main.py --mode demo
```

### 4. Docker Compose Deployment

Ensure Docker Desktop / Engine is running, then launch both services together:

```powershell
docker compose up --build
```

* **FastAPI API**: `http://localhost:8000/docs` (health-checked before starting the dashboard)
* **Streamlit Dashboard**: `http://localhost:8501`

---

## 5. Dataset Preparation, GPU Training & Evaluation

* **KITTI 2D Audit ([outputs/dataset_summary.md](outputs/dataset_summary.md))**:
  * **7,481** label files partitioned deterministically (`seed=42`) into **5,984** train / **748** val / **749** test with **39,597** boxes across 5 target classes (`car`, `truck`, `bus`, `pedestrian`, `cyclist`) and `0` validation errors.
  * Audited class imbalance ratio: **61.9x** (`car`: 79.9% vs. `bus`: 1.3%).
* **Google Colab GPU Training**:
  * Open [notebooks/kitti_traffic_training_colab.ipynb](notebooks/kitti_traffic_training_colab.ipynb) on a Colab GPU runtime (`T4` / `V100`) to acquire KITTI images (`prepare_dataset.py --download-labels --download-images --link-images --remove-archives`), run 50-epoch fine-tuning with early stopping (`patience=10`), log runs to MLflow (`mlflow.db`), and compare the COCO-mapped pretrained baseline against the custom fine-tuned model (`mAP@50`, `mAP@50:95`, per-class AP, confusion matrix, and latency).

---

## 6. Verification & Baseline Measurements

### Automated Test Suite (43 / 43 Passing)

```powershell
.\.venv\Scripts\pytest -v
```

| Test Module | Coverage |
| :--- | :--- |
| `tests/test_detection.py` | Path validation, `Timer`, CPU YOLO inference, explicit missing-weights guard |
| `tests/test_dataset_pipeline.py` & `tests/test_converter.py` | KITTI parsing, clamping, round-trip invariance, splits, `prepare_dataset` & audit |
| `tests/test_training_pipeline.py` | IoU edge cases, training YAML schema, device resolution, empty-dataset guard |
| `tests/test_evaluation.py` | `mAP@50`, `mAP@50:95`, confusion matrix, COCO-to-KITTI map, loss CSV, MLflow |
| `tests/test_tracking_pipeline.py` | IoU cost matrix, Hungarian matching, track state machine, `VehicleCounter` |
| `tests/test_pipeline.py` | Trajectory trail rendering, HUD overlay, synthetic MP4 `VideoPipeline` |
| `tests/test_api.py` | FastAPI `TestClient` integration tests (`/`, `/health`, `/detect/image`, `/track/video`) |

### Edge CPU Inference Baseline

Measured on local Windows CPU (`models/yolo26n.pt`, `640x640`, `data/samples/bus.jpg`, 5 timed runs after warm-up):
* **Mean Latency**: `859.0 ms` (~1.16 FPS) | **Min**: `466.5 ms` | **Max**: `1360.4 ms`
* **Detections**: `5` objects (`{'bus': 1, 'person': 4}`)

---

## 7. Roadmap (VisionTrack 2.0)

Active multi-phase engineering progress is tracked in [docs/IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md) and [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md):

* **Phase 0 & Phase 1 (Code Complete locally; Colab GPU run pending)**: Dataset audit, MLflow tracker, detection evaluation suite, Colab GPU training notebook.
* **Phase 2 (Next)**: 8-state Kalman Filter (`src/tracking/kalman_filter.py`) + ByteTrack two-stage association (`src/tracking/association.py`).
* **Phase 3**: Multi-line counting, time-window statistics, and traffic density heatmaps (`src/analytics/`).
* **Phase 4**: Asynchronous video worker architecture with PostgreSQL (SQLAlchemy + Alembic), Redis/RQ queues, and WebSocket job progress.
* **Phase 5 & 6**: ONNX Runtime export/benchmarking and dashboard/release `v2.0.0`.

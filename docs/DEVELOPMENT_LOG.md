# VisionTrack 2.0 — Development Log

## Day 0 / Phase 0 — Repository Audit & Baseline (2026-12-01)

### Completed
- Performed full repository inspection across `src/`, `configs/`, `tests/`, `notebooks/`, `dashboard.py`, `main.py`, `Dockerfile`, `docker-compose.yml`, and `.github/workflows/ci.yml`.
- Verified Git status (`main` at `e28e63f`, working tree clean).
- Executed full automated test suite: `34 / 34` tests passing (`79.001s`) using `unittest discover`.
- Measured baseline CPU inference latency on `models/yolo26n.pt` (`640x640`, `data/samples/bus.jpg`, 5 timed runs after warm-up): `mean = 859.0 ms`, `min = 466.5 ms`, `max = 1360.4 ms`, `5` detections (`{'bus': 1, 'person': 4}`).
- Audited installed `.venv` packages (`torch 2.15.0+cpu`, `ultralytics 8.4.212`, `opencv-python 5.0.0.93`, `fastapi 0.163.2`, `streamlit 1.67.0`).
- Audited KITTI dataset state: `data/raw/kitti/training/label_2` has `7,481` `.txt` files; `image_2/` is not stored locally; `data/processed/kitti_yolo/images/{train,val,test}` currently contains `0` images while `labels/` contains `5,984 / 748 / 749` files.
- Confirmed user preference: **GPU training will be executed on Google Colab** (so 12.6 GB KITTI images should be downloaded/prepared directly in Colab rather than stored locally on disk).

### Key Technical Debt Identified
1. Silent model substitution (`yolo26n.pt` -> `yolov8n.pt`) in `src/detection.py` and `.github/workflows/ci.yml`, plus config mismatch between `configs/train_config.yaml` and `notebooks/kitti_traffic_training_colab.ipynb`.
2. `prepare_dataset.py` does not copy/link split images into `data/processed/kitti_yolo/images/{train,val,test}`, falls back to `1242x375` when images are missing locally, and creates an unused `all_labels/` directory.
3. `src/training/train.py` ignores its `device` parameter, has no early stopping or MLflow tracking, and `configs/train_config.yaml` sets `epochs: 3`.
4. `SimpleTracker` lacks Kalman motion prediction and two-stage ByteTrack association; `scipy` is missing locally so it falls back to greedy matching.
5. `VehicleCounter` supports only one line and assumes vertical motion (`curr_pt[1] > prev_pt[1]`).
6. `POST /track/video` runs video inference synchronously inside an `async def` FastAPI handler without job queuing or PostgreSQL/Redis persistence.
7. `pytest`, `scipy`, `mlflow`, `scikit-learn`, `sqlalchemy`, `alembic`, `psycopg2-binary`, `redis`, `rq`, `onnx`, and `onnxruntime` are not yet installed.

### Files Created
- `docs/DEVELOPMENT_LOG.md`
- `docs/IMPLEMENTATION_STATUS.md`

### Tests Run
- `.\.venv\Scripts\python -m unittest discover tests -v` → `Ran 34 tests in 79.001s` (`OK`).

### Blockers / Pending Decisions
- Awaiting user approval to install Phase 1 dependencies (`pytest`, `scipy`, `mlflow`, `scikit-learn`) and begin Day 1 code edits.

### Next Objectives (Phase 1 — Day 1)
1. Install approved Phase 1 dependencies and update `requirements.txt`.
2. Upgrade `prepare_dataset.py` and `src/dataset/` so Colab can download/extract KITTI images & labels cleanly into `images/{train,val,test}` and `labels/{train,val,test}` with true image sizes and imbalance reporting.
3. Make model loading explicit (no silent architecture substitution) and align `configs/train_config.yaml` for Colab GPU training.

---

## Day 1 / Phase 1 — Dataset Pipeline Repair & Explicit Model Loading (2026-12-01)

### Completed
- **Dependencies Installed & Recorded**: Installed `pytest==9.2.0`, `scipy==1.18.1`, `mlflow==3.18.0`, `scikit-learn==1.9.1` into `.venv` and updated `requirements.txt`.
- **Dataset Pipeline Repair & Validation Upgrade**:
  - Updated `src/dataset/validator.py` with `ValidationReport`, `audit_yolo_directory`, and `generate_dataset_summary_markdown` (tracking true min/max box dimensions, parse/bounds/class/zero-area counts, empty file counts, and max-to-min class imbalance ratio `61.9x`).
  - Added `acquire_kitti_images` to `src/dataset/downloader.py` for Google Colab GPU image acquisition.
  - Rewrote `prepare_dataset.py` to use the existing `src/dataset/` pure functions (`convert_kitti_file`, `split_dataset`, `audit_yolo_directory`), copy/symlink images into `images/{train,val,test}` when present, check zero split overlap, and remove dead `all_labels/` creation.
  - Executed `prepare_dataset.py` locally: `7,481` label files, `39,597` boxes, `100% CLEAN`, `0/7,481` images locally (Colab acquisition path ready).
- **Explicit Model Loading & Config Alignment**:
  - Updated `YOLODetector.__init__` in `src/detection.py` so missing local weight paths raise `FileNotFoundError` instead of silently substituting `yolov8n.pt` (with opt-in `allow_fallback=True` + explicit `fallback_model`).
  - Updated `find_weights()` (`src/api/app.py`), `get_cached_detector()` (`dashboard.py`), and `resolve_model_path()` (`main.py`) to honor `VISIONTRACK_MODEL_PATH` and check `weights/best.pt` / `models/best.pt` before base `yolo26n.pt`.
  - Fixed `.github/workflows/ci.yml` to download `yolo26n.pt` directly instead of copying `yolov8n.pt` over `models/yolo26n.pt`, and switched CI test command to `pytest -v`.
  - Updated `configs/train_config.yaml` to explicit Colab settings (`epochs: 50`, `patience: 10`, `batch: 16`, `lr0: 0.002`, `close_mosaic: 10`).
  - Added `pytest.ini` (`pythonpath = .`) and updated `.gitignore`.

### Files Created / Modified
- Created: `pytest.ini`
- Modified: `requirements.txt`, `.gitignore`, `src/dataset/validator.py`, `src/dataset/downloader.py`, `src/dataset/__init__.py`, `prepare_dataset.py`, `outputs/dataset_summary.md`, `configs/traffic_kitti.yaml`, `configs/train_config.yaml`, `src/detection.py`, `src/api/app.py`, `dashboard.py`, `main.py`, `.github/workflows/ci.yml`, `tests/test_detection.py`, `tests/test_dataset_pipeline.py`

### Tests Run
- `.\.venv\Scripts\pytest -v` → **36 passed, 1 warning in 86.81s** (`34` original tests + `test_missing_model_raises_without_silent_fallback` + `test_audit_yolo_directory_and_prepare_dataset_with_images`).

### Pending / Next Day Objectives (Phase 1 — Days 2–3)
1. Implement `src/training/experiment_tracker.py` (MLflow experiment logging wrapper).
2. Implement `src/evaluation/detection_metrics.py` (mAP@50, mAP@50:95, per-class AP, confusion matrix, latency benchmarking).
3. Upgrade `src/training/train.py` (respect `device` argument, dataset image presence guard, MLflow integration) and `notebooks/kitti_traffic_training_colab.ipynb` (Colab GPU + Drive checkpoints + pretrained vs fine-tuned evaluation).

---

## Day 2–3 / Phase 1 — MLflow Tracking, Evaluation Engine & Colab Training Pipeline (2026-12-01)

### Completed
- **MLflow Experiment Tracker (`src/training/experiment_tracker.py`)**:
  - Built `ExperimentTracker` using MLflow 3.18's SQLite backend (`mlflow.db` + scoped `artifacts/`), disabling `mlflow.telemetry` (`MLFLOW_DISABLE_TELEMETRY=true`) to prevent Windows sandbox `0xc0000008` crashes.
  - Supports nested config flattening (`flatten_params`), metric key sanitization, `results.csv` epoch-by-epoch loss/metric logging, and artifact uploads (`weights`, `plots`, `training`).
- **Detection Evaluation & Benchmarking (`src/evaluation/detection_metrics.py`)**:
  - Built deterministic ground-truth vs prediction evaluators (`compute_ap_from_pr`, `compute_detection_confusion_matrix`, `evaluate_predictions`) computing `mAP@50`, `mAP@50:95`, `precision`, `recall`, per-class AP, and `(N+1) x (N+1)` background-aware confusion matrices.
  - Added `evaluate_coco_baseline_on_yolo_dataset` with explicit `COCO_TO_KITTI_CLASS_MAP` so 80-class COCO pretrained baselines can be evaluated apples-to-apples against 5-class KITTI splits.
  - Added `evaluate_yolo_checkpoint`, `parse_training_losses`, `measure_model_size_mb`, `benchmark_detector_latency` (`mean_ms`, `p95_ms`, `fps`), `compare_detection_models`, and `save_evaluation_report` (JSON + Markdown).
- **Training Runner & Colab Notebook (`src/training/train.py`, `notebooks/kitti_traffic_training_colab.ipynb`)**:
  - Fixed `resolve_train_device` so explicit `"cpu"`/`"0"` choices are honored, added `validate_training_dataset` fast-fail guard, integrated `ExperimentTracker`, and added optional `checkpoint_export_dir` (for Google Drive backup).
  - Upgraded `notebooks/kitti_traffic_training_colab.ipynb` for Google Colab GPU + Drive persistence + KITTI acquisition (`--link-images --remove-archives`) + pretrained-vs-finetuned comparison export.

### Files Created / Modified
- Created: `src/training/experiment_tracker.py`, `src/evaluation/__init__.py`, `src/evaluation/detection_metrics.py`, `tests/test_evaluation.py`
- Modified: `.gitignore`, `src/training/__init__.py`, `src/training/train.py`, `notebooks/kitti_traffic_training_colab.ipynb`, `tests/test_training_pipeline.py`

### Tests Run
- `.\.venv\Scripts\pytest -v` → **43 passed, 2 warnings in 1054.38s** (`36` prior tests + `5` evaluation/MLflow tests + `2` trainer device/validation tests).

### Blockers / Pending External Execution
- **Colab GPU Execution Needed**: Running the actual 50-epoch GPU training (`notebooks/kitti_traffic_training_colab.ipynb`) requires opening the notebook in Google Colab with a GPU runtime (T4/V100) to produce `weights/best.pt` and live evaluation artifacts (`outputs/kitti_eval_comparison.json` / `.md`).

### Next Objectives (Phase 2 — Days 7–11, or Colab Run When Ready)
1. Implement `src/tracking/kalman_filter.py` (8-state `[cx, cy, a, h, vx, vy, va, vh]` constant-velocity Kalman Filter with predict & measurement update).
2. Implement `src/tracking/association.py` (ByteTrack-style 2-stage high-confidence + low-confidence recovery association with SciPy Hungarian matching).
3. Upgrade `src/tracking/tracker.py` (keeping `SimpleTracker` intact as baseline) and integrate into `src/pipeline.py`.

---

## Phase 2 (Days 7–11) — Kalman Filter, ByteTrack Association & MOT Evaluation (2026-12-20)

### Completed
- **8-State Bounding-Box Kalman Filter (`src/tracking/kalman_filter.py`)**:
  - Implemented `bbox_to_z`, `z_to_bbox`, and `KalmanFilter` (`initiate`, `predict`, `project`, `update`) over `[cx, cy, a, h, vx, vy, va, vh]` with box-height-scaled `Q` and `R` noise matrices.
- **ByteTrack Two-Stage Association (`src/tracking/association.py`)**:
  - Implemented `split_detections_by_confidence` and `two_stage_associate` (Stage 1 high-confidence Hungarian matching, Stage 2 stricter low-confidence track recovery with noise rejection).
- **Tracker & Pipeline Integration (`src/tracking/tracker.py`, `src/tracking/__init__.py`, `src/pipeline.py`)**:
  - Implemented `KalmanTrack` and `ByteTrackTracker` while preserving `SimpleTracker` intact as baseline.
  - Updated `VideoPipeline` to default to `ByteTrackTracker` and pass `low_conf_thresh` down to `YOLODetector` when using ByteTrack so low-confidence boxes reach Stage 2 recovery.
- **Identity-Annotated Tracking Evaluation & Behavioral Tests (`src/evaluation/tracking_metrics.py`, `tests/test_kalman_tracker.py`)**:
  - Implemented CLEAR MOT evaluator (`evaluate_tracking_sequence`, `TrackingEvalReport`) computing `TP`, `FP`, `FN`, `id_switches`, and `MOTA` strictly from identity-annotated ground-truth sequences.
  - Added 6 behavioral tests covering Kalman velocity convergence, crossing vehicles without ID swap, occlusion + low-confidence recovery + noise rejection, track expiration, pipeline `conf_threshold=None` pass-through, and `ByteTrackTracker` vs `SimpleTracker` MOTA comparison.

### Files Created / Modified
- Created: `src/tracking/kalman_filter.py`, `src/tracking/association.py`, `src/evaluation/tracking_metrics.py`, `tests/test_kalman_tracker.py`
- Modified: `src/tracking/tracker.py`, `src/tracking/__init__.py`, `src/pipeline.py`, `src/evaluation/__init__.py`, `README.md`, `docs/DEVELOPMENT_LOG.md`, `docs/IMPLEMENTATION_STATUS.md`

### Tests Run
- `.\.venv\Scripts\pytest -v` → **49 passed, 2 warnings in 62.86s**.

### Next Objectives
- Either **Phase 3 (Days 12–15)**: Multi-line counting (`configs/counting_config.yaml`, `counter.py`), traffic density heatmaps (`src/analytics/density.py`), time-window stats & events (`traffic_stats.py`, `event_processor.py`), OR jump to **Phase 4 (Days 16–22)**: PostgreSQL + Redis/RQ + FastAPI async job pipeline (user previously expressed interest in prioritizing Phase 4 after Phase 2).





---

## Phase 4 (Days 16–22) — PostgreSQL, Alembic, Redis/RQ Worker & Async FastAPI/WebSocket API (2026-12-20)

### Completed
- **Database & Repository Layer (`src/database/`)**:
  - Created `connection.py` (SQLAlchemy engine + session factory + `get_db`, SQLite fallback for local tests, PostgreSQL ready), `models.py` (`VideoJob`, `JobStatus` enum, JSON `class_counts`/`analytics_summary`), and `JobRepository` in `repositories.py` (`create_job`, `get_job`, `update_status`, `save_results`, `get_analytics_summary`, `get_analytics_trends`).
  - Initialized Alembic (`alembic.ini`, `alembic/env.py`, migration `bb46137be9be_create_video_jobs_and_job_analytics_.py`) and verified `upgrade head` -> `downgrade base` -> `upgrade head`.
- **Redis Queue & Independent Worker (`src/workers/`)**:
  - Created `queue.py` (RQ `visiontrack_video` queue, cancellation flags, lightweight JSON Pub/Sub progress helpers), `video_worker.py` (process-cached `YOLODetector`, `ByteTrackTracker` + `VideoPipeline` execution, cooperative cancellation, DB persistence), and `job_manager.py` (`JobManager`, safe UUID upload handling).
- **Async REST & WebSocket Endpoints (`src/api/`)**:
  - Added `JobStatusResponse`, `JobResultResponse`, `AnalyticsSummaryResponse`, `AnalyticsTrendItem`, and `AnalyticsTrendsResponse` in `src/api/schemas.py`.
  - Implemented `POST /jobs/video`, `GET /jobs/{job_id}`, `GET /jobs/{job_id}/results`, `DELETE /jobs/{job_id}` in `src/api/routes/jobs.py`, `GET /analytics/summary` & `GET /analytics/trends` in `src/api/routes/analytics.py`, and `WS /ws/jobs/{job_id}` in `src/api/routes/websocket.py`.
  - Mounted routers into `src/api/app.py` while preserving all v1 endpoints (`/`, `/health`, `/detect/image`, `/track/video`).
- **Docker & CI Updates**:
  - Updated `Dockerfile` (copies `alembic.ini` & `alembic/`), `docker-compose.yml` (added `postgres:16-alpine`, `redis:7-alpine`, dedicated `rq worker` service, healthchecks, and Alembic migration startup), and `.github/workflows/ci.yml` (`MLFLOW_DISABLE_TELEMETRY=true`, `YOLO_CONFIG_DIR=/tmp/Ultralytics`).

### Files Created / Modified
- Created: `.env.example`, `alembic.ini`, `alembic/env.py`, `alembic/versions/bb46137be9be_create_video_jobs_and_job_analytics_.py`, `src/database/__init__.py`, `src/database/connection.py`, `src/database/models.py`, `src/database/repositories.py`, `src/workers/__init__.py`, `src/workers/queue.py`, `src/workers/video_worker.py`, `src/workers/job_manager.py`, `src/api/routes/__init__.py`, `src/api/routes/jobs.py`, `src/api/routes/analytics.py`, `src/api/routes/websocket.py`, `tests/test_jobs_api.py`
- Modified: `.gitignore`, `requirements.txt`, `src/api/schemas.py`, `src/api/app.py`, `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`, `docs/IMPLEMENTATION_STATUS.md`, `docs/DEVELOPMENT_LOG.md`

### Tests Run
- `.\.venv\Scripts\pytest -v` → **52 passed, 2 warnings in 47.91s** (includes 3 new integration test cases in `tests/test_jobs_api.py` plus all 5 v1 API tests in `tests/test_api.py`).

### Pending Verification
- Live `docker compose up --build` multi-container run against Docker Desktop (Postgres + Redis + API + RQ Worker + Dashboard).
- Colab GPU custom YOLO training run (`notebooks/kitti_traffic_training_colab.ipynb`).

### Next Objectives
- **Phase 3 (Days 12–15) — Traffic Analytics**: Multi-line configurable counting (`configs/counting_config.yaml`, `src/tracking/counter.py`), traffic density heatmaps (`src/analytics/density.py`), time-window stats (`src/analytics/traffic_stats.py`), and structured event processor (`src/analytics/event_processor.py`).


---

## Phase 3 (Days 12–15) — Multi-Line Counting, Density Heatmaps, Time-Window Stats & Event Processor (2026-12-21)

### Completed
- **Multi-Line Configurable Counting (`configs/counting_config.yaml`, `src/tracking/counter.py`)**:
  - Added normalized YAML tripwire configuration (`entry_gate`, `exit_gate`, time-window, heatmap grid/decay, and congestion threshold).
  - Implemented `CountingLine`, `load_counting_lines_from_yaml`, general 2D cross-product direction classification (`classify_crossing_direction`), and `MultiLineCounter` with per-line `counted_ids` duplicate prevention and `new_events` emission while preserving `VehicleCounter` 100%.
- **Spatial Traffic Density Heatmaps (`src/analytics/density.py`)**:
  - Implemented `DensityHeatmap` (`update`, `get_grid_density`, `render_overlay` with Gaussian smoothing + foreground-masked `COLORMAP_JET`, `save_overlay`, and `get_summary` congestion classification).
- **Time-Window Statistics (`src/analytics/traffic_stats.py`)**:
  - Implemented `TrafficStatsAggregator` using deterministic video-time bucketing (`max(frame_idx - 1, 0) / fps`), flow rate (`vehicles/min`), average/peak active tracks, class/line breakdowns, and JSON export.
- **Structured Events & End-to-End Wiring (`src/analytics/event_processor.py`, `src/pipeline.py`, `src/workers/video_worker.py`)**:
  - Implemented `TrafficEvent` and `EventProcessor` with rising-edge `congestion_alert` hysteresis and JSON export.
  - Integrated optional `MultiLineCounter`, `DensityHeatmap`, `TrafficStatsAggregator`, and `EventProcessor` into `VideoPipeline` (plus multi-line HUD rendering) and `process_video_job` (saving `{job_id}_heatmap.png` and persisting `analytics_summary` into `VideoJob`).

### Files Created / Modified
- Created: `configs/counting_config.yaml`, `src/analytics/__init__.py`, `src/analytics/density.py`, `src/analytics/traffic_stats.py`, `src/analytics/event_processor.py`, `tests/test_analytics.py`
- Modified: `src/tracking/counter.py`, `src/tracking/__init__.py`, `src/pipeline.py`, `src/workers/video_worker.py`, `docs/IMPLEMENTATION_STATUS.md`, `docs/DEVELOPMENT_LOG.md`

### Tests Run
- `.\.venv\Scripts\pytest -v` → **59 passed, 2 warnings in 58.06s** (includes all 7 new Phase 3 unit & pipeline integration tests in `tests/test_analytics.py`).

### Next Objectives
- **Phase 5 (Days 23–25) — Model Optimization**: Implement `src/deployment/onnx_export.py` (ONNX export & PyTorch/ONNX parity validation), `src/deployment/inference_backend.py` (configurable PyTorch / ONNX Runtime backend), and actual CPU/GPU benchmarks (mean/P95 latency, FPS, model size, memory usage).


---

## Phase 5 (Days 23–25) — ONNX Export, Parity Validation & Runtime Benchmarking (2026-12-22)

### Completed
- **Dependencies**: Added `onnx>=1.16.0` and `onnxruntime>=1.18.0` (`onnx-1.24.0`, `onnxruntime-1.32.0`) to `requirements.txt`; added `*.onnx` to `.gitignore`.
- **ONNX Export & Prediction Parity (`src/deployment/onnx_export.py`)**:
  - Implemented `export_yolo_to_onnx` (isolated temp export, `onnx.checker.check_model` graph verification, ONNX Runtime tensor inspection) and `validate_onnx_parity` (greedy class-consistent IoU & confidence score parity validation).
- **Standalone ONNX Runtime Backend & Benchmarks (`src/deployment/inference_backend.py`, `src/workers/video_worker.py`)**:
  - Implemented `letterbox_image`, `resolve_onnx_providers` (explicit CUDA/CPU availability detection without assuming GPU support), `ONNXDetector` (pure OpenCV + ONNX Runtime inference returning `DetectionResult`), `create_inference_backend` factory, `benchmark_backends`, and `save_benchmark_report`.
  - Wired `VISIONTRACK_BACKEND` / `VISIONTRACK_ONNX_PATH` support into `src/workers/video_worker.py`.
- **Measured CPU Benchmark (`13th Gen Intel Core i5-1334U`, `640x640`, `data/samples/bus.jpg`, `warmup=3`, `timed_runs=15`)**:
  - **Parity**: `5 / 5` matched (`match_rate = 1.0`, `mean_iou = 0.9826`, `max_conf_diff = 0.0996`, `passed = True`).
  - **PyTorch (`models/yolo26n.pt`, `5.29 MB`)**: `mean = 522.91 ms`, `P95 = 646.10 ms`, `FPS = 1.91`, `RSS = 605.22 MB` (baseline `564.64 MB`).
  - **ONNX Runtime (`models/yolo26n.onnx`, `9.43 MB`, `CPUExecutionProvider`)**: `mean = 216.97 ms`, `P95 = 271.67 ms`, `FPS = 4.61`, `RSS = 692.80 MB` (cumulative process RSS).
  - **Speedup**: **`2.41x` faster mean CPU latency**.
  - Saved full JSON report to `outputs/deployment_benchmark.json`.

### Files Created / Modified
- Created: `src/deployment/__init__.py`, `src/deployment/onnx_export.py`, `src/deployment/inference_backend.py`, `tests/test_deployment.py`, `outputs/deployment_benchmark.json`
- Modified: `.gitignore`, `requirements.txt`, `src/workers/video_worker.py`, `docs/IMPLEMENTATION_STATUS.md`, `docs/DEVELOPMENT_LOG.md`

### Next Objectives
- **Phase 6 (Days 26–30) — Dashboard & Release**: Upgrade `dashboard.py` with 5 views (**Overview**, **Video Monitoring**, **Traffic Analytics**, **Historical Reports**, **Model Performance**) + CSV export, live-verify `docker compose up --build`, finalize `README.md`, and prepare `visiontrack-v2.0.0`.


---

## Phase 6 (Days 26–30) — 5-Section Dashboard, CSV Exports, Documentation & Release Prep (2026-12-22)

### Completed
- **Dashboard API Client & CSV Export Helpers (`src/dashboard_helpers.py`)**:
  - Implemented `VisionTrackAPIClient` (`/health`, `/analytics/summary`, `/analytics/trends`, `/jobs/video` multipart upload, `/jobs/{id}`, `/jobs/{id}/results`, `DELETE /jobs/{id}`), `trends_to_csv_bytes`, `events_to_csv_bytes`, and `load_json_artifact`.
- **5-Section Streamlit Platform (`dashboard.py`)**:
  - Upgraded `dashboard.py` with **Overview**, **Video Monitoring** (async RQ job submission + live ByteTrack/SimpleTracker studio + image detection + synthetic demo), **Traffic Analytics** (multi-line counts, density heatmaps, time-window charts, event CSV export), **Historical Reports** (`/analytics/trends` + `.csv` download), and **Model Performance** (`outputs/deployment_benchmark.json` visualization + honest KITTI Colab status).
- **Documentation (`README.md`, `docs/IMPLEMENTATION_STATUS.md`, `docs/DEVELOPMENT_LOG.md`)**:
  - Rewrote `README.md` with VisionTrack 2.0 Mermaid architecture/pipeline diagrams, REST + WebSocket endpoints, Docker Compose 5-service guide, and real PyTorch vs ONNX CPU benchmark table.

### Files Created / Modified
- Created: `src/dashboard_helpers.py`, `tests/test_dashboard.py`
- Modified: `dashboard.py`, `README.md`, `docs/IMPLEMENTATION_STATUS.md`, `docs/DEVELOPMENT_LOG.md`

### Remaining Manual / External Steps for `visiontrack-v2.0.0`
1. Run `notebooks/kitti_traffic_training_colab.ipynb` in Google Colab GPU for custom 5-class `best.pt` & comparison report.
2. Run `docker compose up --build` in Docker Desktop to verify live 5-container networking (`postgres`, `redis`, `api`, `worker`, `dashboard`).
3. Record demonstration video and create GitHub `visiontrack-v2.0.0` release tag.


---

## Kaggle T4 GPU Training & React Frontend Upgrade (2026-12-29)

### Completed
- **Custom 5-Class KITTI Model Training (50 Epochs on Kaggle Tesla T4 GPU)**:
  - Trained `yolo26n.pt` across 5,984 KITTI images (`epochs=50`, `batch=16`, `patience=10`) with per-epoch checkpointing and disconnect auto-resume (`notebooks/kitti_traffic_training_kaggle.ipynb`).
  - **Held-Out 749-Image Test Split (`outputs/kitti_eval_comparison.json` / `.md`)**:
    - `mAP@50`: `0.2753` -> **`0.8706`** (`+0.5953`)
    - `mAP@50:95`: `0.1420` -> **`0.5988`** (`+0.4568`)
    - `Precision`: `0.3562` -> **`0.9047`** (`+0.5485`)
    - `Recall`: `0.3326` -> **`0.7998`** (`+0.4672`)
    - Per-Class AP@50: `car=0.9442`, `truck=0.9429`, `bus=0.9074`, `cyclist=0.8194`, `pedestrian=0.7393`.
  - **Custom `best.pt` -> `best.onnx` Benchmark (`outputs/kitti_deployment_benchmark.json`)**:
    - Parity: `2/2` matched (`match_rate=1.0`, `mean_iou=0.8779`, `max_conf_diff=0.0244`).
    - Tesla T4 GPU (`CUDAExecutionProvider`): `24.67 ms` (`40.54 FPS`) PyTorch -> **`18.11 ms` (`55.22 FPS`, `1.362x` speedup)** ONNX Runtime.
- **React Control-Room UI (`frontend/`) & FastAPI Media/Benchmark Extensions**:
  - Added `/jobs/{id}/media/video`, `/jobs/{id}/media/heatmap`, `/jobs/{id}/media/stream` (browser-universal MJPEG), `/analytics/benchmarks`, `/samples/bus`, and optional `include_image` base64 preview on `POST /detect/image`.
  - Built Vite + React + Tailwind + Recharts UI (`frontend/`) with Overview, Video Monitoring (live `WS /ws/jobs/{id}` + Image Lab), Traffic Analytics, Historical Reports (CSV export), and Model Performance charts.
  - Added `frontend` service (`:3000`) to `docker-compose.yml` and Node build job to `.github/workflows/ci.yml`.

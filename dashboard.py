"""
VisionTrack 2.0 - Intelligent Traffic Monitoring & Analytics Platform
=====================================================================
Five-section Streamlit operator platform:
  1. Overview             — Global backend KPIs, hardware & model status
  2. Video Monitoring     — Async RQ queue submission + live local MOT studio & demo
  3. Traffic Analytics    — Multi-line counts, density heatmaps, flow windows, events
  4. Historical Reports   — PostgreSQL job trends & CSV export
  5. Model Performance    — PyTorch vs ONNX CPU benchmark, parity & KITTI evaluation
"""

import os
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.analytics import DensityHeatmap, EventProcessor, TrafficStatsAggregator
from src.dashboard_helpers import (
    VisionTrackAPIClient,
    events_to_csv_bytes,
    get_api_base_url,
    load_json_artifact,
    trends_to_csv_bytes,
)
from src.deployment import create_inference_backend
from src.pipeline import VideoPipeline
from src.tracking.counter import CountingLine, MultiLineCounter
from src.tracking.tracker import ByteTrackTracker, SimpleTracker
from src.utils import get_device

st.set_page_config(
    page_title="VisionTrack 2.0 | Traffic Surveillance Platform",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def get_model_class_names(detector: Any) -> dict[int, str]:
    """Dynamically resolves class names directly from loaded weights."""
    if hasattr(detector, "class_names") and detector.class_names:
        return detector.class_names
    return {
        0: "car",
        1: "truck",
        2: "bus",
        3: "pedestrian",
        4: "cyclist",
    }


def resolve_default_weights(backend: str = "pytorch") -> Path:
    """Finds preferred local weights for the selected backend."""
    env_model = os.getenv("VISIONTRACK_MODEL_PATH")
    if env_model and Path(env_model).exists():
        return Path(env_model)

    if backend == "onnx":
        candidates = [
            Path("weights/best.onnx"),
            Path("models/best.onnx"),
            Path("models/yolo26n.onnx"),
        ]
    else:
        candidates = [
            Path("weights/best.pt"),
            Path("models/best.pt"),
            Path("models/yolo26n.pt"),
            Path("yolo26n.pt"),
            Path("models/yolov8n.pt"),
        ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[-1] if backend == "onnx" else candidates[2]


@st.cache_resource
def get_cached_detector(backend: str = "pytorch") -> Any:
    """Loads and caches the selected inference backend (`pytorch` or `onnx`) once."""
    weights = resolve_default_weights(backend=backend)
    return create_inference_backend(backend=backend, model_path=weights, device=get_device())


def setup_sidebar() -> dict[str, Any]:
    """Renders navigation, inference backend selector, and telemetry tuning sliders."""
    st.sidebar.title("🚦 VisionTrack 2.0")

    api_client = VisionTrackAPIClient()
    health = api_client.get_health()
    api_status = "🟢 API Connected" if health else "🟡 Standalone Mode"

    st.sidebar.markdown(
        f"**Hardware**: `{get_device().upper()}`  \n"
        f"**Backend Status**: {api_status}"
    )
    st.sidebar.divider()

    section = st.sidebar.radio(
        "Platform Section",
        [
            "Overview",
            "Video Monitoring",
            "Traffic Analytics",
            "Historical Reports",
            "Model Performance",
        ],
    )

    st.sidebar.divider()
    st.sidebar.subheader("Inference & Tracking")

    onnx_available = resolve_default_weights("onnx").exists()
    backend_options = ["pytorch", "onnx"] if onnx_available else ["pytorch"]
    backend = st.sidebar.selectbox("Inference Backend", backend_options, index=0)
    tracker_name = st.sidebar.selectbox(
        "Tracker Engine", ["ByteTrack (Kalman + 2-Stage)", "SimpleTracker (Baseline)"]
    )
    conf = st.sidebar.slider("Confidence Threshold", 0.10, 0.90, 0.25, 0.05)
    tripwire_pct = st.sidebar.slider("Virtual Tripwire Y (%)", 20, 80, 55, 5)

    st.sidebar.divider()
    st.sidebar.caption(f"API Target: `{get_api_base_url()}`")

    return {
        "section": section,
        "backend": backend,
        "tracker_name": tracker_name,
        "conf": conf,
        "tripwire_ratio": tripwire_pct / 100.0,
        "api_client": api_client,
        "health": health,
    }


def _build_tracker(tracker_name: str, conf: float):
    if tracker_name.startswith("Simple"):
        return SimpleTracker(max_cost=0.7, max_lost_frames=30)
    return ByteTrackTracker(high_conf_thresh=conf)


def _run_local_video_pipeline(
    detector: Any,
    video_path: str,
    out_path: str,
    conf: float,
    tripwire_ratio: float,
    tracker_name: str,
    max_frames: Optional[int],
    use_yaml_gates: bool = False,
) -> dict[str, Any]:
    """Runs local `VideoPipeline` with Phase 3 analytics & stores result in session state."""
    cap = cv2.VideoCapture(video_path)
    total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 100
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    effective_frames = min(max_frames, total_vid_frames) if max_frames else total_vid_frames
    class_names = get_model_class_names(detector)
    tracker = _build_tracker(tracker_name, conf)

    cfg_path = Path("configs/counting_config.yaml")
    if use_yaml_gates and cfg_path.exists():
        counter = MultiLineCounter.from_yaml(cfg_path, w, h, class_names=class_names)
    else:
        trip_y = float(h * tripwire_ratio)
        counter = MultiLineCounter(
            lines=[CountingLine(name="tripwire", line_start=(0.0, trip_y), line_end=(float(w), trip_y))],
            class_names=class_names,
        )

    heatmap = DensityHeatmap(frame_width=w, frame_height=h)
    stats = TrafficStatsAggregator(fps=fps, window_seconds=10.0)
    events = EventProcessor(fps=fps, congestion_track_threshold=12)

    pipeline = VideoPipeline(
        detector,
        tracker,
        counter,
        class_names=class_names,
        density_heatmap=heatmap,
        stats_aggregator=stats,
        event_processor=events,
    )

    frame_placeholder = st.empty()
    progress_bar = st.progress(0.0)
    status_text = st.empty()

    last_bgr: Optional[np.ndarray] = None

    def on_frame(annotated_bgr: np.ndarray, info: dict) -> None:
        nonlocal last_bgr
        last_bgr = annotated_bgr
        rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(rgb, channels="RGB", use_container_width=True)
        pct = min(1.0, info["frame_idx"] / max(effective_frames, 1))
        progress_bar.progress(pct)
        status_text.caption(
            f"Frame {info['frame_idx']} / {effective_frames} | "
            f"Tracks: {len(info['tracks'])} | FPS: {info['fps']:.1f} | "
            f"Count: {info['counts']['total']} "
            f"(In: {info['counts']['incoming']}, Out: {info['counts']['outgoing']})"
        )

    metrics = pipeline.process_video(
        input_path=video_path,
        output_path=out_path,
        max_frames=max_frames,
        frame_callback=on_frame,
        conf_threshold=conf,
    )

    progress_bar.empty()
    status_text.empty()

    heatmap_path = Path(out_path).with_name(f"{Path(out_path).stem}_heatmap.png")
    heatmap.save_overlay(heatmap_path, background_frame=last_bgr)

    analytics = metrics.get("analytics", {})
    analytics["heatmap_path"] = str(heatmap_path)
    metrics["analytics"] = analytics
    metrics["output_path"] = out_path
    st.session_state["latest_run"] = metrics
    return metrics


# ---------------------------------------------------------------------------
# Section 1: Overview
# ---------------------------------------------------------------------------
def render_overview(settings: dict[str, Any], detector: Any) -> None:
    st.header("🚦 VisionTrack 2.0 — System Overview")
    st.caption("Real-time detection, ByteTrack MOT, multi-line analytics, async RQ jobs & ONNX optimization.")

    api_client: VisionTrackAPIClient = settings["api_client"]
    summary = api_client.get_analytics_summary()
    bench = load_json_artifact("outputs/deployment_benchmark.json")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Inference Backend", settings["backend"].upper())
    c2.metric("Active Tracker", "ByteTrack" if "ByteTrack" in settings["tracker_name"] else "SimpleTracker")
    c3.metric("Model Weights", Path(str(getattr(detector, "model_path", "yolo26n"))).name)
    c4.metric("API Status", "Online" if settings["health"] else "Standalone")

    st.divider()
    st.subheader("Historical Backend Telemetry")
    if summary:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Jobs", summary["total_jobs"])
        m2.metric("Completed Jobs", summary["completed_jobs"])
        m3.metric("Total Vehicles Counted", summary["total_vehicles"])
        m4.metric("Mean Processing FPS", f"{summary['avg_fps']:.2f}")
    else:
        st.info(
            "FastAPI backend is not reachable at "
            f"`{get_api_base_url()}`. Start services with `docker compose up --build` "
            "or run local inference inside **Video Monitoring**."
        )

    if bench and "benchmark" in bench:
        st.divider()
        st.subheader("ONNX Optimization Snapshot (CPU)")
        b = bench["benchmark"]
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("PyTorch Mean", f"{b['pytorch']['mean_ms']:.1f} ms")
        b2.metric("ONNX Mean", f"{b['onnx']['mean_ms']:.1f} ms")
        b3.metric("CPU Speedup", f"{b['speedup_factor']}x")
        b4.metric("Parity Mean IoU", f"{bench['parity']['mean_iou']:.4f}")


# ---------------------------------------------------------------------------
# Section 2: Video Monitoring
# ---------------------------------------------------------------------------
def render_video_monitoring(settings: dict[str, Any], detector: Any) -> None:
    st.header("🎥 Video & Image Monitoring")
    tab_async, tab_video, tab_image, tab_demo = st.tabs(
        ["🚀 Async Worker Queue", "🎞️ Local Video Studio", "📸 Image Detection", "⚡ Synthetic Demo"]
    )

    api_client: VisionTrackAPIClient = settings["api_client"]

    # --- Async Backend Queue Tab ---
    with tab_async:
        st.caption("Submits video processing jobs to FastAPI + Redis/RQ + PostgreSQL.")
        up = st.file_uploader("Upload Video for Async Job", type=["mp4", "avi", "mov", "mkv"], key="async_vid")
        async_max = st.slider("Max Frames (0 = All)", 0, 500, 120, step=20, key="async_max")
        col_sub, col_ref = st.columns([2, 1])

        if up is not None and col_sub.button("Submit Async Job", type="primary"):
            try:
                job = api_client.submit_video_job(
                    file_bytes=up.getvalue(),
                    filename=up.name,
                    tripwire_ratio=settings["tripwire_ratio"],
                    conf_threshold=settings["conf"],
                    max_frames=None if async_max == 0 else async_max,
                )
                st.session_state["active_job_id"] = job["job_id"]
                st.success(f"Queued Job `{job['job_id']}` (status: `{job['status']}`).")
            except Exception as exc:
                st.error(f"Could not submit job: {exc}")

        active_id = st.session_state.get("active_job_id")
        if active_id:
            if col_ref.button("Refresh Job Status"):
                st.rerun()
            status_data = api_client.get_job_status(active_id)
            if status_data:
                st.write(f"**Job ID**: `{active_id}` | **Status**: `{status_data['status']}`")
                st.progress(float(status_data.get("progress", 0.0)))
                if status_data["status"] in {"queued", "processing"}:
                    if st.button("Cancel Job"):
                        api_client.cancel_job(active_id)
                        st.rerun()
                elif status_data["status"] == "completed":
                    res = api_client.get_job_results(active_id)
                    if res:
                        st.session_state["latest_run"] = {
                            "frames_processed": res["frames_processed"],
                            "avg_fps": res["avg_fps"],
                            "counts": {
                                "total": res["total_count"],
                                "incoming": res["incoming_count"],
                                "outgoing": res["outgoing_count"],
                                "details": res["class_counts"],
                            },
                            "analytics": res.get("analytics_summary") or {},
                            "output_path": res.get("output_path"),
                        }
                        st.success("Async job complete! Open **Traffic Analytics** tab for full breakdown.")
                        if res.get("output_path") and Path(res["output_path"]).exists():
                            st.video(res["output_path"])

    # --- Local Video Tracking Studio ---
    with tab_video:
        uploaded_video = st.file_uploader("Upload Traffic Video", type=["mp4", "avi", "mov"], key="vid_uploader")
        max_frames = st.slider("Max Frames to Process (0 = All)", 0, 300, 60, step=10)
        use_yaml = st.checkbox("Use Multi-Line YAML Gates (configs/counting_config.yaml)", value=False)
        if uploaded_video is not None:
            suffix = Path(uploaded_video.name).suffix or ".mp4"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
                tmp_in.write(uploaded_video.read())
                tmp_in_path = tmp_in.name
            tmp_out_path = tempfile.mktemp(suffix=".mp4")

            if st.button("🚀 Run Local Video Pipeline", type="primary"):
                metrics = _run_local_video_pipeline(
                    detector=detector,
                    video_path=tmp_in_path,
                    out_path=tmp_out_path,
                    conf=settings["conf"],
                    tripwire_ratio=settings["tripwire_ratio"],
                    tracker_name=settings["tracker_name"],
                    max_frames=None if max_frames == 0 else max_frames,
                    use_yaml_gates=use_yaml,
                )
                st.success("✅ Video processing complete!")
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Counted", metrics["counts"]["total"])
                k2.metric("Incoming", metrics["counts"]["incoming"])
                k3.metric("Outgoing", metrics["counts"]["outgoing"])
                k4.metric("Average FPS", f"{metrics['avg_fps']:.1f}")
                if Path(tmp_out_path).exists():
                    with open(tmp_out_path, "rb") as f:
                        st.download_button(
                            "📥 Download Annotated Video (.mp4)",
                            data=f.read(),
                            file_name="visiontrack_annotated.mp4",
                            mime="video/mp4",
                            use_container_width=True,
                        )
                    st.video(tmp_out_path)

    # --- Image Detection Studio (v1 preserved) ---
    with tab_image:
        uploaded = st.file_uploader("Upload Traffic Image", type=["jpg", "jpeg", "png"], key="img_uploader")
        if uploaded is not None:
            img = cv2.imdecode(np.frombuffer(uploaded.read(), np.uint8), cv2.IMREAD_COLOR)
        else:
            sample_path = Path("data/samples/bus.jpg")
            img = cv2.imread(str(sample_path)) if sample_path.exists() else None
        if img is not None:
            res = detector.predict(img, imgsz=640, conf_threshold=settings["conf"], return_annotated=True)
            m1, m2, m3 = st.columns(3)
            m1.metric("Objects Detected", len(res.detections))
            m2.metric("Inference Latency", f"{res.inference_time_ms:.1f} ms")
            m3.metric("Throughput", f"{1000.0 / max(res.inference_time_ms, 1e-4):.1f} FPS")
            c_l, c_r = st.columns(2)
            c_l.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Input", use_container_width=True)
            if res.annotated_image is not None:
                c_r.image(cv2.cvtColor(res.annotated_image, cv2.COLOR_BGR2RGB), caption="Detections", use_container_width=True)

    # --- Synthetic Demo (v1 preserved) ---
    with tab_demo:
        if st.button("▶️ Generate & Run Synthetic Traffic Simulation", type="primary"):
            demo_dir = Path("outputs/demo")
            demo_dir.mkdir(parents=True, exist_ok=True)
            demo_in = demo_dir / "dashboard_demo_input.mp4"
            demo_out = demo_dir / "dashboard_demo_output.mp4"

            w, h, fps = 640, 360, 20.0
            writer = cv2.VideoWriter(str(demo_in), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            for frame_idx in range(60):
                frame = np.full((h, w, 3), 42, dtype=np.uint8)
                v1_y = int(80 + frame_idx * 3.5)
                cv2.rectangle(frame, (180, v1_y), (260, v1_y + 45), (0, 165, 255), -1)
                v2_y = int(270 - frame_idx * 3.5)
                cv2.rectangle(frame, (380, v2_y), (480, v2_y + 60), (220, 200, 0), -1)
                writer.write(frame)
            writer.release()

            metrics = _run_local_video_pipeline(
                detector=detector,
                video_path=str(demo_in),
                out_path=str(demo_out),
                conf=settings["conf"],
                tripwire_ratio=settings["tripwire_ratio"],
                tracker_name=settings["tracker_name"],
                max_frames=60,
            )
            st.success(f"Simulation finished: {metrics['counts']['total']} vehicles counted.")
            if demo_out.exists():
                st.video(str(demo_out))


# ---------------------------------------------------------------------------
# Section 3: Traffic Analytics
# ---------------------------------------------------------------------------
def render_traffic_analytics() -> None:
    st.header("📊 Traffic Analytics & Density Heatmaps")
    run = st.session_state.get("latest_run")
    if not run:
        st.info("No video analytics in current session yet. Run a local or async video job in **Video Monitoring** first.")
        return

    counts = run.get("counts", {})
    analytics = run.get("analytics", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Frames Processed", run.get("frames_processed", 0))
    k2.metric("Total Crossings", counts.get("total", 0))
    k3.metric("Incoming / Outgoing", f"{counts.get('incoming', 0)} / {counts.get('outgoing', 0)}")
    k4.metric("Avg FPS", f"{run.get('avg_fps', 0.0):.2f}")

    # Multi-line breakdown
    by_line = analytics.get("by_line", {})
    if by_line:
        st.subheader("Counting Lines Breakdown")
        rows = [
            {"Gate": name, "Incoming": v["incoming"], "Outgoing": v["outgoing"], "Total": v["total"]}
            for name, v in by_line.items()
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    # Density Heatmap & Congestion
    density = analytics.get("density", {})
    st.subheader("Spatial Traffic Density")
    d_col1, d_col2 = st.columns([2, 1])
    heatmap_path = analytics.get("heatmap_path")
    if heatmap_path and Path(heatmap_path).exists():
        d_col1.image(heatmap_path, caption="Spatial Occupancy Heatmap", use_container_width=True)
    if density:
        d_col2.metric("Congestion Level", str(density.get("congestion_level", "low")).upper())
        d_col2.metric("Peak Active Tracks", density.get("max_active_tracks", 0))
        d_col2.metric("Avg Active Tracks", density.get("avg_active_tracks", 0.0))
        d_col2.metric("Peak Pixel Density", density.get("peak_density", 0.0))

    # Time-Window Statistics
    windows = (analytics.get("time_windows") or {}).get("windows", [])
    if windows:
        st.subheader("Time-Window Flow Rate (Vehicles / Min)")
        df_w = pd.DataFrame(windows)
        st.bar_chart(df_w.set_index("window_start_sec")[["incoming", "outgoing", "flow_rate_per_min"]])

    # Structured Events
    ev_data = analytics.get("events", {})
    recent_events = ev_data.get("recent_events", [])
    st.subheader("Structured Traffic Events")
    if recent_events:
        st.dataframe(pd.DataFrame(recent_events), use_container_width=True)
        st.download_button(
            "📥 Export Events CSV",
            data=events_to_csv_bytes(recent_events),
            file_name="visiontrack_events.csv",
            mime="text/csv",
        )
    else:
        st.caption("No crossing or congestion events emitted in this run.")


# ---------------------------------------------------------------------------
# Section 4: Historical Reports
# ---------------------------------------------------------------------------
def render_historical_reports(settings: dict[str, Any]) -> None:
    st.header("🗂️ Historical Traffic Reports")
    api_client: VisionTrackAPIClient = settings["api_client"]

    limit = st.slider("Recent Completed Jobs", 5, 100, 20, step=5)
    trends = api_client.get_analytics_trends(limit=limit)

    if not trends:
        st.warning("No completed historical jobs returned from backend `/analytics/trends`.")
        return

    df = pd.DataFrame(trends)
    st.dataframe(df, use_container_width=True)

    if {"filename", "incoming_count", "outgoing_count"}.issubset(df.columns):
        st.subheader("Directional Volume by Completed Job")
        st.bar_chart(df.set_index("filename")[["incoming_count", "outgoing_count"]])

    st.download_button(
        label="📥 Export Historical Report (.csv)",
        data=trends_to_csv_bytes(trends),
        file_name="visiontrack_historical_report.csv",
        mime="text/csv",
        type="primary",
    )


# ---------------------------------------------------------------------------
# Section 5: Model Performance
# ---------------------------------------------------------------------------
def render_model_performance(settings: dict[str, Any]) -> None:
    st.header("⚡ Model Optimization & Evaluation Performance")

    bench = load_json_artifact("outputs/deployment_benchmark.json")
    if bench and "benchmark" in bench:
        b = bench["benchmark"]
        p = bench["parity"]
        st.subheader("PyTorch vs ONNX Runtime Benchmark")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("PyTorch Mean / P95", f"{b['pytorch']['mean_ms']} / {b['pytorch']['p95_ms']} ms")
        c2.metric("ONNX Mean / P95", f"{b['onnx']['mean_ms']} / {b['onnx']['p95_ms']} ms")
        c3.metric("Speedup Factor", f"{b['speedup_factor']}x")
        c4.metric("ONNX / PT Size", f"{b['onnx']['model_size_mb']} / {b['pytorch']['model_size_mb']} MB")

        df_comp = pd.DataFrame(
            [
                {"Backend": "PyTorch", "Mean Latency (ms)": b["pytorch"]["mean_ms"], "P95 Latency (ms)": b["pytorch"]["p95_ms"], "FPS": b["pytorch"]["fps"]},
                {"Backend": "ONNX Runtime", "Mean Latency (ms)": b["onnx"]["mean_ms"], "P95 Latency (ms)": b["onnx"]["p95_ms"], "FPS": b["onnx"]["fps"]},
            ]
        ).set_index("Backend")
        st.bar_chart(df_comp[["Mean Latency (ms)", "P95 Latency (ms)"]])
        st.json({"parity_validation": p, "providers": b.get("providers", [])})
    else:
        st.info("No `outputs/deployment_benchmark.json` artifact found yet.")

    st.divider()
    st.subheader("Custom 5-Class KITTI Model Evaluation")
    kitti_eval = load_json_artifact("outputs/kitti_eval_comparison.json")
    if kitti_eval:
        st.json(kitti_eval)
    else:
        st.warning(
            "Custom KITTI evaluation report (`outputs/kitti_eval_comparison.json`) is not present yet. "
            "Run `notebooks/kitti_traffic_training_colab.ipynb` on Google Colab GPU to generate custom weights and evaluation metrics."
        )


def main() -> None:
    settings = setup_sidebar()
    detector = get_cached_detector(settings["backend"])
    section = settings["section"]

    if section == "Overview":
        render_overview(settings, detector)
    elif section == "Video Monitoring":
        render_video_monitoring(settings, detector)
    elif section == "Traffic Analytics":
        render_traffic_analytics()
    elif section == "Historical Reports":
        render_historical_reports(settings)
    elif section == "Model Performance":
        render_model_performance(settings)


if __name__ == "__main__":
    main()

import { useEffect, useRef, useState } from "react";
import {
  Camera,
  CheckCircle2,
  Download,
  Film,
  Loader2,
  Play,
  SlidersHorizontal,
  Square,
  UploadCloud,
  XCircle,
} from "lucide-react";
import { api, wsJobUrl } from "../api";

export default function VideoMonitoringPage({ onJobCompleted, onOpenAnalytics }) {
  const [subTab, setSubTab] = useState("video");

  // Async video state
  const [videoFile, setVideoFile] = useState(null);
  const [tripwireRatio, setTripwireRatio] = useState(0.55);
  const [confThreshold, setConfThreshold] = useState(0.25);
  const [maxFrames, setMaxFrames] = useState(120);
  const [submitting, setSubmitting] = useState(false);
  const [jobState, setJobState] = useState(null);
  const [jobResult, setJobResult] = useState(null);
  const [videoError, setVideoError] = useState("");
  const wsRef = useRef(null);

  // Instant image detection state
  const [imgPreviewUrl, setImgPreviewUrl] = useState("");
  const [imgResult, setImgResult] = useState(null);
  const [imgLoading, setImgLoading] = useState(false);
  const [imgError, setImgError] = useState("");

  useEffect(() => {
    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, []);

  const connectJobStream = (jobId) => {
    if (wsRef.current) wsRef.current.close();

    const finishWithResults = async () => {
      try {
        const res = await api.getJobResults(jobId);
        setJobResult(res);
        onJobCompleted?.(res);
      } catch (err) {
        setVideoError(err.message);
      }
    };

    try {
      const ws = new WebSocket(wsJobUrl(jobId));
      wsRef.current = ws;

      ws.onmessage = async (event) => {
        const msg = JSON.parse(event.data);
        if (msg.error) {
          setVideoError(msg.error);
          return;
        }
        setJobState((prev) => ({ ...(prev || {}), ...msg, job_id: jobId }));
        if (msg.status === "completed") {
          ws.close();
          await finishWithResults();
        } else if (msg.status === "failed" || msg.status === "cancelled") {
          ws.close();
          if (msg.error) setVideoError(msg.error);
        }
      };

      ws.onerror = () => {
        // Silent fallback polling every 1.5s if WS proxy is unavailable
        const timer = setInterval(async () => {
          try {
            const latest = await api.getJobStatus(jobId);
            setJobState(latest);
            if (latest.status === "completed") {
              clearInterval(timer);
              await finishWithResults();
            } else if (["failed", "cancelled"].includes(latest.status)) {
              clearInterval(timer);
            }
          } catch {
            clearInterval(timer);
          }
        }, 1500);
      };
    } catch {
      // ignore constructor errors
    }
  };

  const handleSubmitVideo = async () => {
    if (!videoFile) return;
    setSubmitting(true);
    setVideoError("");
    setJobResult(null);
    try {
      const queued = await api.submitVideoJob({
        file: videoFile,
        tripwireRatio,
        confThreshold,
        maxFrames,
      });
      setJobState(queued);
      connectJobStream(queued.job_id);
    } catch (err) {
      setVideoError(err.message || "Failed to submit async video job.");
    } finally {
      setSubmitting(false);
    }
  };

  const handleCancel = async () => {
    if (!jobState?.job_id) return;
    try {
      const updated = await api.cancelJob(jobState.job_id);
      setJobState(updated);
    } catch (err) {
      setVideoError(err.message);
    }
  };

  const runImageDetection = async (fileOrBlob, name = "image.jpg") => {
    setImgLoading(true);
    setImgError("");
    try {
      const file = fileOrBlob instanceof File ? fileOrBlob : new File([fileOrBlob], name, { type: "image/jpeg" });
      setImgPreviewUrl(URL.createObjectURL(file));
      const data = await api.detectImage({ file, confThreshold });
      setImgResult(data);
    } catch (err) {
      setImgError(err.message || "Image inference failed.");
    } finally {
      setImgLoading(false);
    }
  };

  const handleSampleDetect = async () => {
    setImgLoading(true);
    setImgError("");
    try {
      const blob = await api.fetchSampleBusBlob();
      await runImageDetection(blob, "bus.jpg");
    } catch (err) {
      setImgError(err.message);
      setImgLoading(false);
    }
  };

  const pct = Math.round(Number(jobState?.progress || 0) * 100);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-white">
            Video & Image Monitoring
          </h2>
          <p className="text-sm text-slate-400 mt-0.5">
            Queue asynchronous video jobs with live WebSocket telemetry or inspect single frames.
          </p>
        </div>

        <div className="inline-flex rounded-xl bg-slate-900 border border-slate-800 p-1">
          <button
            onClick={() => setSubTab("video")}
            className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-medium transition ${
              subTab === "video"
                ? "bg-cyan-500 text-slate-950 font-semibold"
                : "text-slate-400 hover:text-white"
            }`}
          >
            <Film className="w-3.5 h-3.5" /> Async Video Pipeline
          </button>
          <button
            onClick={() => setSubTab("image")}
            className={`inline-flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-medium transition ${
              subTab === "image"
                ? "bg-cyan-500 text-slate-950 font-semibold"
                : "text-slate-400 hover:text-white"
            }`}
          >
            <Camera className="w-3.5 h-3.5" /> Image Detection Lab
          </button>
        </div>
      </div>

      {/* Controls Bar */}
      <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-4 grid grid-cols-1 md:grid-cols-3 gap-5">
        <div>
          <div className="flex justify-between text-xs mb-1.5">
            <span className="text-slate-400 flex items-center gap-1.5">
              <SlidersHorizontal className="w-3.5 h-3.5 text-cyan-400" /> Confidence
            </span>
            <span className="font-mono text-cyan-300">{confThreshold.toFixed(2)}</span>
          </div>
          <input
            type="range"
            min="0.1"
            max="0.9"
            step="0.05"
            value={confThreshold}
            onChange={(e) => setConfThreshold(parseFloat(e.target.value))}
            className="w-full accent-cyan-400"
          />
        </div>

        {subTab === "video" && (
          <>
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-400">Tripwire Y Ratio</span>
                <span className="font-mono text-cyan-300">{Math.round(tripwireRatio * 100)}%</span>
              </div>
              <input
                type="range"
                min="0.2"
                max="0.8"
                step="0.05"
                value={tripwireRatio}
                onChange={(e) => setTripwireRatio(parseFloat(e.target.value))}
                className="w-full accent-cyan-400"
              />
            </div>
            <div>
              <div className="flex justify-between text-xs mb-1.5">
                <span className="text-slate-400">Max Frames (0 = Full)</span>
                <span className="font-mono text-cyan-300">{maxFrames}</span>
              </div>
              <input
                type="range"
                min="0"
                max="500"
                step="20"
                value={maxFrames}
                onChange={(e) => setMaxFrames(parseInt(e.target.value, 10))}
                className="w-full accent-cyan-400"
              />
            </div>
          </>
        )}
      </div>

      {subTab === "video" ? (
        <div className="space-y-5">
          {/* Upload Box */}
          <div className="rounded-2xl border-2 border-dashed border-slate-700/80 bg-slate-900/40 p-6 flex flex-col sm:flex-row items-center justify-between gap-4">
            <label className="flex items-center gap-4 cursor-pointer flex-1">
              <div className="h-12 w-12 rounded-2xl bg-cyan-500/10 border border-cyan-500/30 flex items-center justify-center text-cyan-400 shrink-0">
                <UploadCloud className="w-6 h-6" />
              </div>
              <div>
                <div className="text-sm font-semibold text-white">
                  {videoFile ? videoFile.name : "Select surveillance video (.mp4, .avi, .mov, .mkv)"}
                </div>
                <div className="text-xs text-slate-400 mt-0.5">
                  Processed asynchronously by independent RQ worker via Redis & PostgreSQL
                </div>
              </div>
              <input
                type="file"
                accept=".mp4,.avi,.mov,.mkv"
                className="hidden"
                onChange={(e) => setVideoFile(e.target.files?.[0] || null)}
              />
            </label>

            <button
              onClick={handleSubmitVideo}
              disabled={!videoFile || submitting}
              className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-cyan-500 hover:bg-cyan-400 disabled:opacity-40 text-slate-950 font-semibold text-xs transition shrink-0"
            >
              {submitting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              Queue Video Job
            </button>
          </div>

          {videoError && (
            <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-3.5 text-xs text-rose-300 flex items-center gap-2">
              <XCircle className="w-4 h-4 shrink-0" />
              <span>{videoError}</span>
            </div>
          )}

          {/* Live WebSocket Progress Card */}
          {jobState && (
            <div className="rounded-2xl bg-slate-900/70 border border-slate-800 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="space-y-0.5">
                  <div className="text-xs font-mono text-slate-400">
                    JOB ID: <span className="text-slate-200">{jobState.job_id}</span>
                  </div>
                  <div className="flex items-center gap-2 text-sm font-semibold text-white">
                    <span>Status:</span>
                    <span className="font-mono uppercase text-cyan-400">{jobState.status}</span>
                    {jobState.fps && (
                      <span className="text-xs font-mono text-slate-400 ml-2">
                        · {jobState.fps} FPS · Frame {jobState.frame_idx || 0}
                      </span>
                    )}
                  </div>
                </div>

                {["queued", "processing"].includes(jobState.status) && (
                  <button
                    onClick={handleCancel}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 text-rose-300 border border-rose-500/30 text-xs font-medium"
                  >
                    <Square className="w-3.5 h-3.5" /> Cancel Job
                  </button>
                )}
              </div>

              <div className="w-full h-2.5 rounded-full bg-slate-950 overflow-hidden border border-slate-800">
                <div
                  className="h-full bg-gradient-to-r from-cyan-400 to-blue-500 transition-all duration-300"
                  style={{ width: `${jobState.status === "completed" ? 100 : pct}%` }}
                />
              </div>
            </div>
          )}

          {/* Completed Stream Playback & Download */}
          {jobResult && (
            <div className="rounded-2xl bg-slate-900/70 border border-slate-800 p-5 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                  Annotated Output Playback ({jobResult.frames_processed} frames · {Number(jobResult.avg_fps).toFixed(1)} FPS)
                </h3>
                <div className="flex items-center gap-2">
                  <a
                    href={api.mediaVideoUrl(jobResult.job_id)}
                    download
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700"
                  >
                    <Download className="w-3.5 h-3.5" /> Download MP4
                  </a>
                  <button
                    onClick={() => onOpenAnalytics?.(jobResult)}
                    className="px-3 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-semibold"
                  >
                    Open Full Analytics →
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-xl bg-slate-950 border border-slate-800 p-3 text-center">
                  <div className="text-[11px] font-mono text-slate-400">TOTAL COUNTED</div>
                  <div className="text-2xl font-bold font-mono text-white mt-1">{jobResult.total_count}</div>
                </div>
                <div className="rounded-xl bg-slate-950 border border-slate-800 p-3 text-center">
                  <div className="text-[11px] font-mono text-slate-400">INCOMING</div>
                  <div className="text-2xl font-bold font-mono text-cyan-400 mt-1">{jobResult.incoming_count}</div>
                </div>
                <div className="rounded-xl bg-slate-950 border border-slate-800 p-3 text-center">
                  <div className="text-[11px] font-mono text-slate-400">OUTGOING</div>
                  <div className="text-2xl font-bold font-mono text-violet-400 mt-1">{jobResult.outgoing_count}</div>
                </div>
              </div>

              <div className="rounded-xl overflow-hidden border border-slate-800 bg-black">
                <img
                  src={api.mediaStreamUrl(jobResult.job_id)}
                  alt="Annotated traffic tracking stream"
                  className="w-full max-h-[460px] object-contain mx-auto"
                />
              </div>
            </div>
          )}
        </div>
      ) : (
        /* Instant Image Detection Lab */
        <div className="space-y-5">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 flex flex-wrap items-center justify-between gap-4">
            <label className="inline-flex items-center gap-3 cursor-pointer">
              <span className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-medium text-white">
                Choose Image (.jpg / .png)
              </span>
              <input
                type="file"
                accept=".jpg,.jpeg,.png"
                className="hidden"
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) runImageDetection(f);
                }}
              />
            </label>

            <button
              onClick={handleSampleDetect}
              disabled={imgLoading}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 disabled:opacity-40 text-slate-950 text-xs font-semibold"
            >
              {imgLoading ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4" />}
              Run on Sample (bus.jpg)
            </button>
          </div>

          {imgError && (
            <div className="rounded-xl bg-rose-500/10 border border-rose-500/30 p-3.5 text-xs text-rose-300">
              {imgError}
            </div>
          )}

          {imgResult && (
            <div className="space-y-4">
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-4">
                  <div className="text-xs font-mono text-slate-400 mb-2">RAW INPUT</div>
                  <img src={imgPreviewUrl} alt="Original" className="w-full rounded-xl object-contain max-h-80" />
                </div>
                <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-4">
                  <div className="text-xs font-mono text-cyan-300 mb-2">
                    YOLO PREDICTIONS ({imgResult.total_detections} objects · {imgResult.inference_time_ms} ms)
                  </div>
                  {imgResult.annotated_image_b64 && (
                    <img
                      src={`data:image/jpeg;base64,${imgResult.annotated_image_b64}`}
                      alt="Detected"
                      className="w-full rounded-xl object-contain max-h-80"
                    />
                  )}
                </div>
              </div>

              <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-4 overflow-x-auto">
                <table className="w-full text-left text-xs font-mono">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400">
                      <th className="py-2 pr-4">Class</th>
                      <th className="py-2 pr-4">Confidence</th>
                      <th className="py-2">Bounding Box [xmin, ymin, xmax, ymax]</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60">
                    {imgResult.detections.map((d, i) => (
                      <tr key={i}>
                        <td className="py-2 pr-4 text-cyan-300 capitalize">{d.class_name}</td>
                        <td className="py-2 pr-4 text-slate-200">{(d.confidence * 100).toFixed(1)}%</td>
                        <td className="py-2 text-slate-400">
                          [{Math.round(d.box.xmin)}, {Math.round(d.box.ymin)}, {Math.round(d.box.xmax)}, {Math.round(d.box.ymax)}]
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

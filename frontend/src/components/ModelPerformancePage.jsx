import { AlertTriangle, CheckCircle2, Cpu } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export default function ModelPerformancePage({ benchmarks }) {
  const dep = benchmarks?.deployment_benchmark?.benchmark;
  const parity = benchmarks?.deployment_benchmark?.parity;
  const kittiEval = benchmarks?.kitti_eval_comparison;
  const kittiDeploy = benchmarks?.kitti_deployment_benchmark;

  const latencyData = dep
    ? [
        {
          name: "PyTorch (yolo26n.pt)",
          mean_ms: dep.pytorch.mean_ms,
          p95_ms: dep.pytorch.p95_ms,
          fps: dep.pytorch.fps,
        },
        {
          name: "ONNX Runtime (yolo26n.onnx)",
          mean_ms: dep.onnx.mean_ms,
          p95_ms: dep.onnx.p95_ms,
          fps: dep.onnx.fps,
        },
      ]
    : [];

  const perClassData = kittiEval?.per_class_comparison
    ? Object.entries(kittiEval.per_class_comparison).map(([cls, vals]) => ({
        className: cls.toUpperCase(),
        baseline: Number((vals.baseline_ap50 * 100).toFixed(1)),
        finetuned: Number((vals.finetuned_ap50 * 100).toFixed(1)),
      }))
    : [];

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold tracking-tight text-white">
          Model Optimization & Evaluation
        </h2>
        <p className="text-sm text-slate-400 mt-0.5">
          Real PyTorch vs ONNX Runtime latency benchmarks, numerical parity, and custom KITTI metrics.
        </p>
      </div>

      {/* Custom KITTI Training Evaluation Card */}
      <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-5 space-y-5">
        <div className="flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold text-white">
              Custom 5-Class KITTI Fine-Tuned vs Pretrained Comparison (749 Test Images)
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              50 epochs · Tesla T4 GPU · <code>models/best.pt</code> (5.17 MB)
            </p>
          </div>
          {kittiEval ? (
            <span className="inline-flex items-center gap-1.5 text-xs font-mono text-emerald-400">
              <CheckCircle2 className="w-4 h-4" /> Verified
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 text-xs font-mono text-amber-300">
              <AlertTriangle className="w-4 h-4" /> Pending Kaggle/Colab Run
            </span>
          )}
        </div>

        {kittiEval ? (
          <>
            <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="rounded-xl bg-slate-950 border border-slate-800 p-4">
                <div className="text-xs font-mono text-slate-400">mAP@50</div>
                <div className="text-2xl font-bold font-mono text-cyan-400 mt-1">
                  {(kittiEval.finetuned.map50 * 100).toFixed(2)}%
                </div>
                <div className="text-xs font-mono text-emerald-400 mt-1">
                  +{(kittiEval.deltas.map50_delta * 100).toFixed(2)}% vs baseline
                </div>
              </div>
              <div className="rounded-xl bg-slate-950 border border-slate-800 p-4">
                <div className="text-xs font-mono text-slate-400">mAP@50:95</div>
                <div className="text-2xl font-bold font-mono text-white mt-1">
                  {(kittiEval.finetuned.map50_95 * 100).toFixed(2)}%
                </div>
                <div className="text-xs font-mono text-emerald-400 mt-1">
                  +{(kittiEval.deltas.map50_95_delta * 100).toFixed(2)}% vs baseline
                </div>
              </div>
              <div className="rounded-xl bg-slate-950 border border-slate-800 p-4">
                <div className="text-xs font-mono text-slate-400">Precision</div>
                <div className="text-2xl font-bold font-mono text-white mt-1">
                  {(kittiEval.finetuned.precision * 100).toFixed(2)}%
                </div>
                <div className="text-xs font-mono text-emerald-400 mt-1">
                  +{(kittiEval.deltas.precision_delta * 100).toFixed(2)}% vs baseline
                </div>
              </div>
              <div className="rounded-xl bg-slate-950 border border-slate-800 p-4">
                <div className="text-xs font-mono text-slate-400">Recall</div>
                <div className="text-2xl font-bold font-mono text-white mt-1">
                  {(kittiEval.finetuned.recall * 100).toFixed(2)}%
                </div>
                <div className="text-xs font-mono text-emerald-400 mt-1">
                  +{(kittiEval.deltas.recall_delta * 100).toFixed(2)}% vs baseline
                </div>
              </div>
            </div>

            {perClassData.length > 0 && (
              <div className="h-64 pt-2">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={perClassData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="className" stroke="#94a3b8" fontSize={12} />
                    <YAxis stroke="#94a3b8" fontSize={12} unit="%" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "#0f172a",
                        borderColor: "#334155",
                        borderRadius: "12px",
                      }}
                    />
                    <Legend />
                    <Bar dataKey="baseline" name="Pretrained Baseline AP@50 (%)" fill="#64748b" radius={[6, 6, 0, 0]} />
                    <Bar dataKey="finetuned" name="Fine-Tuned KITTI AP@50 (%)" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            )}
          </>
        ) : (
          <p className="text-xs text-slate-400 leading-relaxed">
            Run <code>notebooks/kitti_traffic_training_kaggle.ipynb</code> or{" "}
            <code>notebooks/kitti_traffic_training_colab.ipynb</code> on GPU and place{" "}
            <code>kitti_eval_comparison.json</code> inside <code>outputs/</code> to view custom
            5-class mAP@50, mAP@50:95, precision, recall, and confusion matrix comparisons here.
          </p>
        )}
      </div>

      {/* Custom Model GPU ONNX Benchmark if present */}
      {kittiDeploy?.benchmark_gpu && (
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-5">
          <h3 className="text-sm font-semibold text-white mb-3">
            Custom KITTI ONNX Acceleration (Tesla T4 GPU)
          </h3>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 font-mono">
            <div className="rounded-xl bg-slate-950 border border-slate-800 p-4">
              <div className="text-xs text-slate-400">T4 PyTorch Latency</div>
              <div className="text-2xl font-bold text-slate-200 mt-1">
                {kittiDeploy.benchmark_gpu.pytorch.mean_ms} ms
              </div>
              <div className="text-xs text-slate-400 mt-1">
                {kittiDeploy.benchmark_gpu.pytorch.fps} FPS (P95: {kittiDeploy.benchmark_gpu.pytorch.p95_ms} ms)
              </div>
            </div>
            <div className="rounded-xl bg-slate-950 border border-slate-800 p-4">
              <div className="text-xs text-slate-400">T4 ONNX Runtime</div>
              <div className="text-2xl font-bold text-cyan-400 mt-1">
                {kittiDeploy.benchmark_gpu.onnx.mean_ms} ms
              </div>
              <div className="text-xs text-emerald-400 mt-1">
                {kittiDeploy.benchmark_gpu.onnx.fps} FPS (P95: {kittiDeploy.benchmark_gpu.onnx.p95_ms} ms)
              </div>
            </div>
            <div className="rounded-xl bg-slate-950 border border-slate-800 p-4">
              <div className="text-xs text-slate-400">T4 GPU Speedup & Parity</div>
              <div className="text-2xl font-bold text-emerald-400 mt-1">
                {kittiDeploy.benchmark_gpu.speedup_factor}x
              </div>
              <div className="text-xs text-slate-400 mt-1">
                Mean IoU: {kittiDeploy.parity?.mean_iou} (Match: {(kittiDeploy.parity?.match_rate * 100).toFixed(0)}%)
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Local Laptop CPU Benchmark */}
      {dep && (
        <>
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-4">
              <div className="text-xs text-slate-400 uppercase font-mono">Local CPU Speedup</div>
              <div className="mt-2 text-3xl font-bold text-cyan-400 font-mono">
                {dep.speedup_factor}x
              </div>
              <div className="text-xs text-slate-400 mt-1">
                {dep.pytorch.mean_ms} ms → {dep.onnx.mean_ms} ms
              </div>
            </div>
            <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-4">
              <div className="text-xs text-slate-400 uppercase font-mono">ONNX Throughput</div>
              <div className="mt-2 text-3xl font-bold text-emerald-400 font-mono">
                {dep.onnx.fps} FPS
              </div>
              <div className="text-xs text-slate-400 mt-1">
                vs {dep.pytorch.fps} FPS PyTorch
              </div>
            </div>
            <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-4">
              <div className="text-xs text-slate-400 uppercase font-mono">Parity Match</div>
              <div className="mt-2 text-3xl font-bold text-white font-mono">
                {parity ? `${(parity.match_rate * 100).toFixed(0)}%` : "—"}
              </div>
              <div className="text-xs text-slate-400 mt-1">
                Mean IoU: {parity?.mean_iou} · Max ΔConf: {parity?.max_conf_diff}
              </div>
            </div>
            <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-4">
              <div className="text-xs text-slate-400 uppercase font-mono">Weights Size</div>
              <div className="mt-2 text-3xl font-bold text-violet-300 font-mono">
                {dep.onnx.model_size_mb} MB
              </div>
              <div className="text-xs text-slate-400 mt-1">
                PyTorch: {dep.pytorch.model_size_mb} MB · {(dep.providers || []).join(", ")}
              </div>
            </div>
          </div>

          <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-5">
            <h3 className="text-sm font-semibold text-white mb-4 flex items-center gap-2">
              <Cpu className="w-4 h-4 text-cyan-400" />
              Local CPU Inference Latency Comparison (Lower Is Better)
            </h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={latencyData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="name" stroke="#94a3b8" fontSize={12} />
                  <YAxis stroke="#94a3b8" fontSize={12} unit=" ms" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "12px",
                    }}
                  />
                  <Legend />
                  <Bar dataKey="mean_ms" name="Mean Latency (ms)" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="p95_ms" name="P95 Latency (ms)" fill="#818cf8" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

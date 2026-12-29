import { ArrowRight, Car, CheckCircle2, Cpu, Gauge, Layers, Zap } from "lucide-react";

const PIPELINE_STAGES = [
  "YOLODetector / ONNX",
  "8-State Kalman Filter",
  "ByteTrack 2-Stage",
  "MultiLineCounter",
  "Density & Events",
  "PostgreSQL + Redis",
];

function StatCard({ title, value, sub, icon: Icon, accent = "cyan" }) {
  const colors = {
    cyan: "from-cyan-500/20 to-cyan-500/5 text-cyan-400 border-cyan-500/20",
    emerald: "from-emerald-500/20 to-emerald-500/5 text-emerald-400 border-emerald-500/20",
    amber: "from-amber-500/20 to-amber-500/5 text-amber-400 border-amber-500/20",
    violet: "from-violet-500/20 to-violet-500/5 text-violet-400 border-violet-500/20",
  };
  return (
    <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-5 hover:border-slate-700/80 transition">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {title}
        </span>
        <div className={`p-2 rounded-xl bg-gradient-to-br border ${colors[accent]}`}>
          <Icon className="w-4 h-4" />
        </div>
      </div>
      <div className="mt-3 text-3xl font-bold tracking-tight text-white font-mono">
        {value}
      </div>
      {sub && <p className="mt-1 text-xs text-slate-400">{sub}</p>}
    </div>
  );
}

export default function OverviewPage({ health, summary, benchmarks, trends, onSelectJob }) {
  const dep = benchmarks?.deployment_benchmark?.benchmark;
  const parity = benchmarks?.deployment_benchmark?.parity;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-white">
            System Overview
          </h2>
          <p className="text-sm text-slate-400 mt-0.5">
            Real-time vehicle telemetry, async RQ processing, and ONNX runtime acceleration.
          </p>
        </div>
        {health && (
          <div className="px-3.5 py-2 rounded-xl bg-slate-900/80 border border-slate-800 text-xs font-mono text-slate-300">
            Uptime: <span className="text-cyan-400">{health.uptime_seconds}s</span>
          </div>
        )}
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <StatCard
          title="Total Jobs"
          value={summary ? summary.total_jobs : "—"}
          sub={summary ? `${summary.completed_jobs} completed · ${summary.failed_jobs} failed` : "Connect backend API"}
          icon={Layers}
          accent="cyan"
        />
        <StatCard
          title="Vehicles Tracked"
          value={summary ? summary.total_vehicles : "—"}
          sub={summary ? `In: ${summary.incoming_vehicles} · Out: ${summary.outgoing_vehicles}` : "Across all jobs"}
          icon={Car}
          accent="emerald"
        />
        <StatCard
          title="Avg Pipeline FPS"
          value={summary ? Number(summary.avg_fps).toFixed(2) : "—"}
          sub="Mean worker throughput"
          icon={Gauge}
          accent="amber"
        />
        <StatCard
          title="ONNX CPU Speedup"
          value={dep ? `${dep.speedup_factor}x` : "—"}
          sub={dep ? `${dep.pytorch.mean_ms} ms → ${dep.onnx.mean_ms} ms` : "Run Phase 5 benchmark"}
          icon={Zap}
          accent="violet"
        />
      </div>

      {/* Architecture Flow Strip */}
      <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-5">
        <div className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">
          Active VisionTrack 2.0 Pipeline Architecture
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {PIPELINE_STAGES.map((stage, i) => (
            <div key={stage} className="flex items-center gap-2">
              <span className="px-3 py-1.5 rounded-lg bg-slate-950 border border-slate-800 text-xs font-mono text-cyan-300">
                {stage}
              </span>
              {i < PIPELINE_STAGES.length - 1 && (
                <ArrowRight className="w-3.5 h-3.5 text-slate-600" />
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Two-Column Summary: ONNX Parity + Recent Completed Jobs */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <Cpu className="w-4 h-4 text-cyan-400" />
              Runtime Optimization
            </h3>
            {parity?.passed && (
              <span className="inline-flex items-center gap-1 text-xs font-mono text-emerald-400">
                <CheckCircle2 className="w-3.5 h-3.5" /> Parity OK
              </span>
            )}
          </div>
          {dep ? (
            <div className="space-y-2 text-xs font-mono">
              <div className="flex justify-between py-1.5 border-b border-slate-800/70">
                <span className="text-slate-400">PyTorch Mean / P95</span>
                <span className="text-slate-200">{dep.pytorch.mean_ms} / {dep.pytorch.p95_ms} ms</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-slate-800/70">
                <span className="text-slate-400">ONNX Mean / P95</span>
                <span className="text-cyan-300">{dep.onnx.mean_ms} / {dep.onnx.p95_ms} ms</span>
              </div>
              <div className="flex justify-between py-1.5 border-b border-slate-800/70">
                <span className="text-slate-400">Parity Mean IoU</span>
                <span className="text-emerald-300">{parity?.mean_iou} ({parity?.matched_count}/{parity?.pt_count})</span>
              </div>
              <div className="flex justify-between py-1.5">
                <span className="text-slate-400">ORT Providers</span>
                <span className="text-slate-300">{(dep.providers || []).join(", ")}</span>
              </div>
            </div>
          ) : (
            <p className="text-xs text-slate-400">
              No deployment benchmark JSON loaded from API yet.
            </p>
          )}
        </div>

        <div className="lg:col-span-2 rounded-2xl bg-slate-900/60 border border-slate-800/80 p-5">
          <h3 className="text-sm font-semibold text-white mb-3">
            Recent Completed Jobs
          </h3>
          {trends.length === 0 ? (
            <p className="text-xs text-slate-400 py-6 text-center">
              No completed video jobs recorded yet. Submit a video in{" "}
              <span className="text-cyan-400 font-medium">Video Monitoring</span>.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 font-mono">
                    <th className="py-2 pr-3">Filename</th>
                    <th className="py-2 pr-3">Total</th>
                    <th className="py-2 pr-3">In / Out</th>
                    <th className="py-2 pr-3">FPS</th>
                    <th className="py-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {trends.slice(0, 5).map((item) => (
                    <tr key={item.job_id} className="hover:bg-slate-800/30">
                      <td className="py-2.5 pr-3 font-medium text-slate-200">{item.filename}</td>
                      <td className="py-2.5 pr-3 font-mono text-cyan-300">{item.total_count}</td>
                      <td className="py-2.5 pr-3 font-mono text-slate-300">
                        {item.incoming_count} / {item.outgoing_count}
                      </td>
                      <td className="py-2.5 pr-3 font-mono text-slate-300">
                        {Number(item.avg_fps).toFixed(1)}
                      </td>
                      <td className="py-2.5 text-right">
                        <button
                          onClick={() => onSelectJob(item.job_id)}
                          className="px-2.5 py-1 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 transition"
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

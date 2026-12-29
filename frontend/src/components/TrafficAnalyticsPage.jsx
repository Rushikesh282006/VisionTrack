import { useEffect, useState } from "react";
import { Download, Flame } from "lucide-react";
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
import { api, downloadCsv } from "../api";

export default function TrafficAnalyticsPage({ trends, selectedJobId, initialResult }) {
  const [activeId, setActiveId] = useState(selectedJobId || trends[0]?.job_id || "");
  const [result, setResult] = useState(initialResult || null);

  useEffect(() => {
    if (selectedJobId) setActiveId(selectedJobId);
  }, [selectedJobId]);

  useEffect(() => {
    if (!activeId) return;
    if (initialResult && initialResult.job_id === activeId) {
      setResult(initialResult);
      return;
    }
    api.getJobResults(activeId).then(setResult).catch(() => {});
  }, [activeId, initialResult]);

  if (!result) {
    return (
      <div className="space-y-4">
        <h2 className="text-2xl font-bold tracking-tight text-white">Traffic Analytics</h2>
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-10 text-center text-sm text-slate-400">
          Select or run a completed video job in <strong>Video Monitoring</strong> to inspect
          multi-line counts, density heatmaps, flow windows, and structured events.
        </div>
      </div>
    );
  }

  const analytics = result.analytics_summary || {};
  const byLine = analytics.by_line || {};
  const density = analytics.density || {};
  const windows = analytics.time_windows?.windows || [];
  const events = analytics.events?.recent_events || [];

  const congestionTone = {
    low: "bg-emerald-500/15 text-emerald-300 border-emerald-500/30",
    medium: "bg-amber-500/15 text-amber-300 border-amber-500/30",
    high: "bg-rose-500/15 text-rose-300 border-rose-500/30",
  }[density.congestion_level || "low"];

  const exportEventsCsv = () => {
    downloadCsv(
      `visiontrack_events_${result.job_id.slice(0, 8)}.csv`,
      ["event_type", "timestamp_sec", "frame_idx", "details"],
      events.map((e) => ({ ...e, details: JSON.stringify(e.details || {}) }))
    );
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-white">
            Traffic Analytics & Density Heatmaps
          </h2>
          <p className="text-sm text-slate-400 mt-0.5">
            Job <span className="font-mono text-cyan-300">{result.filename}</span> ({result.frames_processed} frames)
          </p>
        </div>

        {trends.length > 0 && (
          <select
            value={activeId}
            onChange={(e) => setActiveId(e.target.value)}
            className="rounded-xl bg-slate-900 border border-slate-700 px-3 py-2 text-xs font-mono text-slate-200"
          >
            {trends.map((t) => (
              <option key={t.job_id} value={t.job_id}>
                {t.filename} ({t.job_id.slice(0, 8)})
              </option>
            ))}
          </select>
        )}
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-4">
          <div className="text-xs font-mono text-slate-400">TOTAL CROSSINGS</div>
          <div className="text-3xl font-bold font-mono text-white mt-1">{result.total_count}</div>
        </div>
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-4">
          <div className="text-xs font-mono text-slate-400">INCOMING / OUTGOING</div>
          <div className="text-3xl font-bold font-mono text-cyan-400 mt-1">
            {result.incoming_count} / {result.outgoing_count}
          </div>
        </div>
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-4">
          <div className="text-xs font-mono text-slate-400">PEAK ACTIVE TRACKS</div>
          <div className="text-3xl font-bold font-mono text-white mt-1">
            {density.max_active_tracks ?? "—"}
          </div>
        </div>
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-4 flex flex-col justify-between">
          <div className="text-xs font-mono text-slate-400">CONGESTION LEVEL</div>
          <span
            className={`mt-2 w-fit inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-mono uppercase border ${congestionTone}`}
          >
            <Flame className="w-3.5 h-3.5" />
            {density.congestion_level || "low"}
          </span>
        </div>
      </div>

      {/* Density Heatmap + Gate Table */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-5">
          <h3 className="text-sm font-semibold text-white mb-3">Spatial Density Heatmap</h3>
          <div className="rounded-xl overflow-hidden border border-slate-800 bg-slate-950">
            <img
              src={api.mediaHeatmapUrl(result.job_id)}
              alt="Traffic density heatmap"
              className="w-full max-h-72 object-contain mx-auto"
            />
          </div>
        </div>

        <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-5">
          <h3 className="text-sm font-semibold text-white mb-3">Multi-Line Gate Breakdown</h3>
          {Object.keys(byLine).length === 0 ? (
            <p className="text-xs text-slate-400">No per-line counts recorded.</p>
          ) : (
            <table className="w-full text-left text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2">Gate</th>
                  <th className="py-2">Incoming</th>
                  <th className="py-2">Outgoing</th>
                  <th className="py-2">Total</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {Object.entries(byLine).map(([name, val]) => (
                  <tr key={name}>
                    <td className="py-2.5 text-cyan-300">{name}</td>
                    <td className="py-2.5 text-slate-200">{val.incoming}</td>
                    <td className="py-2.5 text-slate-200">{val.outgoing}</td>
                    <td className="py-2.5 font-semibold text-white">{val.total}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      </div>

      {/* Time-Window Flow Chart */}
      {windows.length > 0 && (
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-5">
          <h3 className="text-sm font-semibold text-white mb-4">
            Time-Window Flow Rate (Vehicles / Min)
          </h3>
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={windows}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="window_start_sec" stroke="#94a3b8" fontSize={11} unit="s" />
                <YAxis stroke="#94a3b8" fontSize={11} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    borderRadius: "12px",
                  }}
                />
                <Legend />
                <Bar dataKey="incoming" name="Incoming" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                <Bar dataKey="outgoing" name="Outgoing" fill="#a78bfa" radius={[4, 4, 0, 0]} />
                <Bar dataKey="flow_rate_per_min" name="Flow / Min" fill="#34d399" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      {/* Structured Events */}
      <div className="rounded-2xl bg-slate-900/60 border border-slate-800 p-5">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-sm font-semibold text-white">Structured Traffic Events</h3>
          {events.length > 0 && (
            <button
              onClick={exportEventsCsv}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200 border border-slate-700"
            >
              <Download className="w-3.5 h-3.5" /> Export Events CSV
            </button>
          )}
        </div>
        {events.length === 0 ? (
          <p className="text-xs text-slate-400">No crossing or congestion events emitted.</p>
        ) : (
          <div className="overflow-x-auto max-h-72">
            <table className="w-full text-left text-xs font-mono">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-4">Type</th>
                  <th className="py-2 pr-4">Time (s)</th>
                  <th className="py-2 pr-4">Frame</th>
                  <th className="py-2">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {events.map((ev, i) => (
                  <tr key={i}>
                    <td className="py-2 pr-4 text-cyan-300">{ev.event_type}</td>
                    <td className="py-2 pr-4 text-slate-200">{ev.timestamp_sec}</td>
                    <td className="py-2 pr-4 text-slate-300">{ev.frame_idx}</td>
                    <td className="py-2 text-slate-400">{JSON.stringify(ev.details)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}

import { Download, RefreshCw } from "lucide-react";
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
import { downloadCsv } from "../api";

export default function HistoricalReportsPage({ trends, onRefresh, onSelectJob }) {
  const handleExportCsv = () => {
    const rows = trends.map((t) => ({
      job_id: t.job_id,
      filename: t.filename,
      completed_at: t.completed_at || "",
      total_count: t.total_count,
      incoming_count: t.incoming_count,
      outgoing_count: t.outgoing_count,
      avg_fps: t.avg_fps,
      class_counts: JSON.stringify(t.class_counts || {}),
    }));
    downloadCsv(
      "visiontrack_historical_report.csv",
      [
        "job_id",
        "filename",
        "completed_at",
        "total_count",
        "incoming_count",
        "outgoing_count",
        "avg_fps",
        "class_counts",
      ],
      rows
    );
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-bold tracking-tight text-white">
            Historical Reports
          </h2>
          <p className="text-sm text-slate-400 mt-0.5">
            Persistent PostgreSQL analytics across all completed video jobs.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <button
            onClick={onRefresh}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-slate-900 hover:bg-slate-800 border border-slate-700 text-xs font-medium text-slate-200 transition"
          >
            <RefreshCw className="w-3.5 h-3.5" /> Refresh
          </button>
          <button
            onClick={handleExportCsv}
            disabled={trends.length === 0}
            className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-cyan-500 hover:bg-cyan-400 disabled:opacity-40 text-slate-950 text-xs font-semibold transition"
          >
            <Download className="w-3.5 h-3.5" /> Export CSV
          </button>
        </div>
      </div>

      {trends.length === 0 ? (
        <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-10 text-center text-sm text-slate-400">
          No historical completed jobs found from <code>/analytics/trends</code> yet.
        </div>
      ) : (
        <>
          <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-5">
            <h3 className="text-sm font-semibold text-white mb-4">
              Directional Vehicle Volume Across Recent Jobs
            </h3>
            <div className="h-72">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={[...trends].reverse()}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                  <XAxis dataKey="filename" stroke="#94a3b8" fontSize={11} />
                  <YAxis stroke="#94a3b8" fontSize={11} />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#0f172a",
                      borderColor: "#334155",
                      borderRadius: "12px",
                      fontSize: "12px",
                    }}
                  />
                  <Legend />
                  <Bar dataKey="incoming_count" name="Incoming" fill="#22d3ee" radius={[6, 6, 0, 0]} />
                  <Bar dataKey="outgoing_count" name="Outgoing" fill="#a78bfa" radius={[6, 6, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="rounded-2xl bg-slate-900/60 border border-slate-800/80 p-5 overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 font-mono">
                  <th className="py-2.5 pr-4">Job ID</th>
                  <th className="py-2.5 pr-4">Filename</th>
                  <th className="py-2.5 pr-4">Completed At</th>
                  <th className="py-2.5 pr-4">Total</th>
                  <th className="py-2.5 pr-4">Incoming</th>
                  <th className="py-2.5 pr-4">Outgoing</th>
                  <th className="py-2.5 pr-4">Avg FPS</th>
                  <th className="py-2.5 text-right">Analytics</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60">
                {trends.map((t) => (
                  <tr key={t.job_id} className="hover:bg-slate-800/30">
                    <td className="py-2.5 pr-4 font-mono text-slate-400">{t.job_id.slice(0, 8)}…</td>
                    <td className="py-2.5 pr-4 font-medium text-slate-200">{t.filename}</td>
                    <td className="py-2.5 pr-4 font-mono text-slate-400">
                      {t.completed_at ? new Date(t.completed_at).toLocaleString() : "—"}
                    </td>
                    <td className="py-2.5 pr-4 font-mono text-cyan-300 font-semibold">{t.total_count}</td>
                    <td className="py-2.5 pr-4 font-mono text-slate-300">{t.incoming_count}</td>
                    <td className="py-2.5 pr-4 font-mono text-slate-300">{t.outgoing_count}</td>
                    <td className="py-2.5 pr-4 font-mono text-slate-300">{Number(t.avg_fps).toFixed(2)}</td>
                    <td className="py-2.5 text-right">
                      <button
                        onClick={() => onSelectJob(t.job_id)}
                        className="px-2.5 py-1 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-cyan-300 border border-cyan-500/30 transition"
                      >
                        Open
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

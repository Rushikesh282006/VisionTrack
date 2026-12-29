import {
  Activity,
  BarChart3,
  Cpu,
  History,
  LayoutDashboard,
  Radio,
  Video,
} from "lucide-react";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", icon: LayoutDashboard },
  { id: "monitoring", label: "Video Monitoring", icon: Video },
  { id: "analytics", label: "Traffic Analytics", icon: BarChart3 },
  { id: "history", label: "Historical Reports", icon: History },
  { id: "performance", label: "Model Performance", icon: Cpu },
];

export default function Sidebar({ activeTab, setActiveTab, health }) {
  const isOnline = health?.status === "healthy" || health?.status === "degraded";

  return (
    <aside className="w-64 shrink-0 border-r border-slate-800/80 bg-[#080c17] flex flex-col justify-between min-h-screen">
      <div>
        {/* Brand Header */}
        <div className="px-5 py-6 border-b border-slate-800/80">
          <div className="flex items-center gap-3">
            <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 flex items-center justify-center shadow-lg shadow-cyan-500/20">
              <Radio className="w-5 h-5 text-slate-950" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-white">
                VisionTrack <span className="text-cyan-400">2.0</span>
              </h1>
              <p className="text-[11px] font-mono text-slate-400">
                ITS Control Platform
              </p>
            </div>
          </div>
        </div>

        {/* Navigation */}
        <nav className="p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-sm font-medium transition-all ${
                  active
                    ? "bg-cyan-500/15 text-cyan-300 border border-cyan-500/30 shadow-sm"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50 border border-transparent"
                }`}
              >
                <Icon className={`w-4 h-4 ${active ? "text-cyan-400" : "text-slate-500"}`} />
                {item.label}
              </button>
            );
          })}
        </nav>
      </div>

      {/* Live API & Hardware Status */}
      <div className="p-4 m-3 rounded-xl bg-slate-900/70 border border-slate-800/80 space-y-2.5">
        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-400 flex items-center gap-1.5">
            <Activity className="w-3.5 h-3.5 text-cyan-400" />
            API Status
          </span>
          <span
            className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full font-mono text-[11px] ${
              isOnline
                ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                : "bg-rose-500/15 text-rose-300 border border-rose-500/30"
            }`}
          >
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isOnline ? "bg-emerald-400 animate-pulse" : "bg-rose-400"
              }`}
            />
            {isOnline ? "ONLINE" : "OFFLINE"}
          </span>
        </div>

        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-400">Device</span>
          <span className="font-mono text-slate-200 uppercase">
            {health?.device || "—"}
          </span>
        </div>

        <div className="flex items-center justify-between text-xs">
          <span className="text-slate-400">Model Loaded</span>
          <span className="font-mono text-slate-200">
            {health ? (health.model_loaded ? "Yes" : "No") : "—"}
          </span>
        </div>
      </div>
    </aside>
  );
}

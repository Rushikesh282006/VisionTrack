import { Suspense, lazy, useCallback, useEffect, useState } from "react";
import { api } from "./api";
import Sidebar from "./components/Sidebar";

const OverviewPage = lazy(() => import("./components/OverviewPage"));
const VideoMonitoringPage = lazy(() => import("./components/VideoMonitoringPage"));
const TrafficAnalyticsPage = lazy(() => import("./components/TrafficAnalyticsPage"));
const HistoricalReportsPage = lazy(() => import("./components/HistoricalReportsPage"));
const ModelPerformancePage = lazy(() => import("./components/ModelPerformancePage"));

export default function App() {
  const [activeTab, setActiveTab] = useState("overview");
  const [health, setHealth] = useState(null);
  const [summary, setSummary] = useState(null);
  const [trends, setTrends] = useState([]);
  const [benchmarks, setBenchmarks] = useState(null);
  const [selectedJobId, setSelectedJobId] = useState("");
  const [latestResult, setLatestResult] = useState(null);

  const loadDashboardData = useCallback(async () => {
    const [h, s, t, b] = await Promise.allSettled([
      api.getHealth(),
      api.getSummary(),
      api.getTrends(25),
      api.getBenchmarks(),
    ]);
    if (h.status === "fulfilled") setHealth(h.value);
    else setHealth(null);
    if (s.status === "fulfilled") setSummary(s.value);
    if (t.status === "fulfilled") setTrends(t.value?.items || []);
    if (b.status === "fulfilled") setBenchmarks(b.value);
  }, []);

  useEffect(() => {
    loadDashboardData();
  }, [loadDashboardData]);

  const handleInspectJob = (jobId) => {
    setSelectedJobId(jobId);
    setActiveTab("analytics");
  };

  const handleJobCompleted = (res) => {
    setLatestResult(res);
    setSelectedJobId(res.job_id);
    loadDashboardData();
  };

  return (
    <div className="min-h-screen flex bg-[#060911] text-slate-100">
      <Sidebar activeTab={activeTab} setActiveTab={setActiveTab} health={health} />

      <main className="flex-1 p-6 lg:p-8 overflow-y-auto max-w-[1440px] mx-auto w-full">
        <Suspense
          fallback={
            <div className="flex items-center justify-center py-20 text-sm text-slate-400">
              Loading module...
            </div>
          }
        >
          {activeTab === "overview" && (
            <OverviewPage
              health={health}
              summary={summary}
              benchmarks={benchmarks}
              trends={trends}
              onSelectJob={handleInspectJob}
            />
          )}

          {activeTab === "monitoring" && (
            <VideoMonitoringPage
              onJobCompleted={handleJobCompleted}
              onOpenAnalytics={(res) => {
                setLatestResult(res);
                setSelectedJobId(res.job_id);
                setActiveTab("analytics");
              }}
            />
          )}

          {activeTab === "analytics" && (
            <TrafficAnalyticsPage
              trends={trends}
              selectedJobId={selectedJobId}
              initialResult={latestResult}
            />
          )}

          {activeTab === "history" && (
            <HistoricalReportsPage
              trends={trends}
              onRefresh={loadDashboardData}
              onSelectJob={handleInspectJob}
            />
          )}

          {activeTab === "performance" && (
            <ModelPerformancePage benchmarks={benchmarks} />
          )}
        </Suspense>
      </main>
    </div>
  );
}

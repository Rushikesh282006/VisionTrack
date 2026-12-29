export const API_BASE = (import.meta.env.VITE_API_URL || "/api").replace(/\/+$/, "");

export function wsJobUrl(jobId) {
  if (API_BASE.startsWith("http")) {
    return `${API_BASE.replace(/^http/, "ws")}/ws/jobs/${jobId}`;
  }
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}${API_BASE}/ws/jobs/${jobId}`;
}

async function fetchJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      detail = errBody.detail || detail;
    } catch {
      // ignore non-JSON errors
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  getHealth: () => fetchJson("/health"),
  getSummary: () => fetchJson("/analytics/summary"),
  getTrends: (limit = 20) => fetchJson(`/analytics/trends?limit=${limit}`),
  getBenchmarks: () => fetchJson("/analytics/benchmarks"),
  getJobStatus: (jobId) => fetchJson(`/jobs/${jobId}`),
  getJobResults: (jobId) => fetchJson(`/jobs/${jobId}/results`),
  cancelJob: (jobId) => fetchJson(`/jobs/${jobId}`, { method: "DELETE" }),

  async submitVideoJob({ file, tripwireRatio, confThreshold, maxFrames }) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("tripwire_ratio", String(tripwireRatio));
    fd.append("conf_threshold", String(confThreshold));
    if (maxFrames && Number(maxFrames) > 0) {
      fd.append("max_frames", String(maxFrames));
    }
    return fetchJson("/jobs/video", { method: "POST", body: fd });
  },

  async detectImage({ file, confThreshold }) {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("conf_threshold", String(confThreshold));
    fd.append("include_image", "true");
    return fetchJson("/detect/image", { method: "POST", body: fd });
  },

  async fetchSampleBusBlob() {
    const res = await fetch(`${API_BASE}/samples/bus`);
    if (!res.ok) throw new Error("Sample bus.jpg not available");
    return res.blob();
  },

  mediaVideoUrl: (jobId) => `${API_BASE}/jobs/${jobId}/media/video`,
  mediaStreamUrl: (jobId) => `${API_BASE}/jobs/${jobId}/media/stream`,
  mediaHeatmapUrl: (jobId) => `${API_BASE}/jobs/${jobId}/media/heatmap`,
};

export function downloadCsv(filename, headers, rows) {
  const escape = (val) => {
    const str = val === null || val === undefined ? "" : String(val);
    return `"${str.replace(/"/g, '""')}"`;
  };
  const lines = [
    headers.map(escape).join(","),
    ...rows.map((r) => headers.map((h) => escape(r[h])).join(",")),
  ];
  const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

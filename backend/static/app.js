const state = { dashboard: null, videos: [], recentVideos: [], selectedVideo: null };
const byId = (id) => document.getElementById(id);
let cameraStream = null;
let cameraSocket = null;
let cameraCaptureTimer = null;
let cameraFramePending = false;
const cameraCanvas = document.createElement("canvas");
let selectedPreviewUrl = null;

const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
})[char]);
const percent = (value) => Number.isFinite(Number(value)) ? `${(Number(value) * 100).toFixed(1)}%` : "—";

async function api(url, options = {}) {
  const response = await fetch(url, options);
  const type = response.headers.get("content-type") || "";
  const payload = type.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = payload && typeof payload === "object" ? payload.detail : payload;
    throw new Error(detail || `Request failed (${response.status})`);
  }
  return payload;
}

function toast(message, error = false) {
  const node = document.createElement("div");
  node.className = `toast${error ? " error" : ""}`;
  node.textContent = message;
  byId("toast-region").append(node);
  setTimeout(() => node.remove(), 4800);
}

function showView(name) {
  document.querySelectorAll(".view").forEach((view) => view.classList.toggle("active", view.id === `view-${name}`));
  document.querySelectorAll(".nav-link").forEach((link) => link.classList.toggle("active", link.dataset.view === name));
  const labels = {
    overview: "Overview", surveillance: "Video analysis", incidents: "Incidents",
    assistant: "Incident copilot", research: "Dataset & research"
  };
  byId("page-breadcrumb").textContent = labels[name] || "Overview";
  if (name === "incidents") renderIncidentLibrary();
  if (name === "research") renderResearch();
}

function formatTime(value) {
  if (!value) return "Time not recorded";
  return String(value).replace("T", " ").replace(/\.\d+Z?$/, "").replace("Z", "");
}

function renderRecentVideos(items) {
  state.recentVideos = items || [];
  byId("incident-nav-count").textContent = state.recentVideos.length;
  const target = byId("recent-incidents");
  if (!state.recentVideos.length) {
    target.innerHTML = '<div class="empty-state">No saved videos yet. Analyze a video to add one.</div>';
    return;
  }
  target.innerHTML = state.recentVideos.slice(0, 5).map((item, index) => `
    <div class="incident-row" data-video-index="${index}" tabindex="0">
      <span class="incident-symbol">▶</span>
      <span class="incident-main"><strong>${escapeHtml(item.video_name || "Video")}</strong><small>${escapeHtml(item.status || "saved")} · ${escapeHtml(item.event_count ?? 0)} fight events · ${formatTime(item.created_at)}</small></span>
      <span class="incident-prob">${item.prediction === "FIGHT" ? "FIGHT" : "VIDEO"}</span>
    </div>`).join("");
  target.querySelectorAll(".incident-row").forEach((row) => row.addEventListener("click", () => {
    showView("incidents");
    const video = document.querySelector(`[data-play-video="${Number(row.dataset.videoIndex)}"]`);
    if (video) {
      video.scrollIntoView({ behavior: "smooth", block: "center" });
      video.play().catch(() => {});
    }
  }));
}

function renderIncidentLibrary() {
  const target = byId("incident-library");
  if (!state.recentVideos.length) {
    target.innerHTML = '<div class="panel empty-state">No saved videos yet. Analyze a video to add it to this library.</div>';
    return;
  }
  target.innerHTML = state.recentVideos.map((item, index) => `
    <article class="incident-card">
      <div class="incident-card-media">
        ${item.source_url
          ? `<video data-play-video="${index}" controls preload="none" playsinline src="${escapeHtml(item.source_url)}"></video>`
          : '<span class="no-snapshot">Source video unavailable</span>'}
      </div>
      <div class="incident-card-body">
        <div class="incident-card-head">
          <strong>${escapeHtml(item.video_name || "Processed video")}</strong>
          <span class="severity ${(item.prediction || "").toLowerCase() === "fight" ? "high" : ""}">${escapeHtml(item.status || "Saved")}</span>
        </div>
        <div class="incident-facts"><span>${escapeHtml(item.kind || "surveillance")}</span><span>·</span><span>${escapeHtml(item.event_count ?? 0)} detected events</span><span>·</span><span>${escapeHtml(formatTime(item.created_at))}</span></div>
        ${item.result_url ? `<p class="field-label">Annotated result</p><video class="result-video" controls preload="none" playsinline src="${escapeHtml(item.result_url)}"></video>` : ""}
        ${item.error ? `<p class="small-status">${escapeHtml(item.error)}</p>` : ""}
        <div class="action-row"><button class="button button-secondary" data-select-video="${index}">Use in copilot</button></div>
      </div>
    </article>`).join("");
  target.querySelectorAll("[data-select-video]").forEach((button) => button.addEventListener("click", () => {
    const video = state.recentVideos[Number(button.dataset.selectVideo)];
    byId("copilot-video").value = video.id;
    updateCopilotSelection();
    showView("assistant");
  }));
}

function selectedIncidentContext() {
  const video = state.selectedVideo;
  if (!video) throw new Error("Choose a processed video first.");
  const events = video.events || [];
  const ids = [...new Set(events.flatMap((event) => {
    const raw = event.Involved_Person_IDs || event.involved_person_ids || [];
    if (Array.isArray(raw)) return raw.map(String);
    return String(raw).replace(/[\[\]'"]/g, "").split(/[,\s]+/).filter(Boolean);
  }))];
  return {
    Video: video.video_name || "Unknown video",
    Event_ID: video.id,
    Status: video.prediction || video.status,
    Severity: [...new Set(events.map((event) => event.Severity || event.severity).filter(Boolean))].join(", ") || "Not classified",
    Fight_Probability: video.fight_probability ?? null,
    Duration: video.total_fight_duration ?? 0,
    Event_Count: video.event_count ?? events.length,
    Tracked_Persons: (video.unique_person_ids || []).length,
    Involved_Person_IDs: ids,
    Events: events
  };
}

function updateCopilotSelection() {
  const select = byId("copilot-video");
  if (!select) return;
  state.selectedVideo = state.recentVideos.find((video) => video.id === select.value) || null;
  const card = byId("copilot-video-card");
  const preview = byId("copilot-video-preview");
  if (!state.selectedVideo) {
    card.textContent = "Select an analyzed video to load its report.";
    preview.classList.add("hidden");
    preview.removeAttribute("src");
    return;
  }
  const video = state.selectedVideo;
  card.innerHTML = `<strong>${escapeHtml(video.video_name || "Video")}</strong><span>${escapeHtml(video.prediction || video.status || "Saved")} · ${escapeHtml(video.event_count ?? 0)} events · X3D-S report</span>`;
  const videoUrl = video.source_url || video.result_url;
  if (videoUrl) {
    preview.src = videoUrl;
    preview.classList.remove("hidden");
  } else {
    preview.classList.add("hidden");
    preview.removeAttribute("src");
  }
}

function populateCopilotVideoSelect() {
  const select = byId("copilot-video");
  const currentId = select.value;
  select.innerHTML = '<option value="">Select a video…</option>' +
    state.recentVideos.map((video) => `<option value="${escapeHtml(video.id)}">${escapeHtml(video.video_name || "Video")} · ${escapeHtml(video.status || "saved")}</option>`).join("");
  select.value = state.recentVideos.some((video) => video.id === currentId)
    ? currentId
    : (state.recentVideos[0]?.id || "");
  updateCopilotSelection();
}

function renderResearch() {
  const data = state.dashboard;
  if (!data) return;
  const splits = data.dataset?.splits || {};
  byId("dataset-total").textContent = data.dataset?.total ?? 0;
  byId("dataset-table").innerHTML = `
    <div class="dataset-row header"><span>SPLIT / CLASS</span><span>FIGHT</span><span>NON-FIGHT</span></div>
    ${["train", "val"].map((split) => `<div class="dataset-row"><strong>${escapeHtml(split.toUpperCase())}</strong><span>${splits[split]?.Fight ?? 0}</span><span>${splits[split]?.NonFight ?? 0}</span></div>`).join("")}`;
  byId("notebook-sections").innerHTML = (data.notebook_sections || []).map((item, index) => `
    <div class="notebook-item"><span>${String(index + 1).padStart(2, "0")}</span><strong>${escapeHtml(item.title)}</strong><small>${escapeHtml(item.detail)}</small></div>`).join("");
}

function renderDashboard(data) {
  state.dashboard = data;
  byId("metric-videos").textContent = data.dataset?.total ?? 0;
  byId("metric-incidents").textContent = data.incident_count ?? 0;
  byId("metric-accuracy").textContent = "87%";
  byId("metric-eval-foot").textContent = "X3D-S · RWF-2000 validation";
  byId("metric-models").textContent = data.runtime?.active_models ?? 1;
  byId("metric-dataset-foot").textContent = `Train ${(data.dataset?.splits?.train?.Fight || 0) + (data.dataset?.splits?.train?.NonFight || 0)} · Validation ${(data.dataset?.splits?.val?.Fight || 0) + (data.dataset?.splits?.val?.NonFight || 0)}`;
  renderRecentVideos(data.recent_videos);
  populateCopilotVideoSelect();
  renderResearch();
  const ready = Boolean(data.runtime?.models?.["X3D-S checkpoint"]) &&
    Boolean(data.runtime?.dependencies?.PyTorch) &&
    Boolean(data.runtime?.dependencies?.OpenCV) &&
    Boolean(data.runtime?.dependencies?.["YOLO tracking"]);
  byId("system-status").textContent = ready ? "X3D ready" : "X3D runtime incomplete";
  byId("system-caption").textContent = ready ? "X3D-S and person tracking available" : "Install missing X3D / tracking dependencies";
  byId("system-dot").classList.toggle("warning", !ready);
  const notice = byId("llm-key-notice");
  if (notice && data.runtime) {
    notice.querySelector("p").innerHTML = data.runtime.llm_api_key_configured
      ? "LLM_API_KEY is configured. Copilot requests use the local LLM service."
      : 'Set <code>LLM_API_KEY</code> in <code>LLMS/.env</code> or the repository-level <code>.env</code> to enable incident summaries and analysis.';
  }
}

async function loadDashboard() {
  try {
    const [dashboard, videoResponse] = await Promise.all([api("/api/dashboard"), api("/api/videos")]);
    state.videos = videoResponse.videos || [];
    renderDashboard(dashboard);
    byId("sample-video").innerHTML = '<option value="">Choose a sample video…</option>' +
      state.videos.map((video) => `<option value="${escapeHtml(video.name)}" data-url="${escapeHtml(video.url)}">${escapeHtml(video.name)} · ${video.size_mb} MB</option>`).join("");
  } catch (error) {
    toast(error.message, true);
    byId("system-status").textContent = "Backend unavailable";
    byId("system-caption").textContent = error.message;
    byId("system-dot").classList.add("error");
  }
}

function currentVideoForm() {
  const file = byId("video-file").files[0];
  const sample = byId("sample-video").value;
  const body = new FormData();
  if (file && sample) throw new Error("Choose either an uploaded file or a sample video, not both.");
  if (!file && !sample) throw new Error("Choose a sample video or upload a video first.");
  if (file) body.append("file", file);
  if (sample) body.append("sample_video", sample);
  return body;
}

async function pollVideoJob(jobId) {
  const statusBox = byId("video-job-status");
  statusBox.classList.remove("hidden");
  for (;;) {
    const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
    statusBox.textContent = job.status === "running" ? "Processing video… this may take a few minutes." : `Job ${job.status}.`;
    if (job.status === "completed") {
      renderVideoResult(job.result, job.kind);
      toast("Video processing completed.");
      await loadDashboard();
      return;
    }
    if (job.status === "failed") throw new Error(job.error || "Video processing failed.");
    await new Promise((resolve) => setTimeout(resolve, 1800));
  }
}

function renderVideoResult(result, kind) {
  const target = byId("video-result");
  const source = result.source_url
    ? `<p class="field-label">Original video</p><video class="result-video" controls preload="metadata" playsinline src="${escapeHtml(result.source_url)}"></video>`
    : "";
  const output = result.output_url && result.output_url !== result.source_url
    ? `<p class="field-label">Annotated result</p><video class="result-video" controls preload="metadata" playsinline src="${escapeHtml(result.output_url)}"></video>`
    : "";
  if (kind === "tracking") {
    target.innerHTML = `<div class="result-summary"><span class="result-chip">${escapeHtml(result.frames_processed)} frames</span><span class="result-chip">${escapeHtml(result.unique_person_ids)} unique people tracked</span></div>${source}${output}<div class="result-event">Track IDs: ${escapeHtml((result.person_ids || []).join(", ") || "No people detected")}</div>`;
    return;
  }
  const events = result.events || [];
  target.innerHTML = `
    <div class="result-summary"><span class="result-chip ${result.prediction === "FIGHT" ? "alert" : ""}">${escapeHtml(result.prediction || "Completed")}</span><span class="result-chip">Max confidence ${percent(result.fight_probability)}</span><span class="result-chip">${escapeHtml(result.event_count)} events</span><span class="result-chip">${escapeHtml(result.unique_person_ids)} tracked people</span></div>
    ${source}${output}
    ${events.length ? events.map((event) => `<div class="result-event"><strong>Event ${escapeHtml(event.Event_ID)} · ${escapeHtml(event.Severity || "Unknown")}</strong><br>${escapeHtml(event.Start_Timecode || "—")} – ${escapeHtml(event.End_Timecode || "—")} · ${percent(event.Fight_Probability)} probability · ${escapeHtml(event.Involved_Persons ?? 0)} candidate involved people${event.snapshot_url ? ` <a href="${escapeHtml(event.snapshot_url)}" target="_blank" rel="noopener">Snapshot ↗</a>` : ""}${event.clip_url ? ` <a href="${escapeHtml(event.clip_url)}" target="_blank" rel="noopener">Clip ↗</a>` : ""}</div>`).join("") : '<div class="result-event">No fight events were detected in this clip.</div>'}
    ${result.events_csv_url ? `<a class="text-button" href="${escapeHtml(result.events_csv_url)}" target="_blank" rel="noopener">Download event CSV →</a>` : ""}`;
}

async function startVideoJob(kind) {
  const button = byId(kind === "surveillance" ? "surveillance-button" : "tracking-button");
  button.disabled = true;
  byId("video-result").innerHTML = '<div class="empty-state large-empty"><span class="empty-graphic">◌</span><strong>Starting video job…</strong><small>Keep this page open for live status.</small></div>';
  try {
    const endpoint = kind === "surveillance" ? "surveillance/analyze" : "tracking/analyze";
    const job = await api(`/api/${endpoint}`, { method: "POST", body: currentVideoForm() });
    await pollVideoJob(job.job_id);
  } catch (error) {
    byId("video-job-status").textContent = error.message;
    byId("video-job-status").classList.remove("hidden");
    byId("video-result").innerHTML = `<div class="empty-state large-empty"><strong>Could not process this video</strong><small>${escapeHtml(error.message)}</small></div>`;
    toast(error.message, true);
  } finally {
    button.disabled = false;
  }
}

async function startCamera() {
  if (!navigator.mediaDevices?.getUserMedia || !window.WebSocket) {
    toast("Live camera detection is not supported in this browser.", true);
    return;
  }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 360 } },
      audio: false
    });
    byId("video-result").innerHTML = '<div class="empty-state large-empty"><span class="empty-graphic">◉</span><strong>Waiting for live X3D analysis</strong><small>Fight clips and snapshots are saved automatically when detected.</small></div>';
    const preview = byId("live-preview");
    preview.srcObject = cameraStream;
    preview.classList.remove("hidden");
    byId("camera-placeholder").classList.add("hidden");
    await preview.play();
    const socketProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    cameraSocket = new WebSocket(`${socketProtocol}//${window.location.host}/api/live-camera`);
    cameraSocket.binaryType = "arraybuffer";
    byId("start-camera").disabled = true;
    byId("stop-camera").disabled = true;
    byId("camera-status").textContent = "Connecting to the local X3D detector…";
    cameraSocket.onmessage = (event) => {
      try {
        handleLiveCameraMessage(JSON.parse(event.data));
      } catch (error) {
        byId("camera-status").textContent = `Live detector response error: ${error.message}`;
      }
    };
    cameraSocket.onerror = () => {
      byId("camera-status").textContent = "Live camera connection failed. Check that the backend is running.";
    };
    cameraSocket.onclose = () => {
      clearInterval(cameraCaptureTimer);
      cameraCaptureTimer = null;
      cameraFramePending = false;
      cameraStream?.getTracks().forEach((track) => track.stop());
      cameraStream = null;
      preview.srcObject = null;
      preview.classList.add("hidden");
      byId("camera-placeholder").classList.remove("hidden");
      byId("start-camera").disabled = false;
      byId("stop-camera").disabled = true;
      cameraSocket = null;
    };
  } catch (error) {
    cameraStream?.getTracks().forEach((track) => track.stop());
    cameraStream = null;
    byId("start-camera").disabled = false;
    byId("stop-camera").disabled = true;
    toast(`Could not start live detection: ${error.message}`, true);
  }
}

function captureCameraFrame() {
  if (!cameraSocket || cameraSocket.readyState !== WebSocket.OPEN || cameraFramePending) return;
  if (cameraSocket.bufferedAmount > 1024 * 1024) return;
  const socket = cameraSocket;
  const preview = byId("live-preview");
  if (preview.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || !preview.videoWidth) return;

  const scale = Math.min(1, 480 / preview.videoWidth);
  const width = Math.max(2, Math.round(preview.videoWidth * scale / 2) * 2);
  const height = Math.max(2, Math.round(preview.videoHeight * scale / 2) * 2);
  cameraCanvas.width = width;
  cameraCanvas.height = height;
  cameraCanvas.getContext("2d").drawImage(preview, 0, 0, width, height);
  cameraFramePending = true;
  cameraCanvas.toBlob((blob) => {
    cameraFramePending = false;
    if (blob && socket === cameraSocket && socket.readyState === WebSocket.OPEN) socket.send(blob);
  }, "image/jpeg", 0.78);
}

function handleLiveCameraMessage(message) {
  const status = byId("camera-status");
  const result = byId("video-result");
  if (message.type === "loading") {
    status.textContent = message.message;
    return;
  }
  if (message.type === "ready") {
    status.textContent = `Live X3D detection is running. Buffering a ${message.window_seconds}-second window…`;
    byId("stop-camera").disabled = false;
    cameraCaptureTimer = setInterval(captureCameraFrame, 250);
    return;
  }
  if (message.type === "buffering") {
    status.textContent = `Live detection · buffering ${Number(message.seconds).toFixed(1)}/${message.window_seconds}s · ${message.frames} frames`;
    return;
  }
  if (message.type === "prediction") {
    const fighting = message.prediction === "FIGHT";
    status.textContent = fighting
      ? `FIGHT DETECTED · ${percent(message.probability)} confidence · saving the incident clip and snapshot…`
      : `Live detection · no fight in this window · ${percent(message.probability)} fight probability`;
    result.innerHTML = `<div class="result-summary"><span class="result-chip ${fighting ? "alert" : ""}">${escapeHtml(message.prediction)}</span><span class="result-chip">Fight probability ${percent(message.probability)}</span><span class="result-chip">${escapeHtml(message.frame_count)} camera frames</span></div><div class="result-event">${fighting ? "Fight activity detected in the live camera window." : "X3D is continuing to analyze the live camera."}</div>`;
    return;
  }
  if (message.type === "incident_saved") {
    const incident = message.incident;
    status.textContent = `Fight incident saved · ${incident.video_name}`;
    result.insertAdjacentHTML("beforeend", `<div class="result-event"><strong>Fight clip and snapshot saved</strong><br>${percent(incident.fight_probability)} probability · <a href="${escapeHtml(incident.clip_url)}" target="_blank" rel="noopener">Play incident clip ↗</a> · <a href="${escapeHtml(incident.snapshot_url)}" target="_blank" rel="noopener">Open snapshot ↗</a><br><img class="incident-snapshot" src="${escapeHtml(incident.snapshot_url)}" alt="Saved fight snapshot"></div>`);
    loadDashboard();
    return;
  }
  if (message.type === "error") {
    status.textContent = message.message;
    toast(message.message, true);
    return;
  }
  if (message.type === "stopped") {
    status.textContent = "Live detection stopped.";
  }
}

function stopCamera() {
  clearInterval(cameraCaptureTimer);
  cameraCaptureTimer = null;
  if (cameraSocket?.readyState === WebSocket.OPEN) {
    byId("stop-camera").disabled = true;
    byId("camera-status").textContent = "Finishing and saving any detected incident…";
    cameraSocket.send(JSON.stringify({ type: "stop" }));
    return;
  }
  cameraSocket?.close();
}

async function runIncidentAction(action) {
  const target = byId("incident-ai-result");
  target.classList.remove("hidden");
  target.textContent = "Working…";
  try {
    const incident = selectedIncidentContext();
    const result = await api(`/api/v1/incidents/${action}`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ incident })
    });
    target.textContent = JSON.stringify(result, null, 2);
  } catch (error) {
    target.textContent = error.message;
    toast(error.message, true);
  }
}

async function askCopilot() {
  const target = byId("chat-result");
  target.classList.remove("hidden");
  target.textContent = "Asking about the selected video's X3D report…";
  try {
    const incident = selectedIncidentContext();
    const question = byId("chat-question").value.trim();
    if (!question) throw new Error("Enter a question about the selected video.");
    const result = await api("/api/v1/incidents/ask", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ incident, question })
    });
    target.textContent = `${result.video || incident.Video}\n\n${result.answer || ""}`;
  } catch (error) {
    target.textContent = error.message;
    toast(error.message, true);
  }
}

async function ingestIncidents() {
  const file = byId("incident-file").files[0];
  const status = byId("ingest-status");
  if (!file) { status.textContent = "Choose a CSV or JSON file first."; return; }
  status.textContent = "Indexing incident records…";
  const form = new FormData();
  form.append("file", file);
  try {
    const result = await api("/api/rag/ingest", { method: "POST", body: form });
    status.textContent = `${result.message || "Indexed."} ${result.indexed_records ?? 0} records added.`;
  } catch (error) {
    status.textContent = error.message;
    toast(error.message, true);
  }
}

document.querySelectorAll("[data-view]").forEach((button) => button.addEventListener("click", () => showView(button.dataset.view)));
byId("refresh-button").addEventListener("click", loadDashboard);
byId("video-file").addEventListener("change", (event) => {
  const file = event.target.files[0];
  byId("selected-file-name").textContent = file?.name || "No file selected";
  byId("sample-video").value = "";
  if (selectedPreviewUrl) URL.revokeObjectURL(selectedPreviewUrl);
  const preview = byId("source-preview");
  if (file) {
    selectedPreviewUrl = URL.createObjectURL(file);
    preview.src = selectedPreviewUrl;
    preview.classList.remove("hidden");
  } else {
    preview.removeAttribute("src");
    preview.classList.add("hidden");
  }
});
byId("sample-video").addEventListener("change", (event) => {
  byId("video-file").value = "";
  const option = event.target.selectedOptions[0];
  const preview = byId("source-preview");
  if (option?.dataset.url) {
    preview.src = option.dataset.url;
    preview.classList.remove("hidden");
  } else {
    preview.removeAttribute("src");
    preview.classList.add("hidden");
  }
});
byId("start-camera").addEventListener("click", startCamera);
byId("stop-camera").addEventListener("click", stopCamera);
byId("surveillance-button").addEventListener("click", () => startVideoJob("surveillance"));
byId("tracking-button").addEventListener("click", () => startVideoJob("tracking"));
byId("summarize-button").addEventListener("click", () => runIncidentAction("summarize"));
byId("analyze-button").addEventListener("click", () => runIncidentAction("analyze"));
byId("chat-button").addEventListener("click", askCopilot);
byId("copilot-video").addEventListener("change", updateCopilotSelection);
byId("ingest-button").addEventListener("click", ingestIncidents);
loadDashboard();

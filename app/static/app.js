const STORAGE_EMPLOYEES_KEY = "facelog_employees_v1";
const STORAGE_LOGS_KEY = "facelog_logs_v1";
const TICK_COUNT = 36;

const ERROR_MESSAGES = {
  multiple_faces: "Terdeteksi lebih dari satu wajah. Pastikan hanya wajah Anda yang terlihat.",
  spoof: "Foto terdeteksi bukan wajah asli. Gunakan kamera langsung.",
  no_face: "Wajah tidak terdeteksi. Lepas helm/masker dan pastikan wajah terlihat jelas.",
  invalid_image: "File gambar tidak valid atau rusak (gunakan JPG/PNG/WEBP).",
  file_too_large: "Ukuran file melebihi batas maksimal 5 MB.",
  invalid_embeddings: "Data referensi embedding tidak valid."
};

const VIEW_META = {
  enroll: {
    title: "Pendaftaran Pegawai",
    subtitle: "Unggah 1–5 foto atau ambil via kamera untuk mendaftarkan vektor wajah (POST /embed)"
  },
  verify: {
    title: "Simulasi Verifikasi Wajah",
    subtitle: "Unggah foto uji atau gunakan webcam untuk mencocokkan wajah dengan referensi (POST /verify)"
  },
  logs: {
    title: "Riwayat Log Uji",
    subtitle: "Rekam jejak hasil verifikasi match, mismatch, dan error deteksi wajah"
  }
};

let employees = loadJson(STORAGE_EMPLOYEES_KEY, []);
let logs = loadJson(STORAGE_LOGS_KEY, []);
let enrollQueue = []; // [{ file, previewUrl }]
let verifyProbeFile = null;
const activeStreams = { enroll: null, verify: null };

function loadJson(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function saveJson(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    // Ignore storage quota errors gracefully
  }
}

function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text ?? "");
  return div.innerHTML;
}

function friendlyError(detail, status) {
  if (detail && ERROR_MESSAGES[detail]) return `${ERROR_MESSAGES[detail]} (${detail})`;
  if (status === 413) return ERROR_MESSAGES.file_too_large;
  return detail ? `Error (${status}): ${detail}` : `Gagal memproses permintaan (HTTP ${status}).`;
}

async function createAvatarDataUrl(fileOrBlob) {
  return new Promise((resolve) => {
    const img = new Image();
    const url = URL.createObjectURL(fileOrBlob);
    img.onload = () => {
      const size = 96;
      const canvas = document.createElement("canvas");
      canvas.width = size;
      canvas.height = size;
      const ctx = canvas.getContext("2d");
      const minSide = Math.min(img.width, img.height);
      const sx = (img.width - minSide) / 2;
      const sy = (img.height - minSide) / 2;
      ctx.drawImage(img, sx, sy, minSide, minSide, 0, 0, size, size);
      URL.revokeObjectURL(url);
      resolve(canvas.toDataURL("image/jpeg", 0.75));
    };
    img.onerror = () => {
      URL.revokeObjectURL(url);
      resolve("");
    };
    img.src = url;
  });
}

async function captureVideoFrame(videoEl) {
  const vw = videoEl.videoWidth || 640;
  const vh = videoEl.videoHeight || 480;
  const scale = Math.min(1, 640 / vw);
  const canvas = document.createElement("canvas");
  canvas.width = Math.round(vw * scale);
  canvas.height = Math.round(vh * scale);
  const ctx = canvas.getContext("2d");
  ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => {
    canvas.toBlob((blob) => resolve(blob), "image/jpeg", 0.92);
  });
}

async function startCamera(kind, videoEl, startBtn, captureBtn, stopBtn, onStart) {
  stopCamera(kind, videoEl, startBtn, captureBtn, stopBtn);
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    alert("Browser tidak mendukung akses kamera (getUserMedia).");
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
      audio: false
    });
    activeStreams[kind] = stream;
    videoEl.srcObject = stream;
    startBtn.disabled = true;
    captureBtn.disabled = false;
    stopBtn.disabled = false;
    if (onStart) onStart();
  } catch (err) {
    alert(`Gagal mengakses kamera: ${err.message || err}`);
  }
}

function stopCamera(kind, videoEl, startBtn, captureBtn, stopBtn, onStop) {
  const stream = activeStreams[kind];
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    activeStreams[kind] = null;
  }
  if (videoEl) videoEl.srcObject = null;
  if (startBtn) startBtn.disabled = false;
  if (captureBtn) captureBtn.disabled = true;
  if (stopBtn) stopBtn.disabled = true;
  if (onStop) onStop();
}

// DOM Refs
const pageTitle = document.getElementById("pageTitle");
const pageSubtitle = document.getElementById("pageSubtitle");
const navButtons = document.querySelectorAll("#sidebarNav button[data-view]");
const empCountBadge = document.getElementById("empCountBadge");
const logCountBadge = document.getElementById("logCountBadge");

const empNameInput = document.getElementById("empNameInput");
const empIdInput = document.getElementById("empIdInput");
const enrollModeUpload = document.getElementById("enrollModeUpload");
const enrollModeWebcam = document.getElementById("enrollModeWebcam");
const enrollUploadBox = document.getElementById("enrollUploadBox");
const enrollWebcamBox = document.getElementById("enrollWebcamBox");
const enrollFileInput = document.getElementById("enrollFileInput");
const enrollVideo = document.getElementById("enrollVideo");
const enrollCamStartBtn = document.getElementById("enrollCamStartBtn");
const enrollCamCaptureBtn = document.getElementById("enrollCamCaptureBtn");
const enrollCamStopBtn = document.getElementById("enrollCamStopBtn");
const enrollQueueWrap = document.getElementById("enrollQueueWrap");
const enrollQueueCount = document.getElementById("enrollQueueCount");
const enrollClearQueueBtn = document.getElementById("enrollClearQueueBtn");
const enrollPreviews = document.getElementById("enrollPreviews");
const enrollAlertBox = document.getElementById("enrollAlertBox");
const enrollSubmitBtn = document.getElementById("enrollSubmitBtn");
const enrollStatusList = document.getElementById("enrollStatusList");
const clearEmployeesBtn = document.getElementById("clearEmployeesBtn");
const employeeEmptyState = document.getElementById("employeeEmptyState");
const employeeList = document.getElementById("employeeList");

const verifyEmployeeSelect = document.getElementById("verifyEmployeeSelect");
const verifyModeUpload = document.getElementById("verifyModeUpload");
const verifyModeWebcam = document.getElementById("verifyModeWebcam");
const verifyUploadBox = document.getElementById("verifyUploadBox");
const verifyWebcamControls = document.getElementById("verifyWebcamControls");
const verifyFileInput = document.getElementById("verifyFileInput");
const verifyVideo = document.getElementById("verifyVideo");
const verifyFaceGuide = document.getElementById("verifyFaceGuide");
const verifyPreview = document.getElementById("verifyPreview");
const verifyStagePlaceholder = document.getElementById("verifyStagePlaceholder");
const verifyCamStartBtn = document.getElementById("verifyCamStartBtn");
const verifyCamCaptureBtn = document.getElementById("verifyCamCaptureBtn");
const verifyCamStopBtn = document.getElementById("verifyCamStopBtn");
const verifySubmitBtn = document.getElementById("verifySubmitBtn");

const scoreValue = document.getElementById("scoreValue");
const statusPill = document.getElementById("statusPill");
const tickMeter = document.getElementById("tickMeter");
const verifyErrorBox = document.getElementById("verifyErrorBox");
const metricDistance = document.getElementById("metricDistance");
const metricSimilarity = document.getElementById("metricSimilarity");
const metricThreshold = document.getElementById("metricThreshold");
const metricLatency = document.getElementById("metricLatency");
const accessIcon = document.getElementById("accessIcon");
const accessDesc = document.getElementById("accessDesc");
const accessBadge = document.getElementById("accessBadge");
const rawJsonWrapper = document.getElementById("rawJsonWrapper");
const rawJsonText = document.getElementById("rawJsonText");

const statTotal = document.getElementById("statTotal");
const statMatch = document.getElementById("statMatch");
const statReject = document.getElementById("statReject");
const statError = document.getElementById("statError");
const exportLogsBtn = document.getElementById("exportLogsBtn");
const clearLogsBtn = document.getElementById("clearLogsBtn");
const logsTableBody = document.getElementById("logsTableBody");

function tickColor(index, total) {
  const ratio = index / Math.max(1, total - 1);
  const hue = Math.round(215 + ratio * 120); // soft blue -> lavender -> pink/mint
  return `hsl(${hue % 360}, 82%, 74%)`;
}

function renderTickMeter(scorePercent) {
  tickMeter.innerHTML = "";
  const filled = Math.round((Math.max(0, Math.min(100, scorePercent)) / 100) * TICK_COUNT);
  for (let i = 0; i < TICK_COUNT; i++) {
    const bar = document.createElement("span");
    bar.className = "tick-bar";
    if (i < filled) {
      bar.style.background = tickColor(i, TICK_COUNT);
    }
    tickMeter.appendChild(bar);
  }
}

function switchView(viewName) {
  stopCamera("enroll", enrollVideo, enrollCamStartBtn, enrollCamCaptureBtn, enrollCamStopBtn);
  stopCamera("verify", verifyVideo, verifyCamStartBtn, verifyCamCaptureBtn, verifyCamStopBtn, syncVerifyStage);

  ["enroll", "verify", "logs"].forEach((v) => {
    document.getElementById(`view-${v}`).classList.toggle("d-none", v !== viewName);
  });
  navButtons.forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });

  const meta = VIEW_META[viewName] || VIEW_META.enroll;
  pageTitle.textContent = meta.title;
  pageSubtitle.textContent = meta.subtitle;
}

navButtons.forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

function renderEnrollQueue() {
  enrollPreviews.innerHTML = "";
  enrollQueueCount.textContent = String(enrollQueue.length);
  enrollQueueWrap.classList.toggle("d-none", enrollQueue.length === 0);

  enrollQueue.forEach((entry, idx) => {
    const card = document.createElement("div");
    card.className = "thumb-card";
    const img = document.createElement("img");
    img.src = entry.previewUrl;
    img.alt = entry.file.name;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "btn btn-danger thumb-remove-btn";
    btn.innerHTML = "&times;";
    btn.title = "Hapus foto";
    btn.addEventListener("click", () => {
      URL.revokeObjectURL(entry.previewUrl);
      enrollQueue.splice(idx, 1);
      renderEnrollQueue();
    });
    card.appendChild(img);
    card.appendChild(btn);
    enrollPreviews.appendChild(card);
  });

  updateEnrollSubmitState();
}

function updateEnrollSubmitState() {
  const hasName = empNameInput.value.trim().length > 0;
  const hasId = empIdInput.value.trim().length > 0;
  enrollSubmitBtn.disabled = !(hasName && hasId && enrollQueue.length > 0);
}

function addFilesToEnrollQueue(files) {
  for (const file of files) {
    if (enrollQueue.length >= 5) break;
    enrollQueue.push({ file, previewUrl: URL.createObjectURL(file) });
  }
  renderEnrollQueue();
}

function renderEmployees() {
  empCountBadge.textContent = String(employees.length);
  clearEmployeesBtn.disabled = employees.length === 0;
  employeeEmptyState.classList.toggle("d-none", employees.length > 0);
  employeeList.innerHTML = "";

  const prevSelected = verifyEmployeeSelect.value;
  verifyEmployeeSelect.innerHTML = "";

  if (employees.length === 0) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "-- Belum ada pegawai terdaftar --";
    verifyEmployeeSelect.appendChild(opt);
  } else {
    employees.forEach((emp) => {
      const opt = document.createElement("option");
      opt.value = emp.id;
      opt.textContent = `${emp.name} (${emp.nip}) — ${emp.embeddings.length} foto`;
      verifyEmployeeSelect.appendChild(opt);

      const item = document.createElement("div");
      item.className = "detail-card justify-content-between";
      const avatarHtml = emp.avatar
        ? `<img src="${emp.avatar}" class="avatar-thumb" alt="${escapeHtml(emp.name)}" />`
        : `<div class="avatar-thumb d-flex align-items-center justify-content-center text-muted"><i class="bi bi-person"></i></div>`;

      item.innerHTML = `
        <div class="d-flex align-items-center gap-2 min-w-0">
          ${avatarHtml}
          <div class="text-truncate">
            <div class="fw-semibold small text-truncate">${escapeHtml(emp.name)}</div>
            <div class="text-muted" style="font-size: 0.78rem;">${escapeHtml(emp.nip)} &middot; ${emp.embeddings.length} vektor 512-D</div>
          </div>
        </div>
        <div class="d-flex gap-1 flex-shrink-0">
          <button type="button" class="btn btn-light btn-sm border" data-action="test" data-id="${escapeHtml(emp.id)}">
            Uji
          </button>
          <button type="button" class="btn btn-light btn-sm border text-danger" data-action="delete" data-id="${escapeHtml(emp.id)}">
            <i class="bi bi-trash"></i>
          </button>
        </div>
      `;

      item.querySelector('[data-action="test"]').addEventListener("click", () => {
        verifyEmployeeSelect.value = emp.id;
        updateVerifySubmitState();
        switchView("verify");
      });

      item.querySelector('[data-action="delete"]').addEventListener("click", () => {
        employees = employees.filter((e) => e.id !== emp.id);
        saveJson(STORAGE_EMPLOYEES_KEY, employees);
        renderEmployees();
      });

      employeeList.appendChild(item);
    });

    if (prevSelected && employees.some((e) => e.id === prevSelected)) {
      verifyEmployeeSelect.value = prevSelected;
    }
  }

  updateVerifySubmitState();
}

function syncVerifyStage() {
  const camActive = Boolean(activeStreams.verify);
  const hasPreview = Boolean(verifyProbeFile && verifyPreview.src);
  verifyVideo.classList.toggle("d-none", !camActive);
  verifyFaceGuide.classList.toggle("d-none", !camActive);
  verifyPreview.classList.toggle("d-none", camActive || !hasPreview);
  verifyStagePlaceholder.classList.toggle("d-none", camActive || hasPreview);
}

function updateVerifySubmitState() {
  verifySubmitBtn.disabled = !(verifyEmployeeSelect.value && verifyProbeFile !== null);
}

function renderLogs() {
  logCountBadge.textContent = String(logs.length);
  exportLogsBtn.disabled = logs.length === 0;
  clearLogsBtn.disabled = logs.length === 0;

  let matchCount = 0;
  let rejectCount = 0;
  let errCount = 0;
  logs.forEach((l) => {
    if (l.status === "match") matchCount++;
    else if (l.status === "mismatch") rejectCount++;
    else errCount++;
  });

  statTotal.textContent = String(logs.length);
  statMatch.textContent = String(matchCount);
  statReject.textContent = String(rejectCount);
  statError.textContent = String(errCount);

  if (logs.length === 0) {
    logsTableBody.innerHTML = '<tr><td colspan="8" class="text-center text-muted py-4">Belum ada riwayat pengujian.</td></tr>';
    return;
  }

  logsTableBody.innerHTML = "";
  logs.forEach((l) => {
    const tr = document.createElement("tr");
    const badge =
      l.status === "match"
        ? '<span class="badge text-bg-success">COCOK</span>'
        : l.status === "mismatch"
        ? '<span class="badge text-bg-danger">DITOLAK</span>'
        : '<span class="badge text-bg-warning">ERROR</span>';

    tr.innerHTML = `
      <td>${escapeHtml(l.time)}</td>
      <td>${escapeHtml(l.employeeLabel)}</td>
      <td>${badge}</td>
      <td>${l.distance != null ? l.distance.toFixed(4) : "-"}</td>
      <td>${l.similarity != null ? l.similarity.toFixed(4) : "-"}</td>
      <td>${l.threshold != null ? l.threshold.toFixed(2) : "-"}</td>
      <td>${l.latencyMs} ms</td>
      <td>${escapeHtml(l.note)}</td>
    `;
    logsTableBody.appendChild(tr);
  });
}

async function runVerificationWithFile(probeFile) {
  const emp = employees.find((e) => e.id === verifyEmployeeSelect.value);
  if (!emp || !probeFile) return;

  verifySubmitBtn.disabled = true;
  verifyCamCaptureBtn.disabled = true;
  verifySubmitBtn.textContent = "Memverifikasi...";
  verifyErrorBox.classList.add("d-none");

  const form = new FormData();
  form.append("photo", probeFile);
  form.append("embeddings", JSON.stringify(emp.embeddings));

  const timeStr = new Date().toLocaleTimeString("id-ID", { hour12: false });
  const t0 = performance.now();
  try {
    const res = await fetch("/verify", { method: "POST", body: form });
    const latencyMs = Math.round(performance.now() - t0);
    const body = await res.json();

    if (!res.ok) {
      const msg = friendlyError(body.detail, res.status);
      verifyErrorBox.textContent = msg;
      verifyErrorBox.classList.remove("d-none");
      scoreValue.textContent = "0";
      statusPill.className = "status-pill text-warning";
      statusPill.textContent = "Error Deteksi";
      accessIcon.className = "detail-icon bg-warning-subtle text-warning";
      accessIcon.innerHTML = '<i class="bi bi-exclamation-triangle-fill"></i>';
      accessDesc.textContent = `Verifikasi gagal (${body.detail || res.status})`;
      accessBadge.className = "badge rounded-pill text-bg-warning";
      accessBadge.textContent = "Ditolak";
      renderTickMeter(0);

      logs.unshift({
        time: timeStr,
        employeeLabel: `${emp.name} (${emp.nip})`,
        status: "error",
        distance: null,
        similarity: null,
        threshold: null,
        latencyMs,
        note: body.detail || `HTTP ${res.status}`
      });
    } else {
      const dist = Number(body.distance);
      const thresh = Number(body.threshold);
      const sim = 1.0 - dist;
      const score100 = Math.max(0, Math.min(100, Math.round(sim * 100)));
      const isMatch = Boolean(body.match);

      scoreValue.textContent = String(score100);
      statusPill.className = isMatch ? "status-pill text-success" : "status-pill text-danger";
      statusPill.textContent = isMatch ? "Cocok (Match)" : "Ditolak (Mismatch)";
      renderTickMeter(score100);

      metricDistance.textContent = dist.toFixed(4);
      metricSimilarity.textContent = sim.toFixed(4);
      metricThreshold.textContent = `≤ ${thresh.toFixed(2)}`;
      metricLatency.textContent = `${latencyMs} ms`;
      if (isMatch) {
        accessIcon.className = "detail-icon bg-success-subtle text-success";
        accessIcon.innerHTML = '<i class="bi bi-check-circle-fill"></i>';
        accessDesc.textContent = `Wajah cocok dengan ${emp.name}`;
        accessBadge.className = "badge rounded-pill text-bg-success";
        accessBadge.textContent = "Login Berhasil";
      } else {
        accessIcon.className = "detail-icon bg-danger-subtle text-danger";
        accessIcon.innerHTML = '<i class="bi bi-x-circle-fill"></i>';
        accessDesc.textContent = `Wajah tidak cocok dengan ${emp.name}`;
        accessBadge.className = "badge rounded-pill text-bg-danger";
        accessBadge.textContent = "Ditolak";
      }

      rawJsonText.textContent = JSON.stringify(body, null, 2);
      rawJsonWrapper.classList.remove("d-none");

      logs.unshift({
        time: timeStr,
        employeeLabel: `${emp.name} (${emp.nip})`,
        status: isMatch ? "match" : "mismatch",
        distance: dist,
        similarity: sim,
        threshold: thresh,
        latencyMs,
        note: isMatch ? "Presensi diterima" : "Wajah tidak cocok"
      });
    }
    if (logs.length > 100) logs.length = 100;
    saveJson(STORAGE_LOGS_KEY, logs);
    renderLogs();
  } catch {
    verifyErrorBox.textContent = "Gagal terhubung ke server API.";
    verifyErrorBox.classList.remove("d-none");
  } finally {
    verifySubmitBtn.innerHTML = '<i class="bi bi-stars"></i><span>Verifikasi Wajah (POST /verify)</span>';
    if (activeStreams.verify) verifyCamCaptureBtn.disabled = false;
    updateVerifySubmitState();
  }
}

// Event Listeners — Enrollment
empNameInput.addEventListener("input", updateEnrollSubmitState);
empIdInput.addEventListener("input", updateEnrollSubmitState);

enrollModeUpload.addEventListener("change", () => {
  enrollUploadBox.classList.remove("d-none");
  enrollWebcamBox.classList.add("d-none");
  stopCamera("enroll", enrollVideo, enrollCamStartBtn, enrollCamCaptureBtn, enrollCamStopBtn);
});

enrollModeWebcam.addEventListener("change", () => {
  enrollUploadBox.classList.add("d-none");
  enrollWebcamBox.classList.remove("d-none");
});

enrollFileInput.addEventListener("change", () => {
  addFilesToEnrollQueue(Array.from(enrollFileInput.files || []));
  enrollFileInput.value = "";
});

enrollCamStartBtn.addEventListener("click", () => {
  startCamera("enroll", enrollVideo, enrollCamStartBtn, enrollCamCaptureBtn, enrollCamStopBtn);
});

enrollCamStopBtn.addEventListener("click", () => {
  stopCamera("enroll", enrollVideo, enrollCamStartBtn, enrollCamCaptureBtn, enrollCamStopBtn);
});

enrollCamCaptureBtn.addEventListener("click", async () => {
  if (enrollQueue.length >= 5) return;
  const blob = await captureVideoFrame(enrollVideo);
  if (!blob) return;
  const file = new File([blob], `webcam_${Date.now()}.jpg`, { type: "image/jpeg" });
  addFilesToEnrollQueue([file]);
});

enrollClearQueueBtn.addEventListener("click", () => {
  enrollQueue.forEach((e) => URL.revokeObjectURL(e.previewUrl));
  enrollQueue = [];
  renderEnrollQueue();
});

enrollSubmitBtn.addEventListener("click", async () => {
  const name = empNameInput.value.trim();
  const nip = empIdInput.value.trim();
  if (!name || !nip || enrollQueue.length === 0) return;

  enrollSubmitBtn.disabled = true;
  enrollSubmitBtn.textContent = "Mengekstrak embedding...";
  enrollStatusList.innerHTML = "";
  enrollAlertBox.classList.add("d-none");

  const extracted = [];
  let avatarDataUrl = "";

  for (const entry of enrollQueue) {
    const item = document.createElement("div");
    item.className = "list-group-item d-flex justify-content-between align-items-center px-0 bg-transparent";
    const form = new FormData();
    form.append("photo", entry.file);

    try {
      const res = await fetch("/embed", { method: "POST", body: form });
      const body = await res.json();
      if (!res.ok) {
        item.innerHTML = `<span class="text-truncate me-2">${escapeHtml(entry.file.name)}</span><span class="badge text-bg-danger">${escapeHtml(body.detail || res.status)}</span>`;
        const errNote = document.createElement("div");
        errNote.className = "text-danger small mb-1";
        errNote.textContent = friendlyError(body.detail, res.status);
        enrollStatusList.appendChild(item);
        enrollStatusList.appendChild(errNote);
      } else {
        extracted.push(body.embedding);
        if (!avatarDataUrl) avatarDataUrl = await createAvatarDataUrl(entry.file);
        item.innerHTML = `<span class="text-truncate me-2">${escapeHtml(entry.file.name)}</span><span class="badge text-bg-success">OK (512-D)</span>`;
        enrollStatusList.appendChild(item);
      }
    } catch {
      item.innerHTML = `<span class="text-truncate me-2">${escapeHtml(entry.file.name)}</span><span class="badge text-bg-danger">Network Error</span>`;
      enrollStatusList.appendChild(item);
    }
  }

  if (extracted.length > 0) {
    const existingIdx = employees.findIndex((e) => e.nip.toLowerCase() === nip.toLowerCase());
    const empRecord = {
      id: existingIdx >= 0 ? employees[existingIdx].id : `emp_${Date.now()}`,
      name,
      nip,
      avatar: avatarDataUrl,
      embeddings: extracted,
      updatedAt: new Date().toISOString()
    };
    if (existingIdx >= 0) employees[existingIdx] = empRecord;
    else employees.unshift(empRecord);

    saveJson(STORAGE_EMPLOYEES_KEY, employees);
    renderEmployees();

    enrollAlertBox.className = "alert alert-success py-2 small mb-0";
    enrollAlertBox.textContent = `${name} (${nip}) berhasil didaftarkan (${extracted.length} embedding wajah).`;
    enrollAlertBox.classList.remove("d-none");

    enrollQueue.forEach((e) => URL.revokeObjectURL(e.previewUrl));
    enrollQueue = [];
    renderEnrollQueue();
    empNameInput.value = "";
    empIdInput.value = "";
  } else {
    enrollAlertBox.className = "alert alert-danger py-2 small mb-0";
    enrollAlertBox.textContent = "Tidak ada foto yang berhasil diekstrak. Pastikan wajah terlihat jelas.";
    enrollAlertBox.classList.remove("d-none");
  }

  enrollSubmitBtn.innerHTML = '<i class="bi bi-stars"></i><span>Daftarkan Wajah Pegawai</span>';
  updateEnrollSubmitState();
});

clearEmployeesBtn.addEventListener("click", () => {
  employees = [];
  saveJson(STORAGE_EMPLOYEES_KEY, employees);
  renderEmployees();
});

// Event Listeners — Verify
verifyEmployeeSelect.addEventListener("change", updateVerifySubmitState);

verifyModeUpload.addEventListener("change", () => {
  verifyUploadBox.classList.remove("d-none");
  verifyWebcamControls.classList.add("d-none");
  stopCamera("verify", verifyVideo, verifyCamStartBtn, verifyCamCaptureBtn, verifyCamStopBtn, syncVerifyStage);
});

verifyModeWebcam.addEventListener("change", () => {
  verifyUploadBox.classList.add("d-none");
  verifyWebcamControls.classList.remove("d-none");
  syncVerifyStage();
});

verifyFileInput.addEventListener("change", () => {
  const file = verifyFileInput.files && verifyFileInput.files[0];
  verifyProbeFile = file || null;
  if (file) {
    verifyPreview.src = URL.createObjectURL(file);
  }
  syncVerifyStage();
  updateVerifySubmitState();
});

verifyCamStartBtn.addEventListener("click", () => {
  startCamera("verify", verifyVideo, verifyCamStartBtn, verifyCamCaptureBtn, verifyCamStopBtn, syncVerifyStage);
});

verifyCamStopBtn.addEventListener("click", () => {
  stopCamera("verify", verifyVideo, verifyCamStartBtn, verifyCamCaptureBtn, verifyCamStopBtn, syncVerifyStage);
});

verifyCamCaptureBtn.addEventListener("click", async () => {
  if (!verifyEmployeeSelect.value) {
    verifyErrorBox.textContent = "Pilih pegawai target terlebih dahulu sebelum verifikasi.";
    verifyErrorBox.classList.remove("d-none");
    return;
  }
  const blob = await captureVideoFrame(verifyVideo);
  if (!blob) return;
  const file = new File([blob], `probe_${Date.now()}.jpg`, { type: "image/jpeg" });
  verifyProbeFile = file;
  verifyPreview.src = URL.createObjectURL(file);
  stopCamera("verify", verifyVideo, verifyCamStartBtn, verifyCamCaptureBtn, verifyCamStopBtn, syncVerifyStage);
  updateVerifySubmitState();
  await runVerificationWithFile(file);
});

verifySubmitBtn.addEventListener("click", () => {
  runVerificationWithFile(verifyProbeFile);
});

// Event Listeners — Logs & Cleanup
exportLogsBtn.addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(logs, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `facelog_test_logs_${Date.now()}.json`;
  a.click();
  URL.revokeObjectURL(url);
});

clearLogsBtn.addEventListener("click", () => {
  logs = [];
  saveJson(STORAGE_LOGS_KEY, logs);
  renderLogs();
});

window.addEventListener("beforeunload", () => {
  stopCamera("enroll");
  stopCamera("verify");
});

renderTickMeter(0);
renderEmployees();
renderLogs();
syncVerifyStage();
updateEnrollSubmitState();

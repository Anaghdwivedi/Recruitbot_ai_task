/* Interactive HTML5 Canvas Studio for Architectural Wall, Grid & Opening Analysis */

const state = {
  projects: [],
  currentProject: null,
  data: null,
  baseImage: null,
  staticOverlayImage: null,
  viewMode: "interactive",
  activeTab: "walls",
  searchQuery: "",
  scale: 1.0,
  panX: 0,
  panY: 0,
  dragging: false,
  lastMouseX: 0,
  lastMouseY: 0,
  hoveredItem: null,
  selectedItem: null,
  modelHealth: null,
};

const canvas = document.getElementById("planCanvas");
const ctx = canvas.getContext("2d");
const container = document.getElementById("canvasContainer");
const tooltip = document.getElementById("hoverTooltip");

async function initStudio() {
  resizeCanvas();
  window.addEventListener("resize", () => {
    resizeCanvas();
    drawScene();
  });

  bindControls();
  await fetchHealth();
  await refreshProjects();
}

function resizeCanvas() {
  canvas.width = container.clientWidth;
  canvas.height = container.clientHeight;
}

async function fetchHealth() {
  try {
    const res = await fetch("/api/health");
    const info = await res.json();
    state.modelHealth = info;
    const badge = document.getElementById("modelStatusBadge");
    if (info.onnx_ready && info.model_metrics && info.model_metrics.wall_dice) {
      badge.textContent = `FloorPlanNet ONNX Ready • Wall Dice ${(info.model_metrics.wall_dice * 100).toFixed(1)}%`;
    } else {
      badge.textContent = "Pure-CV Engine Ready";
    }
  } catch (err) {
    console.error(err);
  }
}

async function refreshProjects(selectName = null) {
  const res = await fetch("/api/projects");
  state.projects = await res.json();
  const listEl = document.getElementById("projectList");
  listEl.innerHTML = "";

  state.projects.forEach((p) => {
    const btn = document.createElement("button");
    btn.className = "proj-btn" + (p.name === state.currentProject ? " active" : "");
    btn.innerHTML = `
      <div class="p-title">${p.name}</div>
      <div class="p-meta">Scale ~1:${Math.round(p.calibration.effective_scale_ratio || 100)} • ${p.summary.wall_count} Walls • ${p.summary.doors_count}D / ${p.summary.windows_count}W</div>
    `;
    btn.onclick = () => loadProject(p.name);
    listEl.appendChild(btn);
  });

  const target = selectName || (state.projects[0] && state.projects[0].name);
  if (target) {
    await loadProject(target);
  }
}

async function loadProject(name) {
  state.currentProject = name;
  document.querySelectorAll(".proj-btn").forEach((b) => {
    b.classList.toggle("active", b.querySelector(".p-title").textContent === name);
  });

  const res = await fetch(`/api/projects/${encodeURIComponent(name)}`);
  state.data = await res.json();
  state.selectedItem = null;

  await loadBaseImage(`/api/projects/${encodeURIComponent(name)}/files/Base_FloorPlan.png`);
  if (state.viewMode !== "interactive") {
    await loadStaticModeImage(state.viewMode);
  }

  renderKPIs();
  renderDownloads();
  renderDataTable();
  fitToScreen();
}

function loadBaseImage(url) {
  return new Promise((resolve) => {
    const img = new Image();
    img.onload = () => {
      state.baseImage = img;
      resolve();
    };
    img.src = url + "?t=" + Date.now();
  });
}

function loadStaticModeImage(filename) {
  return new Promise((resolve) => {
    if (!state.currentProject) return resolve();
    const img = new Image();
    img.onload = () => {
      state.staticOverlayImage = img;
      resolve();
    };
    img.src = `/api/projects/${encodeURIComponent(state.currentProject)}/files/${encodeURIComponent(filename)}?t=${Date.now()}`;
  });
}

function fitToScreen() {
  const img = state.viewMode === "interactive" ? state.baseImage : state.staticOverlayImage;
  if (!img) return;
  const pad = 28;
  const sx = (canvas.width - pad * 2) / img.width;
  const sy = (canvas.height - pad * 2) / img.height;
  state.scale = Math.min(sx, sy);
  state.panX = (canvas.width - img.width * state.scale) * 0.5;
  state.panY = (canvas.height - img.height * state.scale) * 0.5;
  updateZoomReadout();
  drawScene();
}

function updateZoomReadout() {
  document.getElementById("zoomReadout").textContent = `${Math.round(state.scale * 100)}%`;
}

function focusBBox(bbox) {
  if (!bbox) return;
  const [x1, y1, x2, y2] = bbox;
  const cx = 0.5 * (x1 + x2);
  const cy = 0.5 * (y1 + y2);
  const bw = Math.max(180, (x2 - x1) * 2.8);
  const bh = Math.max(180, (y2 - y1) * 2.8);
  state.scale = Math.min(2.6, Math.min(canvas.width / bw, canvas.height / bh));
  state.panX = canvas.width * 0.5 - cx * state.scale;
  state.panY = canvas.height * 0.5 - cy * state.scale;
  updateZoomReadout();
  drawScene();
}

function drawScene() {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const activeImg = state.viewMode === "interactive" ? state.baseImage : state.staticOverlayImage;
  if (!activeImg || !state.data) return;

  ctx.save();
  ctx.translate(state.panX, state.panY);
  ctx.scale(state.scale, state.scale);

  if (state.viewMode !== "interactive") {
    ctx.drawImage(activeImg, 0, 0);
    ctx.restore();
    return;
  }

  // Draw slightly softened floor plan base so interactive CV overlays stand out clearly
  ctx.globalAlpha = 0.72;
  ctx.drawImage(activeImg, 0, 0);
  ctx.globalAlpha = 1.0;

  const showGrids = document.getElementById("chkGrids").checked;
  const showWalls = document.getElementById("chkWalls").checked;
  const showOpenings = document.getElementById("chkOpenings").checked;
  const showWidths = document.getElementById("chkWidths").checked;

  const W = state.data.image_width_px;
  const H = state.data.image_height_px;

  // 1. Task 2 Grid Lines
  if (showGrids) {
    state.data.grids.forEach((g) => {
      ctx.save();
      ctx.strokeStyle = g.category === "numbered" ? "rgba(14, 165, 233, 0.65)" : "rgba(192, 38, 211, 0.65)";
      ctx.lineWidth = Math.max(1.5, 2.0 / state.scale);
      ctx.setLineDash([14, 8]);
      ctx.beginPath();
      if (g.orientation === "V") {
        ctx.moveTo(g.coord_px, 0);
        ctx.lineTo(g.coord_px, H);
      } else {
        ctx.moveTo(0, g.coord_px);
        ctx.lineTo(W, g.coord_px);
      }
      ctx.stroke();
      ctx.restore();
    });
  }

  // 2. Task 1 Walls
  if (showWalls) {
    state.data.walls.forEach((w) => {
      const [x1, y1, x2, y2] = w.bbox_px;
      const isHighlight =
        (state.hoveredItem && state.hoveredItem.id === w.wall_id) ||
        (state.selectedItem && state.selectedItem.id === w.wall_id);
      ctx.fillStyle = w.color_hex + (isHighlight ? "CC" : "7A");
      ctx.strokeStyle = isHighlight ? "#fde047" : w.color_hex;
      ctx.lineWidth = (isHighlight ? 3.5 : 1.8) / state.scale;
      ctx.fillRect(x1, y1, Math.max(2, x2 - x1), Math.max(2, y2 - y1));
      ctx.strokeRect(x1, y1, Math.max(2, x2 - x1), Math.max(2, y2 - y1));
    });
  }

  // 3. Task 3 & 4 Doors and Windows
  if (showOpenings || showWidths) {
    state.data.openings.forEach((op) => {
      const [x1, y1, x2, y2] = op.bbox_px;
      const isDoor = op.type === "Door";
      const col = isDoor ? "#f97316" : "#2563eb";
      const isHighlight =
        (state.hoveredItem && state.hoveredItem.id === op.opening_id) ||
        (state.selectedItem && state.selectedItem.id === op.opening_id);

      if (showOpenings) {
        ctx.fillStyle = isDoor ? "rgba(249, 115, 22, 0.30)" : "rgba(37, 99, 235, 0.30)";
        ctx.strokeStyle = isHighlight ? "#fde047" : col;
        ctx.lineWidth = (isHighlight ? 3.5 : 2.2) / state.scale;
        ctx.fillRect(x1 - 2, y1 - 2, x2 - x1 + 4, y2 - y1 + 4);
        ctx.strokeRect(x1 - 2, y1 - 2, x2 - x1 + 4, y2 - y1 + 4);
      }

      if (showWidths && state.scale >= 0.32) {
        const cx = 0.5 * (x1 + x2);
        const cy = 0.5 * (y1 + y2);
        const label = `${op.opening_id}: ${op.opening_width_mm}mm`;
        const fontPx = Math.max(10, Math.min(16, 12 / state.scale));
        ctx.font = `600 ${fontPx}px Inter, sans-serif`;
        const tw = ctx.measureText(label).width;
        const pad = 4 / state.scale;
        ctx.fillStyle = "rgba(15, 23, 42, 0.88)";
        ctx.fillRect(cx - tw * 0.5 - pad, cy - fontPx * 0.6 - pad, tw + pad * 2, fontPx + pad * 2);
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.2 / state.scale;
        ctx.strokeRect(cx - tw * 0.5 - pad, cy - fontPx * 0.6 - pad, tw + pad * 2, fontPx + pad * 2);
        ctx.fillStyle = "#f8fafc";
        ctx.fillText(label, cx - tw * 0.5, cy + fontPx * 0.32);
      }
    });
  }

  ctx.restore();
}

function bindControls() {
  document.getElementById("btnZoomIn").onclick = () => {
    state.scale = Math.min(6.0, state.scale * 1.25);
    updateZoomReadout();
    drawScene();
  };
  document.getElementById("btnZoomOut").onclick = () => {
    state.scale = Math.max(0.12, state.scale / 1.25);
    updateZoomReadout();
    drawScene();
  };
  document.getElementById("btnFit").onclick = fitToScreen;

  document.getElementById("viewModeSelect").onchange = async (e) => {
    state.viewMode = e.target.value;
    document.getElementById("layerToggles").classList.toggle("hidden", state.viewMode !== "interactive");
    if (state.viewMode !== "interactive") {
      await loadStaticModeImage(state.viewMode);
    }
    fitToScreen();
  };

  ["chkWalls", "chkGrids", "chkOpenings", "chkWidths"].forEach((id) => {
    document.getElementById(id).onchange = drawScene;
  });

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.onclick = () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.activeTab = btn.dataset.tab;
      renderDataTable();
    };
  });

  document.getElementById("tableSearch").oninput = (e) => {
    state.searchQuery = e.target.value.trim().toLowerCase();
    renderDataTable();
  };

  document.getElementById("fileUploadInput").onchange = async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const spinner = document.getElementById("uploadSpinner");
    spinner.classList.remove("hidden");
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/api/analyze-upload", { method: "POST", body: fd });
      const payload = await res.json();
      await refreshProjects(payload.plan_name);
    } catch (err) {
      alert("Analysis failed: " + err.message);
    } finally {
      spinner.classList.add("hidden");
      e.target.value = "";
    }
  };

  // Canvas Pan, Wheel Zoom & Hover Hit-Testing
  container.addEventListener("mousedown", (e) => {
    state.dragging = true;
    state.lastMouseX = e.clientX;
    state.lastMouseY = e.clientY;
  });

  window.addEventListener("mouseup", () => {
    state.dragging = false;
  });

  container.addEventListener("mousemove", (e) => {
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const imgX = (mx - state.panX) / state.scale;
    const imgY = (my - state.panY) / state.scale;

    if (state.data) {
      const mmP = state.data.calibration.mm_per_px;
      document.getElementById("cursorReadout").textContent =
        `X: ${Math.round(imgX * mmP).toLocaleString()} mm, Y: ${Math.round(imgY * mmP).toLocaleString()} mm`;
    }

    if (state.dragging) {
      state.panX += e.clientX - state.lastMouseX;
      state.panY += e.clientY - state.lastMouseY;
      state.lastMouseX = e.clientX;
      state.lastMouseY = e.clientY;
      drawScene();
      return;
    }

    if (state.viewMode === "interactive" && state.data) {
      hitTestScene(imgX, imgY, mx, my);
    }
  });

  container.addEventListener("mouseleave", () => {
    tooltip.classList.add("hidden");
  });

  container.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      const rect = canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const zoomFactor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
      const newScale = Math.min(6.0, Math.max(0.12, state.scale * zoomFactor));
      state.panX = mx - ((mx - state.panX) / state.scale) * newScale;
      state.panY = my - ((my - state.panY) / state.scale) * newScale;
      state.scale = newScale;
      updateZoomReadout();
      drawScene();
    },
    { passive: false }
  );
}

function hitTestScene(ix, iy, screenX, screenY) {
  let hit = null;

  // Check openings first (smaller targets)
  for (const op of state.data.openings) {
    const [x1, y1, x2, y2] = op.bbox_px;
    if (ix >= x1 - 6 && ix <= x2 + 6 && iy >= y1 - 6 && iy <= y2 + 6) {
      hit = {
        id: op.opening_id,
        html: `
          <strong>${op.opening_id} (${op.type}${op.subtype_tag ? " • Tag " + op.subtype_tag : ""})</strong><br/>
          Host Wall: <b>${op.host_wall_id}</b> (${op.wall_thickness_mm} mm)<br/>
          Task 4 Opening Width: <b>${op.opening_width_mm.toLocaleString()} mm</b>
        `,
      };
      break;
    }
  }

  // Then check walls
  if (!hit) {
    for (const w of state.data.walls) {
      const [x1, y1, x2, y2] = w.bbox_px;
      if (ix >= x1 - 4 && ix <= x2 + 4 && iy >= y1 - 4 && iy <= y2 + 4) {
        hit = {
          id: w.wall_id,
          html: `
            <strong>${w.wall_id} • ${w.thickness_mm} mm Wall</strong><br/>
            Total Length (incl. openings): <b>${Math.round(w.total_length_mm).toLocaleString()} mm</b><br/>
            Solid: ${Math.round(w.solid_length_mm).toLocaleString()} mm | Openings: ${Math.round(w.openings_length_mm).toLocaleString()} mm<br/>
            Grid Line: <b>${w.grid_line || "Off-Grid"}</b>
          `,
        };
        break;
      }
    }
  }

  const prevId = state.hoveredItem && state.hoveredItem.id;
  state.hoveredItem = hit;
  if ((hit && hit.id) !== prevId) {
    drawScene();
  }

  if (hit) {
    tooltip.innerHTML = hit.html;
    tooltip.style.left = Math.min(container.clientWidth - 275, screenX + 14) + "px";
    tooltip.style.top = Math.min(container.clientHeight - 110, screenY + 14) + "px";
    tooltip.classList.remove("hidden");
  } else {
    tooltip.classList.add("hidden");
  }
}

function renderKPIs() {
  const s = state.data.summary;
  const c = state.data.calibration;
  document.getElementById("kpiGrid").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Task 1 • Total Walls</div>
      <div class="kpi-val">${s.wall_count} segs</div>
      <div class="kpi-sub">${Math.round(s.total_wall_length_mm / 1000).toLocaleString()} m total span</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Visual RANSAC Scale</div>
      <div class="kpi-val">1 : ${c.effective_scale_ratio.toFixed(1)}</div>
      <div class="kpi-sub">${c.mm_per_px.toFixed(4)} mm/px (${c.inlier_count} spans)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Task 2 • Grid Sums</div>
      <div class="kpi-val">${Math.round((s.numbered_grids_total_mm + s.alphabetical_grids_total_mm) / 1000)} m</div>
      <div class="kpi-sub">1–N: ${(s.numbered_grids_total_mm / 1000).toFixed(1)}m • A–Z: ${(s.alphabetical_grids_total_mm / 1000).toFixed(1)}m</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Task 3 & 4 • Openings</div>
      <div class="kpi-val">${s.doors_count}D / ${s.windows_count}W</div>
      <div class="kpi-sub">Mapped to host wall & width</div>
    </div>
  `;
}

function renderDownloads() {
  const p = encodeURIComponent(state.currentProject);
  const files = [
    [`${state.currentProject}_Complete_Report.xlsx`, "Excel Workbook (.xlsx — All 4 Tasks)", true],
    [`${state.currentProject}_All_Tasks_Annotated.pdf`, "Annotated 4-Page Floor Plan (.pdf)", true],
    ["Task1_Wall_Measurements.csv", "Task 1 CSV — Wall Lengths & Thickness", false],
    ["Task2_Grid_Wall_Lengths.csv", "Task 2 CSV — Grid-Wise Wall Lengths", false],
    ["Task3_Door_Window_Wall_Association.csv", "Task 3 CSV — Door/Window Wall Map", false],
    ["Task4_Door_Window_Opening_Widths.csv", "Task 4 CSV — Opening Widths (mm)", false],
  ];
  document.getElementById("downloadLinks").innerHTML = files
    .map(
      ([fn, label, isPrimary]) =>
        `<a class="dl-link ${isPrimary ? "primary" : ""}" href="/api/projects/${p}/files/${encodeURIComponent(fn)}" download>${label}</a>`
    )
    .join("");
}

function renderDataTable() {
  const box = document.getElementById("tableContainer");
  if (!state.data) return;
  const q = state.searchQuery;

  if (state.activeTab === "walls") {
    const rows = state.data.walls.filter(
      (w) =>
        !q ||
        w.wall_id.toLowerCase().includes(q) ||
        String(w.thickness_mm).includes(q) ||
        (w.grid_line || "").toLowerCase().includes(q)
    );
    box.innerHTML = `
      <table class="data-tbl">
        <thead><tr><th>ID</th><th>Thick</th><th>Total Len</th><th>Grid</th></tr></thead>
        <tbody>
          ${rows
            .map(
              (w) => `
            <tr data-wall="${w.wall_id}">
              <td><b>${w.wall_id}</b></td>
              <td><span class="tag-pill" style="background:${w.color_hex}33;color:#fff;border:1px solid ${w.color_hex}">${w.thickness_mm} mm</span></td>
              <td>${Math.round(w.total_length_mm).toLocaleString()} mm</td>
              <td>${w.grid_line || "-"}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
    box.querySelectorAll("tr[data-wall]").forEach((tr) => {
      tr.onclick = () => {
        const w = state.data.walls.find((x) => x.wall_id === tr.dataset.wall);
        state.selectedItem = { id: w.wall_id };
        state.viewMode = "interactive";
        document.getElementById("viewModeSelect").value = "interactive";
        document.getElementById("layerToggles").classList.remove("hidden");
        focusBBox(w.bbox_px);
      };
    });
  } else if (state.activeTab === "grids") {
    const rows = state.data.grids.filter(
      (g) => !q || g.grid_id.toLowerCase().includes(q) || g.category.toLowerCase().includes(q)
    );
    box.innerHTML = `
      <table class="data-tbl">
        <thead><tr><th>Grid</th><th>Type</th><th>Segs</th><th>Total Wall Length</th></tr></thead>
        <tbody>
          ${rows
            .map(
              (g) => `
            <tr>
              <td><b>Grid ${g.grid_id}</b></td>
              <td>${g.category === "numbered" ? "Numbered" : "Alphabetical"}</td>
              <td>${g.wall_segment_count}</td>
              <td><b>${Math.round(g.total_wall_length_mm).toLocaleString()} mm</b></td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  } else if (state.activeTab === "openings") {
    const rows = state.data.openings.filter(
      (o) =>
        !q ||
        o.opening_id.toLowerCase().includes(q) ||
        o.type.toLowerCase().includes(q) ||
        (o.subtype_tag || "").toLowerCase().includes(q) ||
        String(o.wall_thickness_mm).includes(q)
    );
    box.innerHTML = `
      <table class="data-tbl">
        <thead><tr><th>ID</th><th>Type</th><th>Wall Thick</th><th>Width (T4)</th></tr></thead>
        <tbody>
          ${rows
            .map(
              (o) => `
            <tr data-op="${o.opening_id}">
              <td><b>${o.opening_id}</b> ${o.subtype_tag ? `<small style="color:#94a3b8">(${o.subtype_tag})</small>` : ""}</td>
              <td>${o.type}</td>
              <td>${o.wall_thickness_mm} mm <small style="color:#94a3b8">(${o.host_wall_id})</small></td>
              <td><b>${o.opening_width_mm.toLocaleString()} mm</b></td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
    box.querySelectorAll("tr[data-op]").forEach((tr) => {
      tr.onclick = () => {
        const op = state.data.openings.find((x) => x.opening_id === tr.dataset.op);
        state.selectedItem = { id: op.opening_id };
        state.viewMode = "interactive";
        document.getElementById("viewModeSelect").value = "interactive";
        document.getElementById("layerToggles").classList.remove("hidden");
        focusBBox(op.bbox_px);
      };
    });
  } else {
    const m = (state.modelHealth && state.modelHealth.model_metrics) || {};
    box.innerHTML = `
      <div style="padding:12px;font-size:12px;line-height:1.6">
        <h3 style="margin-bottom:6px;color:#38bdf8">FloorPlanNet Multi-Task Architecture</h3>
        <p style="color:#cbd5e1;margin-bottom:10px">6-Channel Residual Depthwise-Separable U-Net + ASPP + SE Attention exported to ONNXRuntime.</p>
        <div>Wall Dice: <b>${m.wall_dice ? (m.wall_dice * 100).toFixed(1) + "%" : "N/A"}</b> • Mean FG Dice: <b>${m.mean_fg_dice ? (m.mean_fg_dice * 100).toFixed(1) + "%" : "N/A"}</b></div>
        <img src="/api/model-curves" style="width:100%;margin-top:10px;border-radius:6px;border:1px solid #334155" alt="Training Curves" />
      </div>`;
  }
}

initStudio();

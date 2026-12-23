(() => {
  "use strict";

  const DEFAULT_HIDDEN_CLASSES = new Set(["txt", "3"]);

  const state = {
    imageBitmap: null,
    imageFile: null,
    imageName: "",
    imageWidth: 0,
    imageHeight: 0,
    engineClasses: [],
    detections: [],
    visibleClasses: new Set(),
    showOverlays: true,
    showLabels: true,
    tagOpacity: 0.85,
    selectedId: null,
    hoveredId: null,
    filterText: "",
    inferenceMs: null,
    zoom: 1,
    panX: 0,
    panY: 0,
    isPanning: false,
    panStartX: 0,
    panStartY: 0,
    didDrag: false,
    isDetecting: false,
    detectRequestId: 0,
    detectAbortController: null,
    sampleAbortController: null,
    lastRunParams: null,
  };

  const els = {
    engineBadge: document.getElementById("engine-badge"),
    engineBadgeText: document.getElementById("engine-badge-text"),
    confSlider: document.getElementById("conf-slider"),
    confOutput: document.getElementById("conf-output"),
    iouSlider: document.getElementById("iou-slider"),
    iouOutput: document.getElementById("iou-output"),
    tiledToggle: document.getElementById("tiled-toggle"),
    openImageBtn: document.getElementById("open-image-btn"),
    emptyUploadBtn: document.getElementById("empty-upload-btn"),
    loadSampleBtn: document.getElementById("load-sample-btn"),
    loadSample2Btn: document.getElementById("load-sample-2-btn"),
    imageFileInput: document.getElementById("image-file-input"),
    rerunHint: document.getElementById("rerun-hint"),
    detectBtn: document.getElementById("detect-btn"),
    detectBtnLabel: document.getElementById("detect-btn-label"),
    toggleOverlaysBtn: document.getElementById("toggle-overlays-btn"),
    toggleLabelsBtn: document.getElementById("toggle-labels-btn"),
    tagOpacitySlider: document.getElementById("tag-opacity-slider"),
    tagOpacityOutput: document.getElementById("tag-opacity-output"),
    zoomOutBtn: document.getElementById("zoom-out-btn"),
    zoomInBtn: document.getElementById("zoom-in-btn"),
    zoomFitBtn: document.getElementById("zoom-fit-btn"),
    zoomReadout: document.getElementById("zoom-readout"),
    dropzone: document.getElementById("dropzone"),
    canvas: document.getElementById("overlay-canvas"),
    stageHudLeft: document.getElementById("stage-hud-left"),
    stageHudRight: document.getElementById("stage-hud-right"),
    emptyState: document.getElementById("empty-state"),
    processingBanner: document.getElementById("processing-banner"),
    processingLabel: document.getElementById("processing-label"),
    statusMessage: document.getElementById("status-message"),
    imageMeta: document.getElementById("image-meta"),
    inferenceMetrics: document.getElementById("inference-metrics"),
    classList: document.getElementById("class-list"),
    showAllClassesBtn: document.getElementById("show-all-classes-btn"),
    hideAllClassesBtn: document.getElementById("hide-all-classes-btn"),
    toggleAnnotationsBtn: document.getElementById("toggle-annotations-btn"),
    totalBadge: document.getElementById("total-badge"),
    detectionFilter: document.getElementById("detection-filter"),
    detectionsTbody: document.getElementById("detections-tbody"),
    exportPngBtn: document.getElementById("export-png-btn"),
    exportCsvBtn: document.getElementById("export-csv-btn"),
    exportSummaryBtn: document.getElementById("export-summary-btn"),
    exportJsonBtn: document.getElementById("export-json-btn"),
  };

  const ctx = els.canvas.getContext("2d");

  function setStatus(text, isError = false) {
    els.statusMessage.textContent = text;
    els.statusMessage.classList.toggle("is-error", isError);
    els.engineBadge.classList.toggle("is-error", isError);
  }

  function setBusy(busy, label = "Analyzing drawing across detection models...") {
    state.isDetecting = busy;
    els.processingBanner.hidden = !busy;
    els.processingLabel.textContent = label;
    els.engineBadge.classList.toggle("is-busy", busy);
    if (busy) {
      els.engineBadgeText.textContent = "Analyzing...";
    } else if (state.engineClasses.length) {
      els.engineBadgeText.textContent = `Ready • ${state.engineClasses.length} classes`;
    }
    els.detectBtn.disabled = busy || !state.imageFile;
    updateRerunHint();
  }

  function updateRerunHint() {
    const dirty = Boolean(
      state.imageFile &&
        state.lastRunParams &&
        !state.isDetecting &&
        (els.confSlider.value !== state.lastRunParams.conf ||
          els.iouSlider.value !== state.lastRunParams.iou ||
          els.tiledToggle.checked !== state.lastRunParams.tiled)
    );
    if (els.rerunHint) {
      els.rerunHint.hidden = !dirty;
    }
    els.detectBtn.classList.toggle("needs-rerun", dirty);
    if (els.detectBtnLabel) {
      els.detectBtnLabel.textContent = dirty ? "Re-run Detection" : "Run Detection";
    }
  }

  function hexToRgba(hex, alpha) {
    const clean = (hex || "#3b82f6").replace("#", "");
    const r = parseInt(clean.slice(0, 2), 16) || 59;
    const g = parseInt(clean.slice(2, 4), 16) || 130;
    const b = parseInt(clean.slice(4, 6), 16) || 246;
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }

  async function initEngineClasses() {
    try {
      const res = await fetch("/api/classes");
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to load detection classes");

      state.engineClasses = data.classes || [];
      resetVisibleClasses();
      renderClassLegend();
      els.engineBadgeText.textContent = `Ready • ${state.engineClasses.length} classes`;
      setStatus(`Ready. Background detection engine active (${state.engineClasses.length} component classes).`);
    } catch (err) {
      els.engineBadgeText.textContent = "Offline";
      setStatus(`Backend error: ${err.message}`, true);
    }
  }

  function resetVisibleClasses(includeAnnotations = false) {
    state.visibleClasses.clear();
    for (const cls of state.engineClasses) {
      if (includeAnnotations || !DEFAULT_HIDDEN_CLASSES.has(cls.name)) {
        state.visibleClasses.add(cls.name);
      }
    }
    syncAnnotationsButtonState();
  }

  function syncAnnotationsButtonState() {
    if (!els.toggleAnnotationsBtn) return;
    const anyAnnotationVisible = Array.from(DEFAULT_HIDDEN_CLASSES).some((c) =>
      state.visibleClasses.has(c)
    );
    els.toggleAnnotationsBtn.setAttribute("aria-pressed", String(anyAnnotationVisible));
    els.toggleAnnotationsBtn.textContent = anyAnnotationVisible ? "Hide txt/3" : "Show txt/3";
  }

  function getFilteredDetections() {
    const query = state.filterText.trim().toLowerCase();
    return state.detections.filter((det) => {
      if (!state.visibleClasses.has(det.class_name)) return false;
      if (!query) return true;
      return (
        det.class_name.toLowerCase().includes(query) ||
        String(det.id).includes(query)
      );
    });
  }

  function updateHoverHud() {
    const activeId = state.hoveredId ?? state.selectedId;
    if (!activeId || !state.imageBitmap) {
      els.stageHudRight.hidden = true;
      els.stageHudRight.textContent = "";
      return;
    }
    const det = state.detections.find((d) => d.id === activeId);
    if (!det) {
      els.stageHudRight.hidden = true;
      return;
    }
    els.stageHudRight.innerHTML = "";
    const swatch = document.createElement("span");
    swatch.className = "hud-swatch";
    swatch.style.setProperty("--hud-color", det.color);
    const label = document.createElement("span");
    label.textContent = `#${det.id} ${det.class_name} • ${Math.round(det.confidence * 100)}% • ${Math.round(det.width)}×${Math.round(det.height)} px`;
    els.stageHudRight.append(swatch, label);
    els.stageHudRight.hidden = false;
  }

  function renderClassLegend() {
    const counts = {};
    for (const det of state.detections) {
      counts[det.class_name] = (counts[det.class_name] || 0) + 1;
    }

    if (!state.engineClasses.length) {
      els.classList.innerHTML = '<p class="muted-note">No classes available.</p>';
      return;
    }

    els.classList.innerHTML = "";
    for (const cls of state.engineClasses) {
      const isVisible = state.visibleClasses.has(cls.name);
      const count = counts[cls.name] || 0;

      const label = document.createElement("label");
      label.className = `class-chip${isVisible ? "" : " is-hidden"}${count > 0 ? " has-hits" : ""}`;
      label.title = "Click to toggle; double-click to isolate this class";

      const checkbox = document.createElement("input");
      checkbox.type = "checkbox";
      checkbox.checked = isVisible;
      checkbox.addEventListener("change", () => {
        if (checkbox.checked) {
          state.visibleClasses.add(cls.name);
        } else {
          state.visibleClasses.delete(cls.name);
        }
        renderClassLegend();
        renderDetectionsTable();
        updateHoverHud();
        syncAnnotationsButtonState();
        drawCanvas();
      });

      label.addEventListener("dblclick", (e) => {
        e.preventDefault();
        state.visibleClasses.clear();
        state.visibleClasses.add(cls.name);
        renderClassLegend();
        renderDetectionsTable();
        updateHoverHud();
        syncAnnotationsButtonState();
        drawCanvas();
      });

      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.setProperty("--swatch-color", cls.color);

      const nameSpan = document.createElement("span");
      nameSpan.textContent = cls.name;

      const countSpan = document.createElement("span");
      countSpan.className = "class-count";
      countSpan.textContent = String(count);

      label.append(checkbox, swatch, nameSpan, countSpan);
      els.classList.appendChild(label);
    }
  }

  function renderDetectionsTable() {
    const visible = getFilteredDetections();
    els.totalBadge.textContent = String(visible.length);
    els.detectionsTbody.innerHTML = "";

    if (!visible.length) {
      const tr = document.createElement("tr");
      tr.className = "empty-row";
      const td = document.createElement("td");
      td.colSpan = 4;
      td.textContent = state.imageFile
        ? "No detections match current threshold or filters."
        : "Insert a drawing to inspect highlighted ducts, fittings, and equipment.";
      tr.appendChild(td);
      els.detectionsTbody.appendChild(tr);
      return;
    }

    for (const det of visible) {
      const tr = document.createElement("tr");
      tr.dataset.detId = String(det.id);
      if (det.id === state.selectedId) {
        tr.classList.add("is-selected");
      }

      const tdId = document.createElement("td");
      tdId.textContent = String(det.id);

      const tdClass = document.createElement("td");
      const wrap = document.createElement("span");
      wrap.className = "class-cell";
      const swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.setProperty("--swatch-color", det.color);
      const text = document.createElement("span");
      text.textContent = det.class_name;
      wrap.append(swatch, text);
      tdClass.appendChild(wrap);

      const pct = Math.round(det.confidence * 100);
      const tdConf = document.createElement("td");
      const confWrap = document.createElement("span");
      confWrap.className = "conf-cell";
      const bar = document.createElement("span");
      bar.className = "conf-bar";
      const fill = document.createElement("span");
      fill.className = "conf-fill";
      fill.style.setProperty("--conf-pct", `${pct}%`);
      fill.style.setProperty("--conf-color", det.color);
      bar.appendChild(fill);
      const confText = document.createElement("span");
      confText.textContent = `${pct}%`;
      confWrap.append(bar, confText);
      tdConf.appendChild(confWrap);

      const tdSize = document.createElement("td");
      tdSize.textContent = `${Math.round(det.width)}×${Math.round(det.height)}`;

      tr.append(tdId, tdClass, tdConf, tdSize);

      tr.addEventListener("mouseenter", () => {
        state.hoveredId = det.id;
        updateHoverHud();
        drawCanvas();
      });
      tr.addEventListener("mouseleave", () => {
        if (state.hoveredId === det.id) {
          state.hoveredId = null;
          updateHoverHud();
          drawCanvas();
        }
      });
      tr.addEventListener("click", () => {
        state.selectedId = det.id;
        focusDetectionOnCanvas(det);
        renderDetectionsTable();
        updateHoverHud();
        drawCanvas();
      });

      els.detectionsTbody.appendChild(tr);
    }
  }

  function fitImageToStage() {
    if (!state.imageBitmap) return;
    const rect = els.dropzone.getBoundingClientRect();
    const padX = 36;
    const padY = 56;
    const availW = Math.max(100, rect.width - padX * 2);
    const availH = Math.max(100, rect.height - padY * 2);
    const scale = Math.min(availW / state.imageWidth, availH / state.imageHeight, 2);
    state.zoom = scale;
    state.panX = (rect.width - state.imageWidth * scale) / 2;
    state.panY = (rect.height - state.imageHeight * scale) / 2 - 8;
    updateZoomReadout();
    drawCanvas();
  }

  function focusDetectionOnCanvas(det) {
    const rect = els.dropzone.getBoundingClientRect();
    const [x1, y1, x2, y2] = det.bbox;
    const cx = (x1 + x2) / 2;
    const cy = (y1 + y2) / 2;
    const targetZoom = Math.max(
      state.zoom,
      Math.min(
        2.5,
        Math.min(
          rect.width / (det.width * 3.5 + 80),
          rect.height / (det.height * 3.5 + 80)
        )
      )
    );
    state.zoom = Math.max(0.2, Math.min(6, targetZoom));
    state.panX = rect.width / 2 - cx * state.zoom;
    state.panY = rect.height / 2 - cy * state.zoom;
    updateZoomReadout();
  }

  function updateZoomReadout() {
    els.zoomReadout.textContent = `${Math.round(state.zoom * 100)}%`;
  }

  function resizeCanvasToContainer() {
    const rect = els.dropzone.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    els.canvas.width = Math.max(1, Math.floor(rect.width * dpr));
    els.canvas.height = Math.max(1, Math.floor(rect.height * dpr));
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    drawCanvas();
  }

  function drawDetectionsOntoContext(targetCtx, scale = 1, options = {}) {
    if (!state.showOverlays) return;
    const visible = getFilteredDetections();
    const isExport = Boolean(options.exportMode);
    const invScale = isExport
      ? Math.max(1, Math.min(4.5, Math.max(state.imageWidth, state.imageHeight) / 900))
      : 1 / Math.max(0.25, scale);
    const fontPx = isExport
      ? Math.round(12 * invScale)
      : Math.max(11, Math.min(16, 12 * invScale));
    const focusId = isExport ? null : (state.hoveredId ?? state.selectedId);

    targetCtx.font = `600 ${fontPx}px "Segoe UI", system-ui, sans-serif`;
    targetCtx.textBaseline = "top";

    for (const det of visible) {
      const [x1, y1, x2, y2] = det.bbox;
      const bw = x2 - x1;
      const bh = y2 - y1;
      const isSelected = det.id === state.selectedId;
      const isHovered = det.id === state.hoveredId;
      const isDimmed = Boolean(focusId && det.id !== focusId);

      const strokeW = (isSelected || isHovered ? 3 : 2) * invScale;
      const opacityFactor = isSelected || isHovered ? 1 : state.tagOpacity;
      const fillAlpha = (isSelected ? 0.28 : isHovered ? 0.24 : isDimmed ? 0.05 : 0.15) * opacityFactor;
      const strokeAlpha = (isDimmed ? 0.45 : 0.96) * opacityFactor;

      targetCtx.fillStyle = hexToRgba(det.color, fillAlpha);
      targetCtx.fillRect(x1, y1, bw, bh);

      targetCtx.lineWidth = strokeW;
      targetCtx.strokeStyle = hexToRgba(det.color, strokeAlpha);
      targetCtx.strokeRect(x1, y1, bw, bh);

      if (isSelected || isHovered) {
        const cornerLen = Math.min(14 * invScale, Math.max(6 * invScale, Math.min(bw, bh) * 0.3));
        targetCtx.save();
        targetCtx.strokeStyle = "#ffffff";
        targetCtx.lineWidth = 2 * invScale;
        targetCtx.beginPath();
        // Top-left
        targetCtx.moveTo(x1, y1 + cornerLen);
        targetCtx.lineTo(x1, y1);
        targetCtx.lineTo(x1 + cornerLen, y1);
        // Top-right
        targetCtx.moveTo(x2 - cornerLen, y1);
        targetCtx.lineTo(x2, y1);
        targetCtx.lineTo(x2, y1 + cornerLen);
        // Bottom-right
        targetCtx.moveTo(x2, y2 - cornerLen);
        targetCtx.lineTo(x2, y2);
        targetCtx.lineTo(x2 - cornerLen, y2);
        // Bottom-left
        targetCtx.moveTo(x1 + cornerLen, y2);
        targetCtx.lineTo(x1, y2);
        targetCtx.lineTo(x1, y2 - cornerLen);
        targetCtx.stroke();
        targetCtx.restore();
      }

      if (state.showLabels || isSelected || isHovered) {
        const label = `#${det.id} ${det.class_name} ${Math.round(det.confidence * 100)}%`;
        const metrics = targetCtx.measureText(label);
        const padX = 5 * invScale;
        const padY = 3 * invScale;
        const boxW = metrics.width + padX * 2;
        const boxH = fontPx + padY * 2;
        const labelY = y1 - boxH >= 0 ? y1 - boxH : y1;
        const tagAlpha = isSelected || isHovered ? 0.98 : (isDimmed ? 0.55 : 0.96) * state.tagOpacity;

        targetCtx.fillStyle = hexToRgba(det.color, tagAlpha);
        targetCtx.fillRect(x1, labelY, boxW, boxH);
        targetCtx.fillStyle = `rgba(255, 255, 255, ${isSelected || isHovered ? 1 : Math.max(0.45, state.tagOpacity)})`;
        targetCtx.fillText(label, x1 + padX, labelY + padY);
      }
    }
  }

  function drawCanvas() {
    const rect = els.dropzone.getBoundingClientRect();
    ctx.clearRect(0, 0, rect.width, rect.height);
    if (!state.imageBitmap) return;

    ctx.save();
    ctx.translate(state.panX, state.panY);
    ctx.scale(state.zoom, state.zoom);
    ctx.imageSmoothingEnabled = state.zoom < 2;
    ctx.drawImage(state.imageBitmap, 0, 0);
    drawDetectionsOntoContext(ctx, state.zoom);
    ctx.restore();
  }

  function updateToolbarEnabledState() {
    const hasImg = Boolean(state.imageBitmap);
    const hasDets = state.detections.length > 0;
    els.detectBtn.disabled = !hasImg || state.isDetecting;
    els.toggleOverlaysBtn.disabled = !hasImg;
    els.toggleLabelsBtn.disabled = !hasImg;
    els.tagOpacitySlider.disabled = !hasImg || !state.showOverlays;
    els.zoomOutBtn.disabled = !hasImg;
    els.zoomInBtn.disabled = !hasImg;
    els.zoomFitBtn.disabled = !hasImg;
    els.exportPngBtn.disabled = !hasImg || !state.showOverlays;
    els.exportCsvBtn.disabled = !hasDets;
    if (els.exportSummaryBtn) {
      els.exportSummaryBtn.disabled = !hasDets;
    }
    els.exportJsonBtn.disabled = !hasDets;
  }

  async function loadImageFile(file) {
    if (!file) return;
    if (state.sampleAbortController) {
      state.sampleAbortController.abort();
      state.sampleAbortController = null;
    }
    if (state.detectAbortController) {
      state.detectAbortController.abort();
      state.detectAbortController = null;
    }
    const loadReqId = ++state.detectRequestId;
    setBusy(false);

    try {
      const bitmap = await createImageBitmap(file);
      if (loadReqId !== state.detectRequestId) {
        if (typeof bitmap.close === "function") bitmap.close();
        return;
      }
      if (state.imageBitmap && typeof state.imageBitmap.close === "function") {
        state.imageBitmap.close();
      }
      state.imageBitmap = bitmap;
      state.imageFile = file;
      state.imageName = file.name || "drawing.png";
      state.imageWidth = bitmap.width;
      state.imageHeight = bitmap.height;
      state.detections = [];
      state.selectedId = null;
      state.hoveredId = null;
      state.inferenceMs = null;
      state.lastRunParams = null;

      els.emptyState.hidden = true;
      els.stageHudLeft.hidden = false;
      els.imageMeta.textContent = `${state.imageName} • ${bitmap.width} × ${bitmap.height} px`;
      els.inferenceMetrics.textContent = "";
      updateHoverHud();
      updateToolbarEnabledState();
      updateRerunHint();
      fitImageToStage();
      renderClassLegend();
      renderDetectionsTable();

      await runDetection();
    } catch (err) {
      if (err.name === "AbortError") return;
      setStatus(`Unable to read image: ${err.message}`, true);
    }
  }

  async function runDetection() {
    if (!state.imageFile) return;
    if (state.detectAbortController) {
      state.detectAbortController.abort();
    }
    const controller = new AbortController();
    state.detectAbortController = controller;
    const reqId = ++state.detectRequestId;
    const paramsSnapshot = {
      conf: els.confSlider.value,
      iou: els.iouSlider.value,
      tiled: els.tiledToggle.checked,
    };

    setBusy(true, "Analyzing drawing across detection models...");
    setStatus("Running multi-model YOLO detection...");

    try {
      const form = new FormData();
      form.append("file", state.imageFile, state.imageName);
      form.append("conf", paramsSnapshot.conf);
      form.append("iou", paramsSnapshot.iou);
      form.append("imgsz", "640");
      form.append("tiled", String(paramsSnapshot.tiled));

      const res = await fetch("/api/detect", {
        method: "POST",
        body: form,
        signal: controller.signal,
      });
      const data = await res.json();
      if (reqId !== state.detectRequestId) return;
      if (!res.ok) {
        throw new Error(data.error || `Server error (${res.status})`);
      }

      if (data.engine?.classes?.length) {
        state.engineClasses = data.engine.classes;
        if (!state.visibleClasses.size) {
          resetVisibleClasses();
        }
      }

      state.detections = data.detections || [];
      state.inferenceMs = data.inference_ms;
      state.selectedId = null;
      state.lastRunParams = paramsSnapshot;

      els.inferenceMetrics.textContent = `${data.total_detections} components • ${data.inference_ms} ms`;
      setStatus(
        data.total_detections > 0
          ? `Detected ${data.total_detections} components across drawing in ${data.inference_ms} ms.`
          : `No components met confidence ≥ ${paramsSnapshot.conf}. Try lowering Confidence or enabling High-res tiled scan.`
      );

      renderClassLegend();
      renderDetectionsTable();
      updateHoverHud();
      updateToolbarEnabledState();
      drawCanvas();
    } catch (err) {
      if (err.name === "AbortError" || reqId !== state.detectRequestId) return;
      setStatus(`Detection failed: ${err.message}`, true);
    } finally {
      if (reqId === state.detectRequestId) {
        state.detectAbortController = null;
        setBusy(false);
      }
    }
  }

  function hitTestDetection(clientX, clientY) {
    if (!state.imageBitmap || !state.showOverlays) return null;
    const rect = els.canvas.getBoundingClientRect();
    const imgX = (clientX - rect.left - state.panX) / state.zoom;
    const imgY = (clientY - rect.top - state.panY) / state.zoom;
    const visible = getFilteredDetections();
    const area = (d) => d.width * d.height;
    const hits = visible.filter(
      ({ bbox: [x1, y1, x2, y2] }) =>
        imgX >= x1 && imgX <= x2 && imgY >= y1 && imgY <= y2
    );
    return hits.sort((a, b) => area(a) - area(b))[0] ?? null;
  }

  function flashButtonLabel(btn, tempText) {
    const orig = btn.textContent;
    btn.textContent = tempText;
    setTimeout(() => {
      btn.textContent = orig;
    }, 1200);
  }

  function exportAnnotatedPng() {
    if (!state.imageBitmap) return;
    const offscreen = document.createElement("canvas");
    offscreen.width = state.imageWidth;
    offscreen.height = state.imageHeight;
    const offCtx = offscreen.getContext("2d");
    offCtx.drawImage(state.imageBitmap, 0, 0);
    drawDetectionsOntoContext(offCtx, 1, { exportMode: true });
    offscreen.toBlob((blob) => {
      if (!blob) return;
      const base = state.imageName.replace(/\.[^.]+$/, "");
      triggerDownload(blob, `${base}-annotated.png`);
      flashButtonLabel(els.exportPngBtn, "Saved");
    }, "image/png");
  }

  function csvCell(value) {
    if (typeof value === "number" && Number.isFinite(value) && value >= 0) {
      return String(value);
    }
    const str = String(value ?? "");
    const safe = /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
    return `"${safe.replace(/"/g, '""')}"`;
  }

  function exportCsv() {
    const visible = getFilteredDetections();
    const rows = [["id", "class_name", "confidence", "x1", "y1", "x2", "y2", "width_px", "height_px"]];
    for (const d of visible) {
      rows.push([
        csvCell(d.id),
        csvCell(d.class_name),
        csvCell(d.confidence),
        csvCell(d.bbox[0]),
        csvCell(d.bbox[1]),
        csvCell(d.bbox[2]),
        csvCell(d.bbox[3]),
        csvCell(d.width),
        csvCell(d.height),
      ]);
    }
    const blob = new Blob([rows.map((r) => r.join(",")).join("\n")], { type: "text/csv;charset=utf-8" });
    const base = state.imageName.replace(/\.[^.]+$/, "");
    triggerDownload(blob, `${base}-takeoff.csv`);
    flashButtonLabel(els.exportCsvBtn, "Saved");
  }

  function exportSummaryCsv() {
    const visible = getFilteredDetections();
    const totals = {};
    for (const d of visible) {
      totals[d.class_name] = (totals[d.class_name] || 0) + 1;
    }
    const summary = [
      ["class_name", "count"],
      ...Object.entries(totals).map(([name, n]) => [csvCell(name), n]),
    ];
    const blob = new Blob([summary.map((r) => r.join(",")).join("\n")], {
      type: "text/csv;charset=utf-8",
    });
    const base = state.imageName.replace(/\.[^.]+$/, "");
    triggerDownload(blob, `${base}-summary.csv`);
    if (els.exportSummaryBtn) {
      flashButtonLabel(els.exportSummaryBtn, "Saved");
    }
  }

  function exportJson() {
    const payload = {
      image: {
        filename: state.imageName,
        width: state.imageWidth,
        height: state.imageHeight,
      },
      inference_ms: state.inferenceMs,
      detections: getFilteredDetections().map(({ source_model: _m, ...rest }) => rest),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const base = state.imageName.replace(/\.[^.]+$/, "");
    triggerDownload(blob, `${base}-detections.json`);
    flashButtonLabel(els.exportJsonBtn, "Saved");
  }

  function triggerDownload(blob, filename) {
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function toggleOverlays() {
    if (!state.imageBitmap) return;
    state.showOverlays = !state.showOverlays;
    els.toggleOverlaysBtn.setAttribute("aria-pressed", String(state.showOverlays));
    els.tagOpacitySlider.disabled = !state.showOverlays;
    updateToolbarEnabledState();
    drawCanvas();
  }

  function toggleLabels() {
    if (!state.imageBitmap) return;
    state.showLabels = !state.showLabels;
    els.toggleLabelsBtn.setAttribute("aria-pressed", String(state.showLabels));
    drawCanvas();
  }

  els.tagOpacitySlider.addEventListener("input", () => {
    const pct = Number(els.tagOpacitySlider.value);
    state.tagOpacity = Math.max(0.15, Math.min(1, pct / 100));
    els.tagOpacityOutput.textContent = `${pct}%`;
    drawCanvas();
  });

  // Event wiring
  els.confSlider.addEventListener("input", () => {
    els.confOutput.textContent = Number(els.confSlider.value).toFixed(2);
    updateRerunHint();
  });
  els.iouSlider.addEventListener("input", () => {
    els.iouOutput.textContent = Number(els.iouSlider.value).toFixed(2);
    updateRerunHint();
  });
  els.tiledToggle.addEventListener("change", updateRerunHint);

  els.openImageBtn.addEventListener("click", () => els.imageFileInput.click());
  els.emptyUploadBtn.addEventListener("click", () => els.imageFileInput.click());
  els.imageFileInput.addEventListener("change", () => {
    const file = els.imageFileInput.files?.[0];
    if (file) loadImageFile(file);
    els.imageFileInput.value = "";
  });

  async function loadSampleDrawing(sampleId) {
    if (state.sampleAbortController) {
      state.sampleAbortController.abort();
    }
    const controller = new AbortController();
    state.sampleAbortController = controller;
    setBusy(true, "Loading sample blueprint...");
    try {
      let res = await fetch(`/api/sample-plan?sample=${encodeURIComponent(sampleId)}`, {
        signal: controller.signal,
      });
      let filename = sampleId;
      let mimeType = "image/jpeg";
      if (!res.ok) {
        res = await fetch("/api/sample-plan", { signal: controller.signal });
        filename = "sample-hvac-plan.png";
        mimeType = "image/png";
      }
      if (!res.ok) {
        throw new Error(`Server returned ${res.status}`);
      }
      const blob = await res.blob();
      const file = new File([blob], filename, { type: blob.type || mimeType });
      setBusy(false);
      await loadImageFile(file);
    } catch (err) {
      if (err.name === "AbortError") return;
      setBusy(false);
      setStatus(`Could not load sample plan: ${err.message}`, true);
    } finally {
      if (state.sampleAbortController === controller) {
        state.sampleAbortController = null;
      }
    }
  }

  els.loadSampleBtn.addEventListener("click", () => loadSampleDrawing("sample-floorplan-1.jpg"));
  if (els.loadSample2Btn) {
    els.loadSample2Btn.addEventListener("click", () => loadSampleDrawing("sample-floorplan-2.jpg"));
  }

  els.detectBtn.addEventListener("click", runDetection);
  els.toggleOverlaysBtn.addEventListener("click", toggleOverlays);
  els.toggleLabelsBtn.addEventListener("click", toggleLabels);

  function zoomBy(factor) {
    if (!state.imageBitmap) return;
    const rect = els.dropzone.getBoundingClientRect();
    const cx = rect.width / 2;
    const cy = rect.height / 2;
    const nextZoom = Math.max(0.1, Math.min(8, state.zoom * factor));
    state.panX = cx - ((cx - state.panX) / state.zoom) * nextZoom;
    state.panY = cy - ((cy - state.panY) / state.zoom) * nextZoom;
    state.zoom = nextZoom;
    updateZoomReadout();
    drawCanvas();
  }

  els.zoomInBtn.addEventListener("click", () => zoomBy(1.25));
  els.zoomOutBtn.addEventListener("click", () => zoomBy(0.8));
  els.zoomFitBtn.addEventListener("click", fitImageToStage);

  if (els.toggleAnnotationsBtn) {
    els.toggleAnnotationsBtn.addEventListener("click", () => {
      const anyVisible = Array.from(DEFAULT_HIDDEN_CLASSES).some((c) =>
        state.visibleClasses.has(c)
      );
      for (const cname of DEFAULT_HIDDEN_CLASSES) {
        if (anyVisible) {
          state.visibleClasses.delete(cname);
        } else {
          state.visibleClasses.add(cname);
        }
      }
      syncAnnotationsButtonState();
      renderClassLegend();
      renderDetectionsTable();
      updateHoverHud();
      drawCanvas();
    });
  }

  els.showAllClassesBtn.addEventListener("click", () => {
    resetVisibleClasses(true);
    renderClassLegend();
    renderDetectionsTable();
    updateHoverHud();
    drawCanvas();
  });

  els.hideAllClassesBtn.addEventListener("click", () => {
    state.visibleClasses.clear();
    syncAnnotationsButtonState();
    renderClassLegend();
    renderDetectionsTable();
    updateHoverHud();
    drawCanvas();
  });

  els.detectionFilter.addEventListener("input", () => {
    state.filterText = els.detectionFilter.value;
    renderDetectionsTable();
    drawCanvas();
  });

  els.exportPngBtn.addEventListener("click", exportAnnotatedPng);
  els.exportCsvBtn.addEventListener("click", exportCsv);
  if (els.exportSummaryBtn) {
    els.exportSummaryBtn.addEventListener("click", exportSummaryCsv);
  }
  els.exportJsonBtn.addEventListener("click", exportJson);

  // Drag-and-drop & paste
  els.dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    els.dropzone.classList.add("drag-over");
  });
  els.dropzone.addEventListener("dragleave", () => {
    els.dropzone.classList.remove("drag-over");
  });
  els.dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    els.dropzone.classList.remove("drag-over");
    const file = e.dataTransfer?.files?.[0];
    if (file && file.type.startsWith("image/")) {
      loadImageFile(file);
    }
  });

  window.addEventListener("paste", (e) => {
    const item = Array.from(e.clipboardData?.items || []).find((i) =>
      i.type.startsWith("image/")
    );
    if (item) {
      const file = item.getAsFile();
      if (file) loadImageFile(file);
    }
  });

  window.addEventListener("keydown", (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    if (
      e.target?.isContentEditable ||
      e.target?.closest?.("button, input, textarea, select, a, label")
    ) {
      return;
    }
    if (!state.imageBitmap) return;
    if (e.code === "Space") {
      e.preventDefault();
      toggleOverlays();
    } else if (e.key === "l" || e.key === "L") {
      toggleLabels();
    } else if (e.key === "f" || e.key === "F") {
      fitImageToStage();
    } else if (e.key === "Escape") {
      state.selectedId = null;
      renderDetectionsTable();
      updateHoverHud();
      drawCanvas();
    }
  });

  // Canvas pointer pan / wheel zoom / hit test
  els.canvas.addEventListener(
    "wheel",
    (e) => {
      if (!state.imageBitmap) return;
      e.preventDefault();
      const rect = els.canvas.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.12 : 0.89;
      const nextZoom = Math.max(0.1, Math.min(8, state.zoom * factor));
      state.panX = mx - ((mx - state.panX) / state.zoom) * nextZoom;
      state.panY = my - ((my - state.panY) / state.zoom) * nextZoom;
      state.zoom = nextZoom;
      updateZoomReadout();
      drawCanvas();
    },
    { passive: false }
  );

  els.canvas.addEventListener("pointerdown", (e) => {
    if (!state.imageBitmap) return;
    state.isPanning = true;
    state.didDrag = false;
    state.panStartX = e.clientX - state.panX;
    state.panStartY = e.clientY - state.panY;
    els.canvas.setPointerCapture(e.pointerId);
  });

  els.canvas.addEventListener("pointermove", (e) => {
    if (!state.imageBitmap) return;
    if (state.isPanning) {
      const nx = e.clientX - state.panStartX;
      const ny = e.clientY - state.panStartY;
      if (Math.abs(nx - state.panX) > 3 || Math.abs(ny - state.panY) > 3) {
        state.didDrag = true;
      }
      state.panX = nx;
      state.panY = ny;
      drawCanvas();
      return;
    }

    const hit = hitTestDetection(e.clientX, e.clientY);
    const nextHover = hit ? hit.id : null;
    if (nextHover !== state.hoveredId) {
      state.hoveredId = nextHover;
      els.canvas.style.cursor = nextHover ? "pointer" : "grab";
      updateHoverHud();
      drawCanvas();
    }
  });

  els.canvas.addEventListener("pointerup", (e) => {
    if (!state.isPanning) return;
    state.isPanning = false;
    if (els.canvas.hasPointerCapture(e.pointerId)) {
      els.canvas.releasePointerCapture(e.pointerId);
    }
    if (!state.didDrag) {
      const hit = hitTestDetection(e.clientX, e.clientY);
      state.selectedId = hit ? hit.id : null;
      renderDetectionsTable();
      updateHoverHud();
      drawCanvas();
      if (hit) {
        const row = els.detectionsTbody.querySelector(`tr[data-det-id="${hit.id}"]`);
        row?.scrollIntoView({ block: "nearest" });
      }
    }
  });

  new ResizeObserver(() => resizeCanvasToContainer()).observe(els.dropzone);

  // Initialize
  resizeCanvasToContainer();
  initEngineClasses();
})();

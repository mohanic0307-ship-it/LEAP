const sampleCase = `The contractor submitted an extension-of-time claim after owner-issued design changes and late drawing delivery. The pre-decision materials include correspondence, meeting minutes, supervision records, and schedule updates. Notice was submitted, but the evidence only partly quantifies critical-path delay days, and the record indicates mixed responsibility between owner coordination problems and contractor site organization.`;

let currentState = null;
let lastPrediction = null;

const $ = (selector) => document.querySelector(selector);
const fmt = (value, digits = 3) => Number(value || 0).toFixed(digits);
const pct = (value) => `${(Number(value || 0) * 100).toFixed(1)}%`;

function switchPage(page) {
  document.querySelectorAll(".nav-item").forEach((btn) => btn.classList.toggle("active", btn.dataset.page === page));
  document.querySelectorAll(".page").forEach((panel) => panel.classList.toggle("active", panel.id === `page-${page}`));
  if (location.hash.slice(1) !== page) {
    history.replaceState(null, "", `#${page}`);
  }
}

function barRow(name, value, tone = "") {
  return `
    <div class="bar-row">
      <span class="bar-name">${name}</span>
      <div class="bar-track"><div class="bar-fill ${tone}" style="--value:${Number(value || 0)}"></div></div>
      <strong>${fmt(value)}</strong>
    </div>
  `;
}

async function loadState() {
  const response = await fetch("/api/state");
  currentState = await response.json();
  const report = currentState.report?.test || {};
  $("#versionText").textContent = currentState.version || "calibration_v1";
  $("#metricAccuracy").textContent = fmt(report.accuracy);
  $("#metricThreshold").textContent = fmt(currentState.threshold);
  $("#metricCoverage").textContent = pct(report.coverage);
  $("#metricReviewRate").textContent = pct(report.review_rate);
  renderCandidateRows(currentState.threshold_candidates_tail || []);
  renderUpdateLog(currentState.update_log || []);
}

function renderCandidateRows(rows) {
  $("#candidateRows").innerHTML = rows
    .map((row) => `
      <tr>
        <td>${fmt(row.threshold)}</td>
        <td>${pct(row.coverage)}</td>
        <td>${fmt(row.selective_accuracy)}</td>
        <td>${fmt(row.wilson_lcb_95)}</td>
        <td>${row.feasible ? "yes" : "no"}</td>
      </tr>
    `)
    .join("");
}

function renderUpdateLog(items) {
  $("#updateLog").innerHTML = items
    .slice()
    .reverse()
    .map((item) => `
      <article class="log-item">
        <strong>${item.version || "pending"}</strong>
        <p>${item.date || ""}</p>
        <p>${item.event || ""}</p>
        <p>${item.policy || item.verified_pool_policy || ""}</p>
      </article>
    `)
    .join("");
}

async function runPrediction() {
  const caseFacts = $("#caseFacts").value.trim();
  const response = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ case_facts: caseFacts }),
  });
  lastPrediction = await response.json();
  renderPrediction(lastPrediction);
}

function renderPrediction(result) {
  $("#confidenceValue").textContent = fmt(result.confidence);
  $("#confidenceRing").style.setProperty("--value", result.confidence);
  $("#predLabel").textContent = result.pred_label || "-";
  $("#triageDecision").textContent = result.triage_decision || "Waiting";
  $("#triageDecision").className = `triage-pill ${result.triage_decision === "preliminary_screening" ? "screening" : ""}`;

  const scoreItems = Object.entries(result.label_scores || {});
  $("#labelScores").innerHTML = scoreItems
    .map(([label, value]) => barRow(label, value, label === "not_support" ? "red" : label === "partial_support" ? "orange" : ""))
    .join("");

  const viewOrder = ["base", "legal", "engineering"];
  $("#viewScores").innerHTML = viewOrder
    .filter((view) => result.views && result.views[view])
    .map((view) => {
      const scores = result.views[view];
      const topLabel = Object.entries(scores).sort((a, b) => b[1] - a[1])[0];
      return `
        <article class="view-card">
          <strong>${view === "base" ? "Base LoRA" : view === "legal" ? "Legal View" : "Engineering View"}</strong>
          <p>Top label: <span class="label-pill">${topLabel[0]} (${fmt(topLabel[1])})</span></p>
          ${Object.entries(scores).map(([label, value]) => barRow(label, value, label === "partial_support" ? "orange" : label === "not_support" ? "red" : "")).join("")}
        </article>
      `;
    })
    .join("");

  renderEvidence(result.evidence_blocks || []);
}

function renderEvidence(blocks) {
  $("#evidenceBlocks").innerHTML = blocks
    .map((block) => `
      <article class="evidence-card">
        <strong>${block.role}</strong>
        <div class="evidence-meta">
          <span>${block.case_id}</span>
          <span>${block.span_id}</span>
          <span>sim=${fmt(block.similarity)}</span>
          <span>${block.source_type}</span>
        </div>
        <p>${block.text}</p>
      </article>
    `)
    .join("");
}

async function submitRecalibration(event) {
  event.preventDefault();
  const formData = new FormData(event.target);
  $("#recalibrationSummary").textContent = "Running offline recalibration...";
  const response = await fetch("/api/recalibrate", { method: "POST", body: formData });
  const payload = await response.json();
  $("#recalibrationSummary").textContent = JSON.stringify(payload, null, 2);
  await loadState();
}

async function submitVerifiedUpload(event) {
  event.preventDefault();
  const formData = new FormData(event.target);
  $("#uploadSummary").textContent = "Queuing verified case file...";
  const response = await fetch("/api/upload_verified", { method: "POST", body: formData });
  const payload = await response.json();
  $("#uploadSummary").textContent = JSON.stringify(payload, null, 2);
  await loadState();
}

function init() {
  document.querySelectorAll(".nav-item").forEach((btn) => {
    btn.addEventListener("click", () => switchPage(btn.dataset.page));
  });
  $("#caseFacts").value = sampleCase;
  $("#runPrediction").addEventListener("click", runPrediction);
  $("#recalibrateForm").addEventListener("submit", submitRecalibration);
  $("#verifiedUploadForm").addEventListener("submit", submitVerifiedUpload);
  const initialPage = location.hash.slice(1);
  if (initialPage && document.querySelector(`[data-page="${initialPage}"]`)) {
    switchPage(initialPage);
  }
  window.addEventListener("hashchange", () => {
    const page = location.hash.slice(1);
    if (page && document.querySelector(`[data-page="${page}"]`)) switchPage(page);
  });
  loadState().then(runPrediction);
}

init();

"use strict";

const $ = (id) => document.getElementById(id);
const COLORS = { normal: "#3b82f6", anomaly: "#ef4444", missed: "#f59e0b" };

const state = { file: null, result: null, features: null, controller: null, timer: null };

// ---------- helpers ----------
const setStatus = (msg, isError = false) => {
  const el = $("status");
  el.textContent = msg;
  el.classList.toggle("error", isError);
};

const debounce = (fn, ms) => (...a) => { clearTimeout(state.timer); state.timer = setTimeout(() => fn(...a), ms); };

function buildForm() {
  const form = new FormData();
  if (state.file) form.append("file", state.file);
  else form.append("sample", $("sample").value);
  form.append("contamination", $("contamination").value);
  form.append("n_estimators", $("n_estimators").value);
  if (state.features) form.append("features", state.features.join(","));
  return form;
}

// ---------- API ----------
async function runDetection() {
  if (!state.file && !$("sample").value) return;
  state.controller?.abort();                       // drop stale in-flight request
  state.controller = new AbortController();
  setStatus("Running Isolation Forest…");
  try {
    const res = await fetch("/api/detect", { method: "POST", body: buildForm(), signal: state.controller.signal });
    const body = await res.json();
    if (!res.ok) throw new Error(body.error || "Request failed");
    state.result = body;
    if (!state.features) state.features = body.features;
    renderControls(body);
    render(body);
    setStatus(`Done: ${body.n_anomalies} of ${body.n_rows} points flagged as anomalies.`);
  } catch (err) {
    if (err.name !== "AbortError") setStatus(err.message, true);
  }
}
const runDebounced = debounce(runDetection, 250);

// ---------- rendering ----------
function renderControls(r) {
  const fill = (id, keep) => {
    const sel = $(id);
    if (sel.options.length === r.features.length && keep) return;   // preserve user choice
    const prev = sel.value;
    sel.innerHTML = r.features.map((c) => `<option>${c}</option>`).join("");
    if (r.features.includes(prev)) sel.value = prev;
  };
  fill("x-axis", false); fill("y-axis", false);
  if (!$("x-axis").dataset.init) {
    $("x-axis").value = r.features[0];
    $("y-axis").value = r.features[1];
    $("x-axis").dataset.init = "1";
  }
  $("features").innerHTML = r.columns.map((c) =>
    `<label><input type="checkbox" value="${c}" ${r.features.includes(c) ? "checked" : ""}> ${c}</label>`).join("");
}

function render(r) {
  $("stats").hidden = false;
  $("stat-rows").textContent = r.n_rows;
  $("stat-anoms").textContent = r.n_anomalies;
  $("stat-pct").textContent = `${((100 * r.n_anomalies) / r.n_rows).toFixed(1)}%`;
  drawEval(r); drawScatter(r); drawHistogram(r); drawTable(r);
}

const reason = (r, i) => (r.explanations[i] || [])
  .map((e) => `${e.feature} ${e.z > 0 ? "↑" : "↓"} ${Math.abs(e.z).toFixed(1)}σ`).join(", ");

function hoverText(r, i) {
  let text = `Row ${i}<br>Score: ${r.scores[i].toFixed(3)}`;
  if (r.labels[i] && reason(r, i)) text += `<br>Why: ${reason(r, i)}`;
  if (r.truth) text += `<br>Actual: ${r.truth[i] ? "anomaly" : "normal"}`;
  return text;
}

function drawScatter(r) {
  const xc = $("x-axis").value, yc = $("y-axis").value;
  const missed = (i) => r.truth && r.truth[i] === 1 && r.labels[i] === 0;
  const groups = [
    ["Normal", COLORS.normal, 7, 0.55, "circle", (i) => !r.labels[i] && !missed(i)],
    ["Anomaly", COLORS.anomaly, 11, 0.95, "circle", (i) => r.labels[i] === 1],
  ];
  if (r.truth) groups.push(["Missed anomaly", COLORS.missed, 11, 0.95, "diamond", missed]);

  const traces = groups.map(([name, color, size, opacity, symbol, test]) => {
    const idx = r.labels.map((_, i) => i).filter(test);
    return {
      type: "scattergl", mode: "markers", name,
      x: idx.map((i) => r.data[xc][i]), y: idx.map((i) => r.data[yc][i]),
      text: idx.map((i) => hoverText(r, i)), hoverinfo: "text",
      marker: { color, size, opacity, symbol, line: name === "Normal" ? undefined : { width: 1, color: "#fff" } },
    };
  });
  Plotly.react("scatter", traces, {
    title: "Detected anomalies", xaxis: { title: xc }, yaxis: { title: yc },
    margin: { t: 40, r: 10 }, legend: { orientation: "h", y: -0.2 },
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: getComputedStyle(document.body).color },
  }, { responsive: true });
}

function drawEval(r) {
  const el = $("eval");
  el.hidden = !r.evaluation;
  if (!r.evaluation) return;
  const e = r.evaluation;
  const pct = (v) => `${(100 * v).toFixed(1)}%`;
  const cells = [["Precision", pct(e.precision)], ["Recall", pct(e.recall)], ["F1 score", pct(e.f1)],
                 ["ROC AUC", e.roc_auc == null ? "n/a" : e.roc_auc.toFixed(3)]];
  el.innerHTML = `<h2>Accuracy vs. ground truth (<code>is_anomaly</code> column)</h2>
    <div class="stats">${cells.map(([k, v]) => `<div><span>${v}</span>${k}</div>`).join("")}</div>
    <small>Caught ${e.tp} of ${e.tp + e.fn} true anomalies with ${e.fp} false alarms.
    Orange diamonds in the scatter plot are anomalies the model missed.</small>`;
}

function drawHistogram(r) {
  Plotly.react("histogram", [{ type: "histogram", x: r.scores, nbinsx: 40, marker: { color: COLORS.normal } }], {
    title: "Anomaly score distribution (higher = more anomalous)",
    xaxis: { title: "Anomaly score" }, yaxis: { title: "Count" }, margin: { t: 40, r: 10 },
    shapes: [{ type: "line", x0: r.threshold, x1: r.threshold, yref: "paper", y0: 0, y1: 1,
               line: { color: COLORS.anomaly, dash: "dash", width: 2 } }],
    annotations: [{ x: r.threshold, y: 1, yref: "paper", text: "threshold", showarrow: false, xanchor: "left",
                    font: { color: COLORS.anomaly } }],
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: getComputedStyle(document.body).color },
  }, { responsive: true });
}

function drawTable(r) {
  const rows = r.scores.map((s, i) => [i, s]).filter(([i]) => r.labels[i]).sort((a, b) => b[1] - a[1]).slice(0, 50);
  const head = `<tr><th>Row</th><th>Score</th>${r.features.map((c) => `<th>${c}</th>`).join("")}<th class="why">Why flagged</th></tr>`;
  const body = rows.map(([i, s]) =>
    `<tr><td>${i}</td><td>${s.toFixed(3)}</td>${r.features.map((c) => `<td>${r.data[c][i]}</td>`).join("")}<td class="why">${reason(r, i)}</td></tr>`).join("");
  $("table").innerHTML = head + body;
  $("table-wrap").hidden = false;
}

function downloadCsv() {
  const r = state.result;
  const lines = [[...r.columns, "anomaly_score", "is_anomaly"].join(",")];
  r.scores.forEach((s, i) => lines.push([...r.columns.map((c) => r.data[c][i]), s, r.labels[i]].join(",")));
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" })), download: "anomaly_results.csv" });
  a.click(); URL.revokeObjectURL(a.href);
}

// ---------- events ----------
function resetDataset() { state.features = null; $("x-axis").dataset.init = ""; $("x-axis").innerHTML = ""; $("y-axis").innerHTML = ""; }

$("sample").addEventListener("change", () => { state.file = null; $("file").value = ""; resetDataset(); runDetection(); });
$("file").addEventListener("change", (e) => {
  state.file = e.target.files[0] || null;
  if (state.file) { $("sample").value = ""; resetDataset(); runDetection(); }
});
for (const id of ["contamination", "n_estimators"]) {
  $(id).addEventListener("input", () => { $(`${id}-val`).textContent = $(id).value; runDebounced(); });
}
$("features").addEventListener("change", () => {
  state.features = [...$("features").querySelectorAll("input:checked")].map((i) => i.value);
  if (state.features.length < 2) return setStatus("Select at least two features.", true);
  $("x-axis").innerHTML = ""; $("y-axis").innerHTML = ""; $("x-axis").dataset.init = "";
  runDetection();
});
for (const id of ["x-axis", "y-axis"]) $(id).addEventListener("change", () => state.result && drawScatter(state.result));
$("download").addEventListener("click", downloadCsv);

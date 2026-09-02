// ---------------------------------------------------------------------
// Tabs
// ---------------------------------------------------------------------
const tabs = document.querySelectorAll(".eval-tab");
const panels = document.querySelectorAll(".eval-tab-panel");

tabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    tabs.forEach((t) => t.classList.remove("active"));
    panels.forEach((p) => p.classList.remove("active"));
    tab.classList.add("active");
    document.getElementById("tab-" + tab.dataset.tab).classList.add("active");
  });
});

// ---------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------
function escapeHtml(str) {
  const div = document.createElement("div");
  div.textContent = str == null ? "" : String(str);
  return div.innerHTML;
}

function fmtMs(ms) {
  if (ms == null) return "—";
  return ms >= 1000 ? (ms / 1000).toFixed(2) + "s" : Math.round(ms) + "ms";
}

function fmtPct(fraction) {
  if (fraction == null) return "—";
  return Math.round(fraction * 100) + "%";
}

function fmtTime(isoString) {
  if (!isoString) return "—";
  try {
    const d = new Date(isoString);
    return d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  } catch {
    return isoString;
  }
}

function truncate(str, n) {
  if (!str) return "";
  return str.length > n ? str.slice(0, n - 1) + "…" : str;
}

// ---------------------------------------------------------------------
// Metrics + live traces
// ---------------------------------------------------------------------
async function loadSummary() {
  try {
    const resp = await fetch("/api/eval/summary");
    const data = await resp.json();

    document.getElementById("metric-total-traces").textContent = data.total_traces;
    document.getElementById("metric-avg-latency").textContent = fmtMs(data.avg_latency_ms);
    document.getElementById("metric-p95-latency").textContent = fmtMs(data.p95_latency_ms);
    document.getElementById("metric-grounded-rate").textContent = fmtPct(data.grounded_rate);
    document.getElementById("metric-avg-citations").textContent = data.avg_citations.toFixed(2);
    document.getElementById("metric-zero-citation").textContent = data.zero_citation_count;

    const tbody = document.getElementById("traces-tbody");
    if (!data.recent_traces || data.recent_traces.length === 0) {
      tbody.innerHTML = `<tr><td colspan="8" class="empty-row">No traces yet — chat with a video to generate some.</td></tr>`;
      return;
    }
    tbody.innerHTML = data.recent_traces
      .map(
        (t) => `
      <tr>
        <td>${fmtTime(t.created_at)}</td>
        <td class="cell-ellipsis" title="${escapeHtml(t.video_id)}">${escapeHtml(t.video_id)}</td>
        <td class="cell-ellipsis" title="${escapeHtml(t.question)}">${escapeHtml(truncate(t.question, 60))}</td>
        <td>${t.grounded ? '<span class="pill-yes">Yes</span>' : '<span class="pill-no">No</span>'}</td>
        <td>${t.citation_count}</td>
        <td>${t.retrieved_count}</td>
        <td>${fmtMs(t.latency_ms)}</td>
        <td>${escapeHtml(t.source)}</td>
      </tr>`
      )
      .join("");
  } catch (err) {
    console.error("Failed to load summary:", err);
  }
}

document.getElementById("refresh-traces-btn").addEventListener("click", loadSummary);

// ---------------------------------------------------------------------
// Golden dataset
// ---------------------------------------------------------------------
async function loadCachedVideos() {
  const select = document.getElementById("example-video-id");
  try {
    const resp = await fetch("/api/eval/cached_videos");
    const videos = await resp.json();
    select.innerHTML = '<option value="">Select a cached video…</option>' +
      videos.map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`).join("");
    if (videos.length === 0) {
      select.innerHTML = '<option value="">No cached videos — load one in the chat first</option>';
    }
  } catch (err) {
    console.error("Failed to load cached videos:", err);
  }
}

async function loadDataset() {
  try {
    const resp = await fetch("/api/eval/examples");
    const examples = await resp.json();

    document.getElementById("dataset-count").textContent = examples.length;

    const tbody = document.getElementById("dataset-tbody");
    if (examples.length === 0) {
      tbody.innerHTML = `<tr><td colspan="4" class="empty-row">No golden questions yet — add one above.</td></tr>`;
      return;
    }
    tbody.innerHTML = examples
      .map(
        (ex) => `
      <tr>
        <td class="cell-ellipsis" title="${escapeHtml(ex.video_id)}">${escapeHtml(ex.video_id)}</td>
        <td>${escapeHtml(ex.question)}</td>
        <td>${escapeHtml(ex.expected_keywords) || "<em>(none)</em>"}</td>
        <td>
          <button class="delete-example-btn" data-id="${ex.id}" title="Delete">
            <i class="fa-solid fa-trash"></i>
          </button>
        </td>
      </tr>`
      )
      .join("");

    tbody.querySelectorAll(".delete-example-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        await fetch(`/api/eval/examples/${btn.dataset.id}`, { method: "DELETE" });
        loadDataset();
      });
    });
  } catch (err) {
    console.error("Failed to load dataset:", err);
  }
}

document.getElementById("add-example-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const statusEl = document.getElementById("add-example-status");
  const video_id = document.getElementById("example-video-id").value;
  const question = document.getElementById("example-question").value.trim();
  const expected_keywords = document.getElementById("example-keywords").value.trim();

  if (!video_id) {
    statusEl.className = "add-example-status status-error";
    statusEl.textContent = "Select a cached video first.";
    return;
  }

  try {
    const resp = await fetch("/api/eval/examples", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_id, question, expected_keywords }),
    });
    const data = await resp.json();
    if (!resp.ok) {
      statusEl.className = "add-example-status status-error";
      statusEl.textContent = data.error || "Failed to add example.";
      return;
    }
    statusEl.className = "add-example-status status-success";
    statusEl.textContent = "Added.";
    document.getElementById("example-question").value = "";
    document.getElementById("example-keywords").value = "";
    loadDataset();
  } catch (err) {
    statusEl.className = "add-example-status status-error";
    statusEl.textContent = "Network error: " + err.message;
  }
});

// ---------------------------------------------------------------------
// Evaluation runs
// ---------------------------------------------------------------------
function fmtJudge(faithfulness, relevance) {
  if (faithfulness == null && relevance == null) return "—";
  return `${faithfulness ?? "—"}/${relevance ?? "—"}`;
}

async function loadRuns() {
  try {
    const resp = await fetch("/api/eval/runs");
    const runs = await resp.json();

    const tbody = document.getElementById("runs-tbody");
    if (runs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-row">No evaluation runs yet.</td></tr>`;
      return;
    }
    tbody.innerHTML = runs
      .map((r) => {
        const scored = r.total_examples - r.skipped;
        const passRate = scored > 0 ? r.passed / scored : 0;
        return `
      <tr class="run-row" data-run-id="${r.id}" style="cursor:pointer">
        <td>${fmtTime(r.created_at)}</td>
        <td>${r.passed}/${scored} (${fmtPct(passRate)})</td>
        <td>${fmtPct(r.grounded_rate)}</td>
        <td>${r.avg_citations.toFixed(2)}</td>
        <td title="Faithfulness / Relevance, 1-5 scale, LLM-judged">${fmtJudge(r.avg_judge_faithfulness, r.avg_judge_relevance)}</td>
        <td>${fmtMs(r.avg_latency_ms)}</td>
        <td>${r.skipped}</td>
      </tr>`;
      })
      .join("");

    tbody.querySelectorAll(".run-row").forEach((row) => {
      row.addEventListener("click", () => showRunDetail(row.dataset.runId));
    });
  } catch (err) {
    console.error("Failed to load runs:", err);
  }
}

async function showRunDetail(runId) {
  const card = document.getElementById("run-detail-card");
  const tbody = document.getElementById("run-detail-tbody");
  document.getElementById("run-detail-id").textContent = runId;
  card.style.display = "block";
  tbody.innerHTML = `<tr><td colspan="7" class="empty-row">Loading…</td></tr>`;
  card.scrollIntoView({ behavior: "smooth", block: "nearest" });

  try {
    const resp = await fetch(`/api/eval/runs/${runId}`);
    const data = await resp.json();
    if (!resp.ok) {
      tbody.innerHTML = `<tr><td colspan="7" class="empty-row">${escapeHtml(data.error || "Failed to load.")}</td></tr>`;
      return;
    }

    tbody.innerHTML = data.results
      .map((r) => {
        let resultCell;
        if (r.skipped) {
          resultCell = `<span class="pill-skip" title="${escapeHtml(r.skip_reason || "")}">Skipped</span>`;
        } else if (r.passed) {
          resultCell = `<span class="pill-yes">Pass</span>`;
        } else {
          resultCell = `<span class="pill-no">Fail</span>`;
        }
        const judgeCell = r.judge_error
          ? `<span class="pill-skip" title="${escapeHtml(r.judge_error)}">n/a</span>`
          : `<span title="${escapeHtml(r.judge_reasoning || "")}">${fmtJudge(r.judge_faithfulness, r.judge_relevance)}</span>`;
        return `
      <tr>
        <td>${resultCell}</td>
        <td class="cell-ellipsis" title="${escapeHtml(r.question)}">${escapeHtml(r.question)}</td>
        <td class="cell-ellipsis" title="${escapeHtml(r.answer)}">${escapeHtml(truncate(r.answer, 90))}</td>
        <td>${r.skipped ? "—" : r.keyword_hit ? '<span class="pill-yes">Yes</span>' : '<span class="pill-no">No</span>'}</td>
        <td>${r.citation_count}</td>
        <td>${r.skipped ? "—" : judgeCell}</td>
        <td>${fmtMs(r.latency_ms)}</td>
      </tr>`;
      })
      .join("");
  } catch (err) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty-row">Network error: ${escapeHtml(err.message)}</td></tr>`;
  }
}

document.getElementById("run-eval-btn").addEventListener("click", async () => {
  const btn = document.getElementById("run-eval-btn");
  const originalHtml = btn.innerHTML;
  btn.disabled = true;
  btn.innerHTML = `<span class="spinner-border spinner-border-sm"></span> Running...`;

  try {
    const resp = await fetch("/api/eval/run", { method: "POST" });
    const data = await resp.json();
    if (!resp.ok) {
      alert(data.error || "Evaluation run failed.");
      return;
    }
    await loadRuns();
    await loadSummary();
    // Jump to the runs tab and show the just-completed run's detail
    document.querySelector('.eval-tab[data-tab="runs"]').click();
    showRunDetail(data.run_id);
  } catch (err) {
    alert("Network error: " + err.message);
  } finally {
    btn.disabled = false;
    btn.innerHTML = originalHtml;
  }
});

// ---------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------
loadSummary();
loadCachedVideos();
loadDataset();
loadRuns();

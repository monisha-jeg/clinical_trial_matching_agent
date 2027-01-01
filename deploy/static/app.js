// Frontend controller for the Clinical Trial Matching Agent web UI.
// Talks to deploy/web_app.py via fetch() and reads live SSE updates during matching runs.

const state = {
  samples: [],
  currentPayload: null,
  activeFilter: "all",
  expandedTrials: new Set(),
  isRunning: false,
};

// DOM references
const sampleSelect = document.getElementById("sample-select");
const patientNoteInput = document.getElementById("patient-note");
const useFilterInput = document.getElementById("use-filter");
const candidateCountInput = document.getElementById("candidate-count");
const judgeCountInput = document.getElementById("judge-count");
const matchBtn = document.getElementById("match-btn");
const clearBtn = document.getElementById("clear-btn");
const refreshThreadsBtn = document.getElementById("refresh-threads-btn");
const threadsList = document.getElementById("threads-list");
const threadBadge = document.getElementById("thread-badge");
const errorBanner = document.getElementById("error-banner");
const pipelineCard = document.getElementById("pipeline-card");
const pipelineStatusText = document.getElementById("pipeline-status-text");
const judgeStepLabel = document.getElementById("judge-step-label");
const contextCard = document.getElementById("context-card");
const factsSummary = document.getElementById("facts-summary");
const queriesList = document.getElementById("queries-list");
const emptyState = document.getElementById("empty-state");
const resultsSection = document.getElementById("results-section");
const trialsList = document.getElementById("trials-list");
const toggleAllBtn = document.getElementById("toggle-all-btn");

// Escape untrusted text before inserting into HTML templates
function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = text ?? "";
  return div.innerHTML;
}

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function setThreadBadge(threadId) {
  if (!threadId) {
    threadBadge.classList.add("hidden");
    return;
  }
  threadBadge.textContent = `thread: ${threadId}`;
  threadBadge.classList.remove("hidden");
}

// ---- Pipeline Stepper Helpers ----

const STEP_ORDER = [
  "extract_facts",
  "plan_queries",
  "search_trials",
  "judge_criteria",
  "rank_trials",
];

function resetStepper() {
  pipelineCard.classList.remove("hidden");
  judgeStepLabel.textContent = "Judge Criteria";
  for (const stepEl of document.querySelectorAll(".step")) {
    stepEl.classList.remove("active", "done");
  }
}

function setStepStatus(stepName, status) {
  const stepEl = document.querySelector(`.step[data-step="${stepName}"]`);
  if (!stepEl) return;
  stepEl.classList.remove("active", "done");
  if (status) {
    stepEl.classList.add(status);
  }
}

function markAllStepsDone() {
  for (const stepName of STEP_ORDER) {
    setStepStatus(stepName, "done");
  }
}

// ---- Rendering: Extracted Facts & Queries ----

function renderFacts(facts) {
  if (!facts) {
    factsSummary.innerHTML = `<p class="empty-muted">No facts extracted.</p>`;
    return;
  }

  const ageText = facts.age_years !== null && facts.age_years !== undefined
    ? `${facts.age_years} yrs`
    : "Not stated";
  const sexText = facts.sex ? facts.sex : "Not stated";

  const conditionChips = (facts.conditions || []).length
    ? facts.conditions.map((c) => `<span class="chip">${escapeHtml(c)}</span>`).join("")
    : `<span class="empty-muted">None listed</span>`;

  const medChips = (facts.medications || []).length
    ? facts.medications.map((m) => `<span class="chip">${escapeHtml(m)}</span>`).join("")
    : `<span class="empty-muted">None listed</span>`;

  factsSummary.innerHTML = `
    <div class="fact-row">
      <span class="fact-key">Demographics:</span>
      <span class="chip">Age: ${escapeHtml(ageText)}</span>
      <span class="chip">Sex: ${escapeHtml(sexText)}</span>
    </div>
    <div class="fact-row">
      <span class="fact-key">Conditions:</span>
      ${conditionChips}
    </div>
    <div class="fact-row">
      <span class="fact-key">Medications:</span>
      ${medChips}
    </div>
  `;
  contextCard.classList.remove("hidden");
}

function renderQueries(queries) {
  if (!queries || queries.length === 0) {
    queriesList.innerHTML = `<p class="empty-muted">No queries planned.</p>`;
    return;
  }
  queriesList.innerHTML = queries
    .map((q) => `<span class="chip chip-query">${escapeHtml(q)}</span>`)
    .join("");
  contextCard.classList.remove("hidden");
}

// ---- Rendering: Trial Cards & Criterion Verdicts ----

function formatStatusLabel(status) {
  if (status === "possible") return "Possible";
  if (status === "ruled_out") return "Ruled Out";
  return "Not Judged";
}

function formatVerdictLabel(verdict) {
  if (verdict === "eligible") return "Eligible";
  if (verdict === "not_eligible") return "Not Eligible";
  return "Needs Info";
}

// Sort verdicts so disqualifying criteria show first, then needs_info, then eligible
function sortVerdictsForDisplay(verdicts) {
  const priority = { not_eligible: 0, needs_info: 1, eligible: 2 };
  return [...verdicts].sort((a, b) => (priority[a.verdict] ?? 3) - (priority[b.verdict] ?? 3));
}

function renderResults(payload) {
  state.currentPayload = payload;
  emptyState.classList.add("hidden");
  resultsSection.classList.remove("hidden");
  setThreadBadge(payload.thread_id);
  renderFacts(payload.facts);
  renderQueries(payload.queries);

  const trials = payload.trials || [];
  const counts = { all: trials.length, possible: 0, not_judged: 0, ruled_out: 0 };
  for (const trial of trials) {
    if (counts[trial.status] !== undefined) {
      counts[trial.status] += 1;
    }
  }

  document.getElementById("count-all").textContent = String(counts.all);
  document.getElementById("count-possible").textContent = String(counts.possible);
  document.getElementById("count-not_judged").textContent = String(counts.not_judged);
  document.getElementById("count-ruled_out").textContent = String(counts.ruled_out);

  renderTrialCards();
}

function renderTrialCards() {
  if (!state.currentPayload) return;
  const allTrials = state.currentPayload.trials || [];
  const visibleTrials = state.activeFilter === "all"
    ? allTrials
    : allTrials.filter((t) => t.status === state.activeFilter);

  if (visibleTrials.length === 0) {
    trialsList.innerHTML = `<div class="card"><p class="empty-muted">No trials in this category.</p></div>`;
    return;
  }

  trialsList.innerHTML = visibleTrials
    .map((trial) => {
      const isExpanded = state.expandedTrials.has(trial.nct_id);
      const sortedVerdicts = sortVerdictsForDisplay(trial.verdicts || []);
      const verdictRowsHtml = sortedVerdicts.length
        ? sortedVerdicts
            .map(
              (v) => `
              <div class="verdict-row verdict-${escapeHtml(v.verdict)}">
                <div class="verdict-row-top">
                  <div class="verdict-tags">
                    <span class="badge badge-${escapeHtml(v.verdict)}">${formatVerdictLabel(v.verdict)}</span>
                    <span class="section-tag">${escapeHtml(v.section)}</span>
                  </div>
                  <span class="confidence-text">confidence ${Math.round((v.confidence ?? 0) * 100)}%</span>
                </div>
                <p class="criterion-quote">${escapeHtml(v.criterion_quote)}</p>
                <p class="criterion-rationale">${escapeHtml(v.rationale)}</p>
              </div>
            `
            )
            .join("")
        : `<p class="empty-muted">No criteria were judged for this trial.</p>`;

      const summaryHtml = trial.summary
        ? `<p class="trial-summary">${escapeHtml(trial.summary)}</p>`
        : "";

      return `
        <article class="trial-card status-${escapeHtml(trial.status)}" data-nct="${escapeHtml(trial.nct_id)}">
          <div class="trial-header" data-toggle-nct="${escapeHtml(trial.nct_id)}">
            <div class="trial-main">
              <div class="trial-meta-row">
                <span class="rank-pill">#${trial.rank}</span>
                <a
                  class="nct-link"
                  href="https://clinicaltrials.gov/study/${encodeURIComponent(trial.nct_id)}"
                  target="_blank"
                  rel="noopener noreferrer"
                >${escapeHtml(trial.nct_id)}</a>
                <span class="badge badge-${escapeHtml(trial.status)}">${formatStatusLabel(trial.status)}</span>
                <span class="demo-pill">Ages ${escapeHtml(trial.min_age)} to ${escapeHtml(trial.max_age)} · Sex: ${escapeHtml(trial.sex)}</span>
              </div>
              <h3 class="trial-title">${escapeHtml(trial.title)}</h3>
              <div class="verdict-counts">
                <span class="badge badge-eligible">${trial.eligible_count} eligible</span>
                <span class="badge badge-not_eligible">${trial.not_eligible_count} not eligible</span>
                <span class="badge badge-needs_info">${trial.needs_info_count} need info</span>
              </div>
            </div>
            <span class="expand-chevron">${isExpanded ? "▲ Hide" : "▼ Criteria"}</span>
          </div>
          <div class="trial-body ${isExpanded ? "" : "hidden"}">
            ${summaryHtml}
            <div class="verdicts-list">${verdictRowsHtml}</div>
          </div>
        </article>
      `;
    })
    .join("");

  // Attach expand/collapse handlers without blocking ClinicalTrials.gov link clicks
  for (const header of trialsList.querySelectorAll(".trial-header")) {
    header.addEventListener("click", (event) => {
      if (event.target.closest("a")) return;
      const nctId = header.getAttribute("data-toggle-nct");
      if (state.expandedTrials.has(nctId)) {
        state.expandedTrials.delete(nctId);
      } else {
        state.expandedTrials.add(nctId);
      }
      renderTrialCards();
    });
  }

  const allExpanded = visibleTrials.length > 0 && visibleTrials.every((t) => state.expandedTrials.has(t.nct_id));
  toggleAllBtn.textContent = allExpanded ? "Collapse all" : "Expand all";
}

// ---- API Calls: Samples & Saved Checkpoints ----

async function loadSamples() {
  try {
    const response = await fetch("/api/patients");
    if (!response.ok) return;
    state.samples = await response.json();

    const byYear = new Map();
    for (const sample of state.samples) {
      if (!byYear.has(sample.year)) byYear.set(sample.year, []);
      byYear.get(sample.year).push(sample);
    }

    for (const [year, items] of byYear.entries()) {
      const group = document.createElement("optgroup");
      group.label = `TREC ${year} (${items.length} patients)`;
      for (const sample of items) {
        const option = document.createElement("option");
        option.value = sample.patient_id;
        option.textContent = `${sample.patient_id} — ${sample.preview}`;
        group.appendChild(option);
      }
      sampleSelect.appendChild(group);
    }
  } catch (err) {
    console.error("Failed to load sample patients:", err);
  }
}

async function loadThreads(activeThreadId = null) {
  try {
    const response = await fetch("/api/threads");
    if (!response.ok) return;
    const threads = await response.json();

    if (threads.length === 0) {
      threadsList.innerHTML = `<p class="empty-muted">No saved runs yet.</p>`;
      return;
    }

    threadsList.innerHTML = threads
      .map(
        (t) => `
        <button
          type="button"
          class="thread-item ${t.thread_id === activeThreadId ? "active" : ""}"
          data-thread-id="${escapeHtml(t.thread_id)}"
        >
          <div class="thread-item-top">
            <span class="thread-id-text">${escapeHtml(t.thread_id)}</span>
            <span class="thread-stats">${t.possible_count}/${t.trial_count} possible</span>
          </div>
          <div class="thread-preview">${escapeHtml(t.patient_preview)}</div>
        </button>
      `
      )
      .join("");

    for (const btn of threadsList.querySelectorAll(".thread-item")) {
      btn.addEventListener("click", () => {
        const threadId = btn.getAttribute("data-thread-id");
        openSavedThread(threadId);
      });
    }
  } catch (err) {
    console.error("Failed to load saved threads:", err);
  }
}

async function openSavedThread(threadId) {
  if (state.isRunning) return;
  clearError();
  try {
    const response = await fetch(`/api/threads/${encodeURIComponent(threadId)}`);
    if (!response.ok) {
      showError(`Could not load saved run "${threadId}".`);
      return;
    }
    const payload = await response.json();
    patientNoteInput.value = payload.patient_note || "";
    resetStepper();
    markAllStepsDone();
    pipelineStatusText.textContent = "Loaded from checkpoint";
    state.expandedTrials.clear();
    // Auto-expand the top trial for quick inspection
    if (payload.trials && payload.trials.length > 0) {
      state.expandedTrials.add(payload.trials[0].nct_id);
    }
    renderResults(payload);
    loadThreads(threadId);
  } catch (err) {
    showError(`Error loading thread: ${err.message}`);
  }
}

// ---- Streaming Match Execution (SSE over fetch ReadableStream) ----

function handleSseEvent(eventName, data) {
  if (eventName === "started") {
    setThreadBadge(data.thread_id);
    setStepStatus("extract_facts", "active");
    pipelineStatusText.textContent = "Extracting patient facts…";
  } else if (eventName === "step") {
    if (data.node === "extract_facts") {
      setStepStatus("extract_facts", "done");
      setStepStatus("plan_queries", "active");
      pipelineStatusText.textContent = "Planning search queries…";
      renderFacts(data.facts);
    } else if (data.node === "plan_queries") {
      setStepStatus("plan_queries", "done");
      setStepStatus("search_trials", "active");
      pipelineStatusText.textContent = "Searching LanceDB & reranking with MedCPT…";
      renderQueries(data.queries);
    } else if (data.node === "search_trials") {
      setStepStatus("search_trials", "done");
      if (data.total_to_judge > 0) {
        setStepStatus("judge_criteria", "active");
        judgeStepLabel.textContent = `Judge Criteria (0/${data.total_to_judge})`;
        pipelineStatusText.textContent = `Found ${data.candidate_count} trials — judging criteria (0/${data.total_to_judge})…`;
      } else {
        setStepStatus("judge_criteria", "done");
        setStepStatus("rank_trials", "active");
        pipelineStatusText.textContent = "Ranking trials…";
      }
    } else if (data.node === "judge_criteria") {
      judgeStepLabel.textContent = `Judge Criteria (${data.judged_count}/${data.total_to_judge})`;
      pipelineStatusText.textContent = `Judging criteria (${data.judged_count}/${data.total_to_judge})${data.nct_id ? ` · ${data.nct_id}` : ""}…`;
      if (data.judged_count >= data.total_to_judge) {
        setStepStatus("judge_criteria", "done");
        setStepStatus("rank_trials", "active");
      }
    } else if (data.node === "rank_trials") {
      markAllStepsDone();
      pipelineStatusText.textContent = "Finalizing shortlist…";
    }
  } else if (eventName === "complete") {
    markAllStepsDone();
    pipelineStatusText.textContent = "Completed & saved to checkpoints.db";
    state.expandedTrials.clear();
    if (data.trials && data.trials.length > 0) {
      state.expandedTrials.add(data.trials[0].nct_id);
    }
    renderResults(data);
    loadThreads(data.thread_id);
  } else if (eventName === "error") {
    showError(data.message || "Matching failed.");
    pipelineStatusText.textContent = "Failed";
  }
}

async function runMatch() {
  const patientNote = patientNoteInput.value.trim();
  if (!patientNote) {
    showError("Please paste a patient clinical note or pick a TREC sample first.");
    return;
  }

  clearError();
  state.isRunning = true;
  matchBtn.disabled = true;
  matchBtn.textContent = "Matching…";
  emptyState.classList.add("hidden");
  resultsSection.classList.add("hidden");
  contextCard.classList.add("hidden");
  resetStepper();
  pipelineStatusText.textContent = "Starting…";

  const candidateCount = Math.max(1, Math.min(50, Number(candidateCountInput.value) || 10));
  const judgeCount = Math.max(0, Math.min(candidateCount, Number(judgeCountInput.value) || 0));

  try {
    const response = await fetch("/api/match", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        patient_note: patientNote,
        use_filter: useFilterInput.checked,
        candidate_count: candidateCount,
        judge_count: judgeCount,
      }),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(errorText || `HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // SSE frames are separated by blank lines
      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        let eventName = "message";
        let dataLine = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLine += line.slice(5).trim();
          }
        }
        if (dataLine) {
          handleSseEvent(eventName, JSON.parse(dataLine));
        }
      }
    }
  } catch (err) {
    showError(`Matching error: ${err.message}`);
    pipelineStatusText.textContent = "Error";
  } finally {
    state.isRunning = false;
    matchBtn.disabled = false;
    matchBtn.textContent = "Match Clinical Trials";
  }
}

// ---- Event Wiring ----

sampleSelect.addEventListener("change", () => {
  const chosenId = sampleSelect.value;
  const sample = state.samples.find((s) => s.patient_id === chosenId);
  if (sample) {
    patientNoteInput.value = sample.text;
    clearError();
  }
});

clearBtn.addEventListener("click", () => {
  sampleSelect.value = "";
  patientNoteInput.value = "";
  clearError();
});

matchBtn.addEventListener("click", runMatch);
refreshThreadsBtn.addEventListener("click", () => loadThreads(state.currentPayload?.thread_id));

for (const tab of document.querySelectorAll(".tab")) {
  tab.addEventListener("click", () => {
    for (const t of document.querySelectorAll(".tab")) {
      t.classList.remove("active");
    }
    tab.classList.add("active");
    state.activeFilter = tab.getAttribute("data-filter") || "all";
    renderTrialCards();
  });
}

toggleAllBtn.addEventListener("click", () => {
  if (!state.currentPayload) return;
  const visible = state.activeFilter === "all"
    ? state.currentPayload.trials
    : state.currentPayload.trials.filter((t) => t.status === state.activeFilter);
  const allExpanded = visible.every((t) => state.expandedTrials.has(t.nct_id));
  if (allExpanded) {
    for (const t of visible) state.expandedTrials.delete(t.nct_id);
  } else {
    for (const t of visible) state.expandedTrials.add(t.nct_id);
  }
  renderTrialCards();
});

// Initial bootstrap
loadSamples();
loadThreads();

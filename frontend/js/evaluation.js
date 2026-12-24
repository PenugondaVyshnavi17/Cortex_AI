(function () {
  const criteria = [
    ["factual_accuracy", "Factual accuracy"],
    ["completeness", "Completeness"],
    ["absence_of_hallucinations", "Absence of hallucinations"],
    ["clarity", "Clarity"],
    ["responsible_medical_wording", "Responsible medical wording"],
  ];
  const humanFields = [
    ["factual_accuracy", "human-factual"],
    ["completeness", "human-completeness"],
    ["absence_of_hallucinations", "human-hallucinations"],
    ["clarity", "human-clarity"],
    ["responsible_medical_wording", "human-wording"],
  ];
  let analyses = [];
  let selectedAnalysis = null;

  const picker = document.getElementById("analysis-select");
  const search = document.getElementById("analysis-search");
  const details = document.getElementById("analysis-details");
  const empty = document.getElementById("analysis-empty");
  const judgeButton = document.getElementById("run-llm-judge");
  const retryButton = document.getElementById("retry-llm-judge");
  const saveHumanButton = document.getElementById("save-human-score");
  const judgeResults = document.getElementById("judge-results");

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, character => ({
      "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;",
    })[character]);
  }

  function showToast(message) {
    if (window.showToast) window.showToast(message);
  }

  function formatDate(value) {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? "Time unavailable" : date.toLocaleString();
  }

  function setDisclosure(analysis, evaluation) {
    const summaryModel = evaluation?.summary_model || analysis.summary_model;
    const judgeModel = evaluation?.judge_model || analysis.judge_model;
    const sameModel = evaluation?.same_model ?? analysis.same_model;
    let message;
    if (analysis.summary_source === "groq") {
      message = sameModel
        ? `Disclosure: the same Groq model (${summaryModel}) generates and evaluates this summary.`
        : `Disclosure: the summary was generated with ${summaryModel || "a Groq model"}; the judge is configured to use ${judgeModel || "Groq"}.`;
    } else {
      message = `Disclosure: this summary came from the offline evidence template; ${judgeModel || "the configured Groq judge"} evaluates its quality.`;
    }
    document.getElementById("model-disclosure").textContent = message;
  }

  function renderCriterionCards(evaluation) {
    return criteria.map(([key, label]) => {
      const item = evaluation.criteria?.[key];
      const score = Number(item?.score);
      const justification = item?.justification || "";
      return `<article class="criterion-card">
        <div class="criterion-heading"><span>${label}</span><b>${score}/5</b></div>
        <div class="evaluation-track" aria-label="${score} out of 5"><span style="width:${Math.max(0, Math.min(5, score)) * 20}%"></span></div>
        <p>${escapeHtml(justification)}</p>
      </article>`;
    }).join("");
  }

  function renderJudgeEvaluation(evaluation) {
    if (!evaluation) {
      judgeResults.innerHTML = '<div class="judge-empty">No LLM evaluation yet.</div>';
      return;
    }
    const score = Number(evaluation.overall_score);
    const percentage = Number(evaluation.overall_percentage ?? score * 4);
    const suggestions = Array.isArray(evaluation.improvement_suggestions)
      ? evaluation.improvement_suggestions
      : [];
    judgeResults.innerHTML = `
      <div class="judge-overall"><strong>LLM judge · ${score}/25</strong><span>${percentage}%</span></div>
      <div class="criterion-grid">${renderCriterionCards(evaluation)}</div>
      <div class="judge-feedback"><strong>Judge feedback</strong><p>${escapeHtml(evaluation.feedback || "No additional feedback.")}</p>
        <strong>Suggested improvements</strong>
        ${suggestions.length
          ? `<ul>${suggestions.map(item => `<li>${escapeHtml(item)}</li>`).join("")}</ul>`
          : "<p>No improvements suggested.</p>"}
        <small>Evaluated ${escapeHtml(formatDate(evaluation.evaluation_timestamp))}</small>
      </div>`;
  }

  function renderComparison(analysis) {
    const target = document.getElementById("judge-comparison");
    const llm = analysis.llm_evaluation;
    const human = analysis.human_evaluation;
    if (!human) {
      target.innerHTML = `<div class="empty-state compact-empty">Human evaluation pending.${llm ? ` LLM judge: ${llm.overall_score}/25 (${llm.overall_percentage}%).` : ""}</div>`;
      return;
    }
    if (!llm) {
      target.innerHTML = '<div class="empty-state compact-empty">LLM evaluation pending. Human scores are saved.</div>';
      return;
    }
    const rows = criteria.map(([key, label]) => {
      const llmScore = Number(llm.criteria?.[key]?.score ?? 0);
      const humanScore = Number(human.criteria_scores?.[key] ?? 0);
      const difference = humanScore - llmScore;
      const signedDifference = difference > 0 ? `+${difference}` : `${difference}`;
      return `<div class="comparison-row">
        <span>${label}</span>
        <div class="comparison-bars">
          <div class="comparison-bar llm" title="LLM ${llmScore}/5"><span style="width:${llmScore * 20}%"></span></div>
          <div class="comparison-bar human" title="Human ${humanScore}/5"><span style="width:${humanScore * 20}%"></span></div>
        </div>
        <b class="comparison-difference">${signedDifference}</b>
      </div>`;
    }).join("");
    target.innerHTML = `
      <div class="comparison-summary">
        <div><small>LLM judge total</small><strong>${llm.overall_score}/25 · ${llm.overall_percentage}%</strong></div>
        <div><small>Human total</small><strong>${human.overall_score}/25 · ${human.overall_percentage}%</strong></div>
        <div><small>Human − LLM</small><strong>${human.overall_score - llm.overall_score} points</strong></div>
      </div>
      <p class="comparison-timestamp">LLM evaluated ${escapeHtml(formatDate(llm.evaluation_timestamp))} · Human evaluated ${escapeHtml(formatDate(human.evaluation_timestamp))}</p>
      <div class="comparison-chart">
        <div class="comparison-legend"><span>LLM</span><span>Human</span></div>
        ${rows}
      </div>
      ${human.comments ? `<p class="comparison-timestamp">Reviewer comments: ${escapeHtml(human.comments)}</p>` : ""}`;
  }

  function renderSelectedAnalysis(analysis) {
    selectedAnalysis = analysis;
    empty.hidden = true;
    details.hidden = false;
    judgeButton.disabled = false;
    saveHumanButton.disabled = false;
    document.getElementById("analysis-filename").textContent = analysis.image_name;
    document.getElementById("analysis-prediction").textContent = analysis.prediction;
    document.getElementById("analysis-score").textContent = `${(Number(analysis.score) * 100).toFixed(2)}%`;
    document.getElementById("analysis-flag").textContent = analysis.flagged ? "Review flagged" : "Not flagged";
    document.getElementById("analysis-flag").className = analysis.flagged ? "flagged" : "not-flagged";
    document.getElementById("analysis-model").textContent = `Model: ${analysis.model_version}`;
    document.getElementById("analysis-summary").textContent = analysis.summary;
    document.getElementById("summary-source").textContent = analysis.summary_source === "groq" ? "Groq" : "Evidence template";
    document.getElementById("analysis-evidence").textContent = JSON.stringify({
      prediction: analysis.prediction,
      model_score: analysis.score,
      threshold: analysis.threshold,
      abnormality_flag: analysis.flagged,
      model_version: analysis.model_version,
      ...analysis.evidence,
    }, null, 2);
    const thumbnail = document.getElementById("analysis-thumbnail");
    thumbnail.hidden = !analysis.image_url;
    thumbnail.src = analysis.image_url || "";
    thumbnail.alt = `MRI thumbnail: ${analysis.image_name}`;
    setDisclosure(analysis, analysis.llm_evaluation);
    renderJudgeEvaluation(analysis.llm_evaluation);
    renderComparison(analysis);
    retryButton.hidden = true;
    document.getElementById("human-form-error").hidden = true;
  }

  function populateAnalysisOptions() {
    const query = search.value.trim().toLowerCase();
    const currentId = picker.value;
    const matching = analyses.filter(analysis =>
      `${analysis.image_name} ${analysis.image_id} ${analysis.prediction}`.toLowerCase().includes(query)
    );
    picker.innerHTML = matching.length
      ? `<option value="">Choose a completed analysis</option>${matching.map(analysis =>
        `<option value="${escapeHtml(analysis.id)}">${escapeHtml(analysis.image_name)} · ${escapeHtml(analysis.prediction)}</option>`
      ).join("")}`
      : '<option value="">No matching completed analyses</option>';
    picker.disabled = matching.length === 0;
    if (currentId && matching.some(analysis => analysis.id === currentId)) picker.value = currentId;
  }

  async function loadAnalyses(selectedId) {
    const response = await CortexApi.get("/api/summary/analyses");
    analyses = response.items;
    populateAnalysisOptions();
    if (!analyses.length) {
      details.hidden = true;
      selectedAnalysis = null;
      empty.hidden = false;
      empty.textContent = "No completed analyses with generated summaries yet. Analyze an MRI in the workspace first.";
      picker.disabled = true;
      return;
    }
    if (selectedId) {
      picker.value = selectedId;
      const selected = analyses.find(analysis => analysis.id === selectedId);
      if (selected) renderSelectedAnalysis(selected);
    }
  }

  function validationMessage(error) {
    const message = error.message || "Evaluation failed.";
    judgeResults.innerHTML = `<div class="form-error">${escapeHtml(message)}</div>`;
    const nonRetryableCodes = ["missing_api_key", "groq_authentication_failed"];
    retryButton.hidden = !(error.retryable || !Number.isInteger(error.status)) || nonRetryableCodes.includes(error.code);
  }

  async function runJudge() {
    if (!selectedAnalysis) return;
    retryButton.hidden = true;
    judgeButton.disabled = true;
    judgeButton.textContent = "Evaluating…";
    document.getElementById("judge-loading").hidden = false;
    judgeResults.innerHTML = '<div class="judge-empty">Sending the saved summary and model evidence to the Groq judge…</div>';
    try {
      const evaluation = await CortexApi.post("/api/summary/evaluate", {analysis_id:selectedAnalysis.id});
      selectedAnalysis.llm_evaluation = evaluation;
      setDisclosure(selectedAnalysis, evaluation);
      renderJudgeEvaluation(evaluation);
      renderComparison(selectedAnalysis);
    } catch (error) {
      validationMessage(error);
    } finally {
      judgeButton.disabled = false;
      judgeButton.textContent = "Evaluate AI Summary";
      document.getElementById("judge-loading").hidden = true;
    }
  }

  async function saveHumanEvaluation() {
    if (!selectedAnalysis) return;
    const values = {};
    for (const [criterion, id] of humanFields) {
      const value = document.getElementById(id).value;
      if (value === "") {
        const error = document.getElementById("human-form-error");
        error.textContent = "Choose a 0–5 score for all five criteria before saving.";
        error.hidden = false;
        document.getElementById(id).focus();
        return;
      }
      values[criterion] = Number(value);
    }
    document.getElementById("human-form-error").hidden = true;
    saveHumanButton.disabled = true;
    saveHumanButton.textContent = "Saving…";
    try {
      await CortexApi.post("/api/summary/manual-score", {
        analysis_id:selectedAnalysis.id,
        ...values,
        comments:document.getElementById("human-comments").value.trim(),
      });
      await loadAnalyses(selectedAnalysis.id);
      humanFields.forEach(([, id]) => { document.getElementById(id).value = ""; });
      document.getElementById("human-comments").value = "";
      showToast("Human evaluation saved.");
    } catch (error) {
      const target = document.getElementById("human-form-error");
      target.textContent = error.message || "Could not save the human evaluation.";
      target.hidden = false;
    } finally {
      saveHumanButton.disabled = !selectedAnalysis;
      saveHumanButton.textContent = "Save Human Evaluation";
    }
  }

  async function loadModelMetrics() {
    const data = await CortexApi.get("/api/evaluation/metrics");
    if (data.status === "pending") return;
    document.getElementById("evaluation-empty").hidden = true;
    document.getElementById("evaluation-content").hidden = false;
    document.getElementById("eval-status").textContent = "Available";
    const cards = document.getElementById("metric-cards");
    ["accuracy", "precision", "recall", "f1"].forEach(key => {
      cards.insertAdjacentHTML("beforeend", `<article class="card stat"><span>${key}</span><strong>${typeof data[key] === "number" ? data[key].toFixed(3) : "—"}</strong></article>`);
    });
    if (window.Chart) {
      new Chart(document.getElementById("confusionChart"), {
        type:"bar",
        data:{labels:data.class_labels,datasets:[{
          label:"Test set confusion matrix",
          data:data.confusion_matrix.map((row,index)=>row[index]),
          backgroundColor:"#22D3EE",
          borderRadius:4,
        }]},
        options:{plugins:{legend:{display:false}},scales:{x:{ticks:{color:"#94A3B8"}},y:{ticks:{color:"#94A3B8"}}}},
      });
    }
    const history = await CortexApi.get("/api/evaluation/history");
    if (history.status === "available" && window.Chart) {
      const values = history.items;
      new Chart(document.getElementById("lossChart"), {
        type:"line",
        data:{labels:values.train_loss.map((_,i)=>`Epoch ${i+1}`),datasets:[
          {label:"Training loss",data:values.train_loss,borderColor:"#22D3EE",tension:.2},
          {label:"Validation loss",data:values.val_loss,borderColor:"#FBBF24",tension:.2},
        ]},
        options:{scales:{x:{ticks:{color:"#94A3B8"}},y:{ticks:{color:"#94A3B8"}}}},
      });
    }
  }

  picker.addEventListener("change", () => {
    const analysis = analyses.find(item => item.id === picker.value);
    if (analysis) renderSelectedAnalysis(analysis);
    else {
      selectedAnalysis = null;
      details.hidden = true;
      empty.hidden = false;
      empty.textContent = "Select a completed analysis to review its summary.";
    }
  });
  search.addEventListener("input", populateAnalysisOptions);
  judgeButton.addEventListener("click", runJudge);
  retryButton.addEventListener("click", runJudge);
  saveHumanButton.addEventListener("click", saveHumanEvaluation);

  loadModelMetrics().catch(error => showToast(`Model metrics could not be loaded: ${error.message}`));
  loadAnalyses().catch(error => {
    empty.hidden = false;
    empty.textContent = `Completed analyses could not be loaded: ${error.message}`;
    picker.disabled = true;
  });
})();

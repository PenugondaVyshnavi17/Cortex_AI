(async function () {
  const latest = JSON.parse(localStorage.getItem("cortexLatestReview") || "null");
  if (!latest) return;
  document.getElementById("report-empty").hidden = true;
  document.getElementById("report-content").hidden = false;
  document.getElementById("report-id").textContent = latest.id;
  document.getElementById("report-image").textContent = latest.image_id;
  document.getElementById("report-status").textContent = latest.approval_status;
  document.getElementById("report-summary").value = latest.summary || "No summary generated.";
  document.getElementById("report-notes").value = latest.reviewer_notes || "";
  document.getElementById("report-ai-prediction").textContent = latest.prediction || "Not recorded";
  document.getElementById("report-ai-score").textContent = typeof latest.score === "number" ? latest.score.toFixed(3) : "Not recorded";
  document.getElementById("report-human-decision").textContent = latest.human_decision || "Pending";
  document.getElementById("report-correction").textContent = latest.correction || "None";
  document.getElementById("report-rejection-reason").textContent = latest.rejection_reason || "None";
  document.getElementById("report-reviewed-at").textContent = latest.reviewed_at ? new Date(latest.reviewed_at).toLocaleString() : "Pending";
  document.getElementById("approve-report").disabled = false;
  document.getElementById("download-pdf").disabled = false;
  document.getElementById("approve-report").addEventListener("click", async () => {
    await CortexApi.post(`/api/reviews/${latest.id}/update`, {
      summary: document.getElementById("report-summary").value,
      reviewer_notes: document.getElementById("report-notes").value,
    });
    await CortexApi.post(`/api/reviews/${latest.id}/approve`, {});
    document.getElementById("report-status").textContent = "approved";
    latest.approval_status = "approved";
    localStorage.setItem("cortexLatestReview", JSON.stringify(latest));
  });
  document.getElementById("download-pdf").addEventListener("click", () => {
    window.open(`/api/reports/${latest.id}/pdf`,"_blank");
  });
})();

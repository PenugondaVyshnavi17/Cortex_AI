(async function () {
  try {
    const [reviews] = await Promise.all([CortexApi.get("/api/reviews")]);
    const table = document.getElementById("audit-table");
    function render(rows) {
      table.innerHTML = rows.length ? rows.map(r => `<tr><td>${r.id}</td><td>${new Date(r.created_at).toLocaleString()}</td><td>${r.image_id}</td><td>${r.prediction||"—"}</td><td>${r.score?.toFixed?.(3)||"—"}</td><td>${r.human_decision||"pending"}</td><td>${r.correction||"—"}</td><td>${r.approval_status}</td></tr>`).join("") : `<tr><td colspan="8">No audit records</td></tr>`;
    }
    render(reviews.items);
    document.getElementById("audit-search").addEventListener("input", e => {
      const term=e.target.value.toLowerCase();render(reviews.items.filter(r=>`${r.id} ${r.image_id} ${r.prediction}`.toLowerCase().includes(term)));
    });
  } catch (error) { document.getElementById("audit-table").innerHTML=`<tr><td colspan="6">${error.message}</td></tr>`; }
})();

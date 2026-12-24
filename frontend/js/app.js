function brainLogo() {
  return `<svg class="brand-mark" viewBox="0 0 32 32" fill="none" aria-hidden="true"><circle cx="16" cy="16" r="15" stroke="currentColor" stroke-width="1.5"/><path d="M16 7c-2.8-2.1-6.7-.6-6.7 3 0 1.2.5 2.2 1.3 3-2.3.7-3.6 3-2.7 5.2.5 1.3 1.6 2.2 2.9 2.5-.4 2.8 2.2 5 5.2 3.9V7Zm0 0c2.8-2.1 6.7-.6 6.7 3 0 1.2-.5 2.2-1.3 3 2.3.7 3.6 3 2.7 5.2-.5 1.3-1.6 2.2-2.9 2.5.4 2.8-2.2 5-5.2 3.9V7Z" stroke="currentColor" stroke-width="1.3"/><path d="M10.6 13c2.2.2 3.5 1.4 4.1 3.2M21.4 13c-2.2.2-3.5 1.4-4.1 3.2M10.8 20.7c2.1-.2 3.7.5 4.3 2" stroke="currentColor" stroke-width="1.2"/></svg>`;
}

function showToast(message) {
  const toast = document.createElement("div");
  toast.className = "toast";
  toast.textContent = message;
  document.body.appendChild(toast);
  setTimeout(() => toast.remove(), 3000);
}

function renderShell() {
  const target = document.getElementById("app-shell");
  if (!target) return;
  const path = location.pathname.split("/").pop() || "index.html";
  const publicPages = ["index.html", "about.html", "login.html"];
  if (publicPages.includes(path) && (path !== "login.html")) {
    target.innerHTML = `<header class="public-header"><div class="public-nav"><a class="public-brand" href="/"><span>${brainLogo()}</span><span>Cortex AI<small>INTELLIGENCE</small></span></a><nav class="public-links"><a href="/#home">Home</a><a href="/#about">About</a><a href="/#features">Features</a><a href="/#how-it-works">How It Works</a></nav><div class="public-actions"><a class="nav-sign-in" href="/login.html">Sign In</a><a class="nav-start" href="/login.html">Get Started</a></div></div></header>`;
    if (window.lucide) lucide.createIcons();
    return;
  }
  if (path === "login.html") return;
  const allLinks = [
    ["index.html","home","Landing"],
    ["dashboard.html","layout-dashboard","Overview"],
    ["workspace.html","scan-line","MRI Review"],
    ["reports.html","file-text","AI Report"],
    ["evaluation.html","chart-no-axes-combined","Evaluation"],
    ["audit.html","history","Audit History"],
    ["about.html","shield-check","About & Safety"],
  ];
  const workspaceLinks = [
    ["workspace.html","scan-line","MRI Analysis"],
    ["audit.html","history","Analysis History"],
    ["evaluation.html","chart-no-axes-combined","Model Performance"],
  ];
  const links = ["workspace.html","dashboard.html","reports.html","evaluation.html","audit.html"].includes(path)
    ? workspaceLinks
    : allLinks;
  target.innerHTML = `<aside class="sidebar" id="sidebar"><a class="brand" href="/"><span>${brainLogo()}</span><span class="brand-name">Cortex AI<small>INTELLIGENCE</small></span></a><nav class="nav">${links.map(([file,icon,label]) => `<a class="${path===file?"active":""}" href="/${file}" title="${label}"><i data-lucide="${icon}"></i><span class="nav-label">${label}</span></a>`).join("")}</nav><div class="sidebar-footer"><div id="sidebar-user" class="sidebar-user">Signed-in specialist</div><button class="collapse-btn" id="logout-cortex"><i data-lucide="log-out"></i><span class="collapse-label">Logout</span></button><button class="collapse-btn" id="collapse-sidebar" style="margin-top:6px"><i data-lucide="panel-left-close"></i><span class="collapse-label">Collapse</span></button></div></aside>`;
  document.getElementById("collapse-sidebar").addEventListener("click", () => {
    document.getElementById("sidebar").classList.toggle("collapsed");
  });
  document.getElementById("logout-cortex").addEventListener("click", async () => {
    try {
      await fetch("/api/auth/logout", {
        method:"POST",
        headers:{"Content-Type":"application/json"},
        credentials:"include",
        body:"{}",
      });
    } catch (_) {}
    location.replace("/login.html");
  });
  if (window.lucide) lucide.createIcons();
}

renderShell();

async function loadPublicAuthActions() {
  try {
    const session = await CortexApi.get("/api/auth/session");
    const sidebarUser = document.getElementById("sidebar-user");
    if (sidebarUser && session.authenticated) sidebarUser.textContent = session.user.name || session.user.email;
    document.querySelectorAll(".nav-sign-in").forEach(link => {
      link.textContent = "Workspace";
      link.href = "/workspace.html";
    });
    document.querySelectorAll(".nav-start").forEach(link => {
      link.textContent = "Launch Cortex AI";
      link.href = "/workspace.html";
    });
    const launch = document.getElementById("launch-cortex");
    if (launch) launch.href = "/workspace.html";
  } catch (_) {}
}
loadPublicAuthActions();

async function loadLandingStatus() {
  const status = document.getElementById("hero-model-status");
  if (!status) return;
  try {
    const data = await CortexApi.get("/api/model/status");
    status.textContent = data.available ? "Trained checkpoint ready" : "Evaluation pending";
  } catch (_) {
    status.textContent = "Backend unavailable";
  }
}
loadLandingStatus();

async function loadDashboard() {
  if (!document.getElementById("stat-images")) return;
  try {
    const [dataset, model, reviews, evaluation] = await Promise.all([
      CortexApi.get("/api/dataset/info"),
      CortexApi.get("/api/model/status"),
      CortexApi.get("/api/reviews"),
      CortexApi.get("/api/evaluation/metrics"),
    ]);
    document.getElementById("stat-images").textContent = dataset.deduplicated_files.toLocaleString();
    document.getElementById("stat-classes").textContent = `${Object.keys(dataset.classes).length} MRI classes`;
    document.getElementById("stat-model").textContent = model.available ? "Ready" : "Pending";
    document.getElementById("stat-device").textContent = model.device || "CPU";
    document.getElementById("stat-evaluation").textContent = evaluation.status === "pending" ? "Pending" : "Available";
    if (window.Chart) {
      new Chart(document.getElementById("classChart"), {type:"bar",data:{labels:Object.keys(dataset.classes),datasets:[{data:Object.values(dataset.classes),backgroundColor:"#22D3EE",borderRadius:4}]},options:{plugins:{legend:{display:false}},scales:{x:{ticks:{color:"#94A3B8"}},y:{ticks:{color:"#94A3B8"}}}}});
    }
    const approved = reviews.items.filter(r => r.approval_status==="approved").length;
    document.getElementById("stat-approved").textContent = approved;
    const list = document.getElementById("recent-reviews");
    if (reviews.items.length) {
      list.innerHTML = reviews.items.slice(0,6).map(r => `<div class="activity-row"><span>${r.id}</span><strong>${r.prediction||"Pending"}</strong><small>${r.approval_status}</small></div>`).join("");
    }
  } catch (error) {
    showToast(error.message);
  }
}
loadDashboard();

(function () {
  let datasetItems = [];
  let selectedDatasetIds = new Set();
  let uploadFiles = [];
  let currentItems = [];
  let currentIndex = -1;
  let currentResult = null;
  let currentDraftReview = null;
  let zoom = 1;
  let sourceMode = "browse";

  const list = document.getElementById("image-list");
  const image = document.getElementById("mri-image");
  const analyzeBtn = document.getElementById("analyze-mri");
  const findingContent = document.getElementById("finding-content");
  const findingStatus = document.getElementById("finding-status");
  const reviewSelect = document.getElementById("human-review-status-select");
  const saveReviewBtn = document.getElementById("save-review");
  const openReviewBtn = document.getElementById("open-review");
  const downloadPdfBtn = document.getElementById("download-current-pdf");
  const countLabel = document.getElementById("selection-count");

  function setLoadingIcon() {
    if (window.lucide) lucide.createIcons();
  }

  function showToast(message) {
    if (window.showToast) window.showToast(message);
  }

  function updateSelectionCount() {
    const count = sourceMode === "browse" ? selectedDatasetIds.size : uploadFiles.length;
    countLabel.textContent = `${count} image${count === 1 ? "" : "s"} selected`;
    analyzeBtn.disabled = count === 0;
  }

  async function loadDataset() {
    const search = document.getElementById("image-search").value.trim().toLowerCase();
    const className = document.getElementById("class-filter").value;
    list.innerHTML = `<div class="empty-state">Loading approved images...</div>`;
    try {
      const data = await CortexApi.get(`/api/dataset/images?limit=500&class_name=${encodeURIComponent(className)}`);
      datasetItems = data.items.filter(item => !search || item.id.toLowerCase().includes(search));
      if (!datasetItems.length) {
        list.innerHTML = `<div class="empty-state">No matching approved images</div>`;
        return;
      }
      list.innerHTML = datasetItems.map((item, index) => `
        <button class="image-item ${selectedDatasetIds.has(item.id) ? "selected" : ""}" data-index="${index}" title="${item.id}">
          <img loading="lazy" src="/api/dataset/images/${item.id.split("/").map(encodeURIComponent).join("/")}" alt="${item.name}">
          <div><strong>${item.name}</strong><small>${item.class}</small></div>
          <span class="select-check">${selectedDatasetIds.has(item.id) ? "✓" : ""}</span>
        </button>`).join("");
      list.querySelectorAll(".image-item").forEach(button => {
        button.addEventListener("click", () => toggleDatasetItem(Number(button.dataset.index), button));
      });
    } catch (error) {
      list.innerHTML = `<div class="empty-state">${error.message}</div>`;
      showToast(error.message);
    }
  }

  function toggleDatasetItem(index, button) {
    const item = datasetItems[index];
    if (selectedDatasetIds.has(item.id)) selectedDatasetIds.delete(item.id);
    else selectedDatasetIds.add(item.id);
    button.classList.toggle("selected", selectedDatasetIds.has(item.id));
    button.querySelector(".select-check").textContent = selectedDatasetIds.has(item.id) ? "✓" : "";
    currentResult = null;
    findingStatus.textContent = "Pending";
    findingContent.innerHTML = `<div class="empty-state"><i data-lucide="brain"></i><span>Analysis results will appear here</span></div>`;
    if (selectedDatasetIds.size === 1) {
      currentItems = [{ source:"dataset", image_id:item.id, upload_url:null }];
      currentIndex = 0;
      displayCurrentImage();
    } else if (selectedDatasetIds.size === 0) {
      clearWorkspace();
    } else {
      currentItems = [...selectedDatasetIds].map(id => ({ source:"dataset", image_id:id, upload_url:null }));
      currentIndex = Math.max(0, currentItems.findIndex(entry => entry.image_id === item.id));
      displayCurrentImage();
    }
    setLoadingIcon();
    updateSelectionCount();
  }

  function clearWorkspace() {
    currentItems = [];
    currentIndex = -1;
    currentResult = null;
    currentDraftReview = null;
    zoom = 1;
    image.style.display = "none";
    image.hidden = true;
    image.removeAttribute("src");
    document.getElementById("viewer-placeholder").hidden = false;
    document.getElementById("viewer-placeholder").style.display = "flex";
    document.getElementById("side-by-side-view").hidden = true;
    document.getElementById("side-by-side-view").style.display = "none";
    document.querySelectorAll(".viewer-toolbar .mode-btn").forEach(item => item.classList.toggle("active", item.dataset.mode === "original"));
    findingStatus.textContent = "Pending";
    findingContent.innerHTML = `<div class="empty-state"><i data-lucide="brain"></i><span>Analysis results will appear here</span></div>`;
    reviewSelect.disabled = true;
    saveReviewBtn.disabled = true;
    openReviewBtn.disabled = true;
    downloadPdfBtn.disabled = true;
    document.getElementById("slice-nav").hidden = true;
    document.querySelectorAll('.viewer-toolbar [data-mode="heatmap"], .viewer-toolbar [data-mode="side-by-side"]').forEach(button => button.disabled = true);
    setLoadingIcon();
  }

  async function renderDatasetSelection() {
    const ids = [...selectedDatasetIds];
    if (!ids.length) return;
    currentItems = ids.map(id => ({ source: "dataset", image_id: id, upload_url: null }));
    currentIndex = 0;
    await displayCurrentImage();
  }

  async function displayCurrentImage() {
    if (!currentItems.length || currentIndex < 0) return;
    const item = currentItems[currentIndex];
    document.getElementById("viewer-placeholder").hidden = true;
    document.getElementById("viewer-placeholder").style.display = "none";
    document.getElementById("side-by-side-view").hidden = true;
    document.getElementById("side-by-side-view").style.display = "none";
    image.style.display = "block";
    image.hidden = false;
    if (item.upload_url) image.src = item.upload_url;
    else {
      const encodedId = item.image_id.split("/").map(encodeURIComponent).join("/");
      image.src = `/api/dataset/images/${encodedId}?t=${Date.now()}`;
    }
    image.style.transform = "scale(1)";
    image.style.filter = "brightness(1) contrast(1)";
    document.getElementById("brightness").value = 100;
    document.getElementById("contrast").value = 100;
    if (currentItems.length > 1) {
      document.getElementById("slice-nav").hidden = false;
      document.getElementById("slice-counter").textContent =
        `${currentIndex + 1} of ${currentItems.length} · ${item.displayName || item.image_id}`;
    } else {
      document.getElementById("slice-nav").hidden = true;
    }
  }

  async function analyze() {
    clearWorkspace();
    analyzeBtn.disabled = true;
    analyzeBtn.innerHTML = `<i data-lucide="loader-circle"></i>Analyzing MRI...`;
    setLoadingIcon();
    findingStatus.textContent = "Analyzing";
    findingContent.innerHTML = `<div class="empty-state"><i data-lucide="loader-circle"></i><span>Running inference and generating summary...</span></div>`;

    try {
      let results;
      if (sourceMode === "browse") {
        const ids = [...selectedDatasetIds];
        currentItems = ids.map(id => ({ source:"dataset", image_id:id, upload_url:null }));
        const response = await CortexApi.post("/api/analyze/selected", { image_ids: ids });
        results = response.items;
      } else {
        const form = new FormData();
        uploadFiles.forEach(file => form.append("files", file));
        const response = await fetch("/api/analyze/upload/batch", {
          method:"POST",
          body:form,
          credentials:"same-origin",
        });
        if (!response.ok) throw new Error((await response.json()).detail || "Upload analysis failed");
        const body = await response.json();
        results = body.items;
        currentItems = uploadFiles.map((file, index) => ({
          source:"upload",
          image_id: results[index].image_id,
          upload_url: results[index].upload_url,
          displayName:file.name,
        }));
      }

      currentIndex = 0;
      currentItems = currentItems.map((item, index) => ({ ...item, ...results[index], displayName:item.displayName }));
      currentResult = currentItems[0];
      await displayCurrentImage();
      renderAnalysisResults();
      await createDraftReview(currentResult);
      reviewSelect.disabled = false;
      saveReviewBtn.disabled = false;
      openReviewBtn.disabled = false;
      document.querySelectorAll('.viewer-toolbar [data-mode="heatmap"], .viewer-toolbar [data-mode="side-by-side"]').forEach(button => button.disabled = false);
      findingStatus.textContent = results.some(item => item.flagged) ? "Flagged" : "Not flagged";
    } catch (error) {
      findingStatus.textContent = "Analysis error";
      findingContent.innerHTML = `<div class="empty-state error-state"><i data-lucide="triangle-alert"></i><span>${error.message}</span></div>`;
      showToast(error.message);
    } finally {
      analyzeBtn.disabled = false;
      analyzeBtn.innerHTML = `<i data-lucide="sparkles"></i>Analyze MRI`;
      setLoadingIcon();
      updateSelectionCount();
    }
  }

  function renderAnalysisResults() {
    const item = currentResult;
    const probabilities = item.probabilities || {};
    const formatPercent = value => {
      const percent = (value || 0) * 100;
      if (percent >= 99.95) return "99.95";
      return percent.toFixed(2);
    };
    const labels = [
      ["glioma","Glioma"],
      ["meningioma","Meningioma"],
      ["pituitary","Pituitary"],
      ["notumor","No tumor"],
    ];
    findingContent.innerHTML = `
      <div class="prediction-summary">
        <small>PREDICTED CATEGORY</small>
        <strong>${labels.find(([key]) => key === item.predicted_class)?.[1] || item.predicted_class}</strong>
        <span class="${item.flagged ? "flagged" : "not-flagged"}">${item.flagged ? "Abnormality flag: Review" : "Abnormality flag: None"}</span>
      </div>
      <div class="score-grid">
        <div><small>Prediction score</small><strong>${formatPercent(item.abnormality_score)}%</strong></div>
        <div><small>Model</small><strong>${item.model_version}</strong></div>
      </div>
      <div class="class-scores">
        ${labels.map(([key,label]) => `
          <div class="class-score">
            <div><span>${label}</span><strong>${formatPercent(probabilities[key])}%</strong></div>
            <div class="score-track"><span style="width:${Math.min(99.95, (probabilities[key] || 0) * 100)}%"></span></div>
          </div>`).join("")}
      </div>
      <div class="summary-block">
        <div class="summary-title"><span>AI review summary</span><small>${item.summary?.source === "groq" ? "Groq" : "Evidence template"}</small></div>
        <p>${item.summary?.summary || "Summary unavailable"}</p>
      </div>
      <details class="technical-details">
        <summary>Technical details</summary>
        <div><small>Model</small><strong>${item.model_version || "ResNet18"}</strong></div>
        <div><small>Image ID</small><strong>${item.image_id}</strong></div>
      </details>`;
    setLoadingIcon();
  }

  async function createDraftReview(item) {
    try {
      const review = await CortexApi.post("/api/reviews", {
        image_id:item.image_id,
        image_name:item.displayName || item.image_id.split("/").pop(),
        prediction:item.predicted_class,
        score:item.abnormality_score,
        threshold:item.threshold || 0.5,
        model_version:item.model_version,
        summary:item.summary?.summary || "",
        summary_version:item.summary?.source || "fallback",
        flagged:Boolean(item.flagged),
        evidence:{
          probabilities:item.probabilities || {},
          uncertainty:item.uncertainty || "unknown",
        },
        reviewer_notes:"",
        human_decision:"pending",
      });
      currentDraftReview = review;
      localStorage.setItem("cortexLatestReview", JSON.stringify(review));
      if (downloadPdfBtn) downloadPdfBtn.disabled = false;
    } catch (error) {
      showToast(`Draft report could not be created: ${error.message}`);
    }
  }

  async function saveReview() {
    if (!currentDraftReview) {
      showToast("Analyze an MRI before saving a review");
      return;
    }
    const decision = reviewSelect.value;
    const correction = decision === "reject" ? document.getElementById("corrected-class").value : "";
    const rejectionReason = decision === "reject" ? document.getElementById("rejection-reason").value.trim() : "";
    const notes = document.getElementById("reviewer-notes").value.trim();
    if (decision === "reject" && !rejectionReason) {
      showToast("Enter a rejection reason");
      document.getElementById("rejection-reason").focus();
      return;
    }
    saveReviewBtn.disabled = true;
    try {
      await CortexApi.post(`/api/reviews/${currentDraftReview.id}/decision`, {
        decision,
        correction,
        rejection_reason:rejectionReason,
        reviewer_notes:notes,
      });
      await CortexApi.post(`/api/reviews/${currentDraftReview.id}/update`, {
        summary: currentResult.summary?.summary || "",
        reviewer_notes:notes,
      });
      findingStatus.textContent =
        decision === "accept" ? "Agrees with AI" :
        decision === "reject" ? "Disagrees with AI" :
        decision === "needs_review" ? "Needs further review" : "Pending review";
      showToast("Human review saved");
      document.getElementById("review-modal").hidden = true;
      document.body.classList.remove("modal-open");
      localStorage.setItem("cortexLatestReview", JSON.stringify({
        ...currentDraftReview,
        human_decision:decision,
        correction,
        rejection_reason:rejectionReason,
        reviewer_notes:notes,
        summary:currentResult.summary?.summary || "",
      }));
    } catch (error) {
      showToast(error.message);
    } finally {
      saveReviewBtn.disabled = false;
    }
  }

  document.querySelectorAll(".source-tabs .mode-btn").forEach(button => {
    button.addEventListener("click", () => {
      document.querySelectorAll(".source-tabs .mode-btn").forEach(item => item.classList.remove("active"));
      button.classList.add("active");
      sourceMode = button.dataset.source;
      document.getElementById("browse-panel").hidden = sourceMode !== "browse";
      document.getElementById("upload-panel").hidden = sourceMode !== "upload";
      clearWorkspace();
      updateSelectionCount();
    });
  });

  document.getElementById("dataset-refresh").addEventListener("click", loadDataset);
  document.getElementById("image-search").addEventListener("input", loadDataset);
  document.getElementById("class-filter").addEventListener("change", loadDataset);
  analyzeBtn.addEventListener("click", analyze);
  saveReviewBtn.addEventListener("click", saveReview);

  const uploadInput = document.getElementById("mri-upload");
  const uploadDrop = document.getElementById("upload-drop");
  uploadInput.addEventListener("change", event => setUploadFiles([...event.target.files]));

  function setUploadFiles(files) {
    const supported = {".jpg":true,".jpeg":true,".png":true,".bmp":true,".tif":true,".tiff":true};
    uploadFiles = files.filter(file => supported["." + file.name.split(".").pop().toLowerCase()]);
    if (uploadFiles.length !== files.length) showToast("Unsupported files were removed");
    document.getElementById("upload-selection").innerHTML = uploadFiles.length
      ? uploadFiles.map((file,index) => `<div class="upload-file"><span title="${file.name}">${file.name}</span><button type="button" data-remove="${index}" title="Remove selected file"><i data-lucide="x"></i></button></div>`).join("")
      : "No images selected";
    document.querySelectorAll("[data-remove]").forEach(button => button.addEventListener("click", () => {
      uploadFiles.splice(Number(button.dataset.remove),1);
      setUploadFiles(uploadFiles);
    }));
    clearWorkspace();
    if (uploadFiles.length) {
      currentItems = uploadFiles.map((file,index) => ({
        source:"upload",
        image_id:`local-preview-${index}`,
        upload_url:URL.createObjectURL(file),
        displayName:file.name,
      }));
      currentIndex = 0;
      displayCurrentImage();
    }
    updateSelectionCount();
    setLoadingIcon();
  }

  ["dragenter","dragover"].forEach(name => uploadDrop.addEventListener(name, event => {
    event.preventDefault();
    uploadDrop.classList.add("dragging");
  }));
  ["dragleave","drop"].forEach(name => uploadDrop.addEventListener(name, event => {
    event.preventDefault();
    uploadDrop.classList.remove("dragging");
  }));
  uploadDrop.addEventListener("drop", event => setUploadFiles([...event.dataTransfer.files]));

  reviewSelect.addEventListener("change", () => {
    document.getElementById("disagreement-fields").hidden = reviewSelect.value !== "reject";
  });

  openReviewBtn.addEventListener("click", () => {
    if (!currentDraftReview) return;
    document.getElementById("review-modal").hidden = false;
    document.body.classList.add("modal-open");
  });
  ["close-review","cancel-review"].forEach(id => {
    document.getElementById(id).addEventListener("click", () => {
      document.getElementById("review-modal").hidden = true;
      document.body.classList.remove("modal-open");
    });
  });
  document.querySelector("[data-close-review]").addEventListener("click", () => {
    document.getElementById("review-modal").hidden = true;
    document.body.classList.remove("modal-open");
  });
  downloadPdfBtn.addEventListener("click", () => {
    if (!currentDraftReview) return;
    const link = document.createElement("a");
    link.href = `/api/reports/${currentDraftReview.id}/pdf`;
    link.download = `${currentDraftReview.id}.pdf`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  });

  function openReviewModal() {
    if (!currentDraftReview) return;
    document.getElementById("review-modal").hidden = false;
    document.body.classList.add("modal-open");
  }
  function closeReviewModal() {
    document.getElementBy("review-modal").hidden = true;
    document.body.classList.remove("modal-open");
  }

  document.querySelectorAll(".viewer-toolbar .mode-btn").forEach(button => button.addEventListener("click", async () => {
    document.querySelectorAll(".viewer-toolbar .mode-btn").forEach(item => item.classList.remove("active"));
    button.classList.add("active");
    if (!currentResult) {
      showToast("Analyze an image to view heatmap modes");
      return;
    }
    const mode = button.dataset.mode;
    const originalUrl = currentResult.upload_url || `/api/dataset/images/${encodeURIComponent(currentResult.image_id)}?t=${Date.now()}`;
    const heatmapUrl = `${currentResult.heatmap_url || `/api/heatmap/${encodeURIComponent(currentResult.image_id)}`}?mode=${mode === "heatmap" ? "heatmap" : "overlay"}`;
    if (mode === "original") {
      document.getElementById("side-by-side-view").hidden = true;
      document.getElementById("side-by-side-view").style.display = "none";
      image.style.display = "block";
      image.hidden = false;
      image.src = originalUrl;
    } else if (mode === "side-by-side") {
      image.style.display = "none";
      image.hidden = true;
      document.getElementById("side-by-side-view").hidden = false;
      document.getElementById("side-by-side-view").style.display = "grid";
      document.getElementById("side-original").src = originalUrl;
      document.getElementById("side-heatmap").src = heatmapUrl;
    } else {
      document.getElementById("side-by-side-view").hidden = true;
      document.getElementById("side-by-side-view").style.display = "none";
      image.style.display = "block";
      image.hidden = false;
      try {
        const response = await fetch(heatmapUrl);
        if (!response.ok) throw new Error("Grad-CAM unavailable");
        image.src = URL.createObjectURL(await response.blob());
      } catch (error) {
        showToast(error.message);
      }
    }
  }));

  document.getElementById("zoom-in").addEventListener("click", () => {
    zoom = Math.min(3, zoom + 0.2);
    image.style.transform = `scale(${zoom})`;
  });
  document.getElementById("zoom-out").addEventListener("click", () => {
    zoom = Math.max(1, zoom - 0.2);
    image.style.transform = `scale(${zoom})`;
  });
  document.getElementById("reset-view").addEventListener("click", () => {
    zoom = 1;
    image.style.transform = "scale(1)";
    document.getElementById("brightness").value = 100;
    document.getElementById("contrast").value = 100;
    image.style.filter = "brightness(1) contrast(1)";
  });
  document.getElementById("fullscreen-view").addEventListener("click", () => document.getElementById("image-stage").requestFullscreen?.());
  document.getElementById("brightness").addEventListener("input", event => {
    image.style.filter = `brightness(${event.target.value / 100}) contrast(${document.getElementById("contrast").value / 100})`;
  });
  document.getElementById("contrast").addEventListener("input", event => {
    image.style.filter = `contrast(${event.target.value / 100}) brightness(${document.getElementById("brightness").value / 100})`;
  });
  document.getElementById("prev-image").addEventListener("click", () => {
    if (currentIndex > 0) {
      currentIndex -= 1;
      currentResult = currentItems[currentIndex];
      displayCurrentImage();
      renderAnalysisResults();
      createDraftReview(currentResult);
      reviewSelect.disabled = false;
      saveReviewBtn.disabled = false;
    }
  });
  document.getElementById("next-image").addEventListener("click", () => {
    if (currentIndex < currentItems.length - 1) {
      currentIndex += 1;
      currentResult = currentItems[currentIndex];
      displayCurrentImage();
      renderAnalysisResults();
      createDraftReview(currentResult);
      reviewSelect.disabled = false;
      saveReviewBtn.disabled = false;
    }
  });

  updateSelectionCount();
  loadDataset();
})();

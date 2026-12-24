window.CortexApi = {
  async request(path, options = {}) {
    const response = await fetch(path, {
      ...options,
      headers: {"Content-Type": "application/json", ...(options.headers || {})},
      credentials: "same-origin",
    });
    let data;
    const responseText = await response.text();
    try { data = responseText ? JSON.parse(responseText) : null; }
    catch (_) {
      if (!response.ok) data = {detail: responseText};
      else throw new Error("The server returned an invalid response.");
    }
    if (!response.ok) {
      const body = data || {};
      const detail = body.detail ?? body.message ?? "Request failed";
      const error = new Error(formatErrorDetail(detail, response.status));
      error.status = response.status;
      error.code = body.code || (typeof detail === "object" ? detail.code : "");
      error.retryable = response.status === 429 || response.status >= 500;
      throw error;
    }
    return data;
  },
  get: (path) => window.CortexApi.request(path),
  post: (path, body) => window.CortexApi.request(path, {method:"POST", body:JSON.stringify(body)}),
};

function formatErrorDetail(detail, status) {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    const messages = detail.map(item => {
      const field = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
      return `${field ? `${field}: ` : ""}${item.msg || "Invalid value"}`;
    });
    return messages.join("; ") || `Request failed (${status})`;
  }
  if (detail && typeof detail === "object") {
    return detail.message || detail.msg || `Request failed (${status})`;
  }
  return `Request failed (${status})`;
}

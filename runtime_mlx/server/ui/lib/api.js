/**
 * Centralized REST + SSE HTTP client for LookAtMyQuant-6.
 * Sole module performing `fetch()` across the entire Web UI.
 */

export class ApiError extends Error {
  constructor(message, { status = 0, type = "api_error", body = null } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.type = type;
    this.body = body;
  }
}

export function createApiClient({ getAuthKey, canSendKey }) {
  function buildHeaders({ authKey = null, json = false } = {}) {
    const out = {};
    if (json) out["Content-Type"] = "application/json";
    const resolved = authKey !== null ? authKey : (canSendKey ? getAuthKey() : "");
    if (resolved && canSendKey) {
      out.Authorization = `Bearer ${resolved}`;
    }
    return out;
  }

  async function requestJSON(path, { method = "GET", body = undefined, authKey = null, signal = undefined } = {}) {
    const hasBody = body !== undefined;
    const response = await fetch(path, {
      method,
      headers: buildHeaders({ authKey, json: hasBody }),
      body: hasBody ? JSON.stringify(body) : undefined,
      mode: "same-origin",
      redirect: "error",
      cache: "no-store",
      signal,
    });

    let data = null;
    const contentType = response.headers.get("Content-Type") || "";
    if (contentType.includes("application/json")) {
      try {
        data = await response.json();
      } catch {
        data = null;
      }
    }

    if (!response.ok) {
      const errObj = data?.error || {};
      throw new ApiError(errObj.message || `HTTP ${response.status}`, {
        status: response.status,
        type: errObj.type || "http_error",
        body: data,
      });
    }

    return data;
  }

  return {
    getStatus(opts = {}) {
      return requestJSON("/v1/status", opts);
    },

    getModels(opts = {}) {
      return requestJSON("/v1/models", opts);
    },

    getCatalog(opts = {}) {
      return requestJSON("/v1/catalog", opts);
    },

    loadModel(payload, opts = {}) {
      return requestJSON("/v1/model/load", { method: "POST", body: payload, ...opts });
    },

    unloadModel(opts = {}) {
      return requestJSON("/v1/model/unload", { method: "POST", body: {}, ...opts });
    },

    getSettings(opts = {}) {
      return requestJSON("/v1/settings", opts);
    },

    patchSettings(patch, opts = {}) {
      return requestJSON("/v1/settings", { method: "PATCH", body: patch, ...opts });
    },

    clearCache(opts = {}) {
      return requestJSON("/v1/cache/clear", { method: "POST", ...opts });
    },

    getTools(opts = {}) {
      return requestJSON("/v1/tools", opts);
    },

    executeTool(payload, opts = {}) {
      return requestJSON("/v1/tools/execute", { method: "POST", body: payload, ...opts });
    },

    getIntegrations(opts = {}) {
      return requestJSON("/v1/integrations", opts);
    },

    patchIntegrations(patch, opts = {}) {
      return requestJSON("/v1/integrations", { method: "PATCH", body: patch, ...opts });
    },

    testIntegration(payload, opts = {}) {
      return requestJSON("/v1/integrations/test", { method: "POST", body: payload, ...opts });
    },

    listConversations({ limit = 50, offset = 0, q = "" } = {}, opts = {}) {
      const parts = [`limit=${encodeURIComponent(String(limit))}`];
      if (offset > 0) parts.push(`offset=${encodeURIComponent(String(offset))}`);
      const trimmed = String(q || "").trim();
      if (trimmed) parts.push(`q=${encodeURIComponent(trimmed)}`);
      return requestJSON(`/v1/conversations?${parts.join("&")}`, opts);
    },

    createConversation(payload = {}, opts = {}) {
      return requestJSON("/v1/conversations", { method: "POST", body: payload, ...opts });
    },

    getConversation(id, opts = {}) {
      return requestJSON(`/v1/conversations/${encodeURIComponent(id)}`, opts);
    },

    updateConversation(id, patch, opts = {}) {
      return requestJSON(`/v1/conversations/${encodeURIComponent(id)}`, { method: "PATCH", body: patch, ...opts });
    },

    deleteConversation(id, opts = {}) {
      return requestJSON(`/v1/conversations/${encodeURIComponent(id)}`, { method: "DELETE", ...opts });
    },

    startRun(conversationId, payload, opts = {}) {
      return requestJSON(`/v1/conversations/${encodeURIComponent(conversationId)}/runs`, {
        method: "POST",
        body: payload,
        ...opts,
      });
    },

    getActiveRun(conversationId, opts = {}) {
      return requestJSON(`/v1/conversations/${encodeURIComponent(conversationId)}/runs/active`, opts);
    },

    getRun(runId, opts = {}) {
      return requestJSON(`/v1/runs/${encodeURIComponent(runId)}`, opts);
    },

    cancelRun(runId, opts = {}) {
      return requestJSON(`/v1/runs/${encodeURIComponent(runId)}/cancel`, {
        method: "POST",
        body: {},
        ...opts,
      });
    },

    async streamRunEvents(runId, { after = 0, authKey = null, signal = undefined } = {}) {
      const seq = Number.isInteger(after) && after > 0 ? after : 0;
      const query = seq > 0 ? `?after=${encodeURIComponent(String(seq))}` : "";
      return fetch(`/v1/runs/${encodeURIComponent(runId)}/events${query}`, {
        method: "GET",
        headers: buildHeaders({ authKey, json: false }),
        mode: "same-origin",
        redirect: "error",
        cache: "no-store",
        signal,
      });
    },

    async streamChat(request, { signal } = {}) {
      return fetch("/v1/chat/completions", {
        method: "POST",
        headers: buildHeaders({ json: true }),
        body: JSON.stringify(request),
        mode: "same-origin",
        redirect: "error",
        cache: "no-store",
        signal,
      });
    },
  };
}

/**
 * Pure OpenAI-compatible Server-Sent Events (SSE) stream reader,
 * resumable run SSE frame reader, incremental tool-call accumulator,
 * and canonical conversation converters.
 */

import {
  formatAttachmentUserContent,
  isSafeImageDataUrl,
  normalizeStoredAttachments,
  sanitizeAttachmentForSend,
} from "./attachments.js";
import { formatUsageLine } from "./format.js";

export function parseToolArgs(raw) {
  if (raw && typeof raw === "object") return raw;
  if (typeof raw !== "string" || !raw.trim()) return {};
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : { value: parsed };
  } catch {
    return { _raw: raw };
  }
}

export function createToolCallAccumulator() {
  const byIndex = new Map();
  const byId = new Map();
  const positions = [];
  let nextIndex = 0;

  function addDelta(deltaCalls) {
    if (!Array.isArray(deltaCalls)) return;
    for (const [position, tc] of deltaCalls.entries()) {
      if (!tc || typeof tc !== "object") continue;
      // Some streams omit indices and only send an ID on the first fragment.
      const id = typeof tc.id === "string" ? tc.id : "";
      let idx = tc.index;
      if (!Number.isInteger(idx)) {
        idx = byId.get(id) ?? positions[position] ?? position;
        const previous = byIndex.get(idx);
        if (id && previous?.id && previous.id !== id) idx = nextIndex;
      }
      nextIndex = Math.max(nextIndex, idx + 1);
      positions[position] = idx;
      let entry = byIndex.get(idx);
      if (!entry) {
        entry = {
          index: idx,
          id: "",
          type: "function",
          function: { name: "", arguments: "" },
        };
        byIndex.set(idx, entry);
      }
      if (id) {
        entry.id = id;
        byId.set(id, idx);
      }
      if (typeof tc.type === "string" && tc.type) entry.type = tc.type;
      if (tc.function && typeof tc.function === "object") {
        if (typeof tc.function.name === "string" && tc.function.name) {
          entry.function.name += tc.function.name;
        }
        if (typeof tc.function.arguments === "string") {
          entry.function.arguments += tc.function.arguments;
        }
      }
    }
  }

  function finalize() {
    return [...byIndex.values()]
      .sort((a, b) => a.index - b.index)
      .filter((entry) => entry.function.name)
      .map((entry, pos) => ({
        id: entry.id || `call_${pos}`,
        type: entry.type || "function",
        function: {
          name: entry.function.name,
          arguments: entry.function.arguments || "{}",
        },
      }));
  }

  return {
    addDelta,
    finalize,
    hasCalls: () => byIndex.size > 0,
  };
}

function interruptedPlaceholder(state) {
  switch (state) {
    case "interrupted":
    case "reloaded":
      return "[Response interrupted before completion.]";
    case "stopped":
    case "cancelled":
      return "[Response stopped by user.]";
    case "error":
      return "[Response ended with an error.]";
    case "limit":
      return "[Response reached length limit.]";
    case "empty":
      return "[No response produced.]";
    default:
      return "[Response interrupted before completion.]";
  }
}

/**
 * Convert UI turns to OpenAI-compatible message list.
 * When `forStorage` is true, retains partial turns + state/usage/details/attachments for cross-device resume.
 * When `forStorage` is false, retains interrupted/stopped/cancelled/error/limit/reloaded turns
 * with completed tool pairs and a factual placeholder if empty so follow-ups keep full context.
 */
export function turnsToMessages(turns, { forStorage = false } = {}) {
  const messages = [];
  for (const turn of turns || []) {
    if (!turn || typeof turn !== "object") continue;
    const prompt = typeof turn.prompt === "string" ? turn.prompt : "";
    const attachments = Array.isArray(turn.attachments)
      ? turn.attachments.map(sanitizeAttachmentForSend).filter(Boolean)
      : [];
    if (!forStorage) {
      if (turn.state === "waiting") continue;
      if (!prompt.trim() && !attachments.length) continue;
    }
    if (forStorage) {
      const userMsg = { role: "user", content: prompt };
      if (attachments.length) userMsg.attachments = attachments;
      messages.push(userMsg);
    } else {
      messages.push({ role: "user", content: formatAttachmentUserContent(prompt, attachments) });
    }

    const steps = Array.isArray(turn.steps) ? turn.steps : [];
    for (const step of steps) {
      const toolCalls = Array.isArray(step.tool_calls) ? step.tool_calls : [];
      if (!toolCalls.length) continue;
      const results = Array.isArray(step.results) ? step.results : [];

      if (!forStorage) {
        const completedById = new Map();
        for (const res of results) {
          if (!res || res.status === "running" || res.unmatched) continue;
          if (res.call_id && !completedById.has(res.call_id)) {
            completedById.set(res.call_id, res);
          }
        }
        const matchedCalls = [];
        const matchedResults = [];
        for (const tc of toolCalls) {
          const cid = tc?.id || "";
          if (!cid || !completedById.has(cid)) continue;
          matchedCalls.push(tc);
          matchedResults.push(completedById.get(cid));
        }
        if (!matchedCalls.length) continue;

        const stepMsg = {
          role: "assistant",
          content: step.content ? step.content : null,
          tool_calls: matchedCalls,
        };
        if (step.reasoning) stepMsg.reasoning_content = step.reasoning;
        messages.push(stepMsg);

        for (const res of matchedResults) {
          messages.push({
            role: "tool",
            tool_call_id: res.call_id,
            name: res.name,
            content: typeof res.content === "string" ? res.content : "",
          });
        }
        continue;
      }

      const stepMsg = {
        role: "assistant",
        content: step.content ? step.content : null,
        tool_calls: toolCalls,
      };
      if (step.reasoning) stepMsg.reasoning = step.reasoning;
      messages.push(stepMsg);

      for (const res of results) {
        if (!res || res.status === "running" || res.unmatched) continue;
        const toolMsg = {
          role: "tool",
          tool_call_id: res.call_id,
          name: res.name,
          content: typeof res.content === "string" ? res.content : "",
        };
        toolMsg.details = {
          ok: res.ok !== false,
          ...(res.error ? { error: res.error } : {}),
          ...(res.details && typeof res.details === "object" ? res.details : {}),
        };
        messages.push(toolMsg);
      }
    }

    const answer = typeof turn.answer === "string" ? turn.answer : "";
    const finalReasoning = turn.finalReasoning || (!steps.length ? turn.reasoning : "");
    if (!forStorage) {
      const finalMsg = {
        role: "assistant",
        content: answer.trim() ? answer : interruptedPlaceholder(turn.state),
      };
      if (finalReasoning) finalMsg.reasoning_content = finalReasoning;
      messages.push(finalMsg);
      continue;
    }

    const finalMsg = { role: "assistant", content: answer };
    if (finalReasoning) finalMsg.reasoning = finalReasoning;
    if (turn.usageRaw && typeof turn.usageRaw === "object") finalMsg.usage = turn.usageRaw;
    if (turn.state) finalMsg.state = turn.state;
    if (turn.error) finalMsg.error = turn.error;
    messages.push(finalMsg);
  }
  return messages;
}

export function buildConversationHistory(turns, systemPrompt = "") {
  const history = [];
  if (systemPrompt) history.push({ role: "system", content: systemPrompt });
  history.push(...turnsToMessages(turns, { forStorage: false }));
  return history;
}

/**
 * Reconstruct UI turn objects from persisted OpenAI-compatible `messages`.
 * When `preserveActiveWaiting` is true, keeps the final `waiting` turn and its
 * in-flight tool results live so an active server-managed run can attach smoothly.
 */
export function messagesToTurns(messages, { preserveActiveWaiting = false } = {}) {
  const turns = [];
  let current = null;
  let pendingStep = null;

  function flushTurn(isFinalTurn = false) {
    if (!current) return;
    const keepLive = Boolean(preserveActiveWaiting && isFinalTurn && current.state === "waiting");
    const reasonParts = [];
    for (const s of current.steps) {
      if (s.reasoning) reasonParts.push(s.reasoning);
      for (const r of s.results || []) {
        if (!keepLive && (r._missing || r.status === "running")) {
          r.status = "done";
          r.ok = false;
          r.unmatched = true;
          if (!r.error) r.error = "Interrupted.";
        } else if (keepLive && r._missing) {
          r.status = "running";
          r.ok = true;
        }
        delete r._missing;
      }
    }
    if (current.finalReasoning) reasonParts.push(current.finalReasoning);
    current.reasoning = reasonParts.join("\n\n");
    if (current.state === "waiting") {
      if (!keepLive) current.state = "reloaded";
    } else if (!current.state) {
      current.state = current.answer.trim() ? "complete" : "empty";
    }
    turns.push(current);
    current = null;
    pendingStep = null;
  }

  for (const msg of messages || []) {
    if (!msg || typeof msg !== "object") continue;
    const role = msg.role;
    if (role === "system" || role === "developer") continue;

    if (role === "user") {
      flushTurn(false);
      let prompt = "";
      const attachments = normalizeStoredAttachments(msg.attachments);
      if (typeof msg.content === "string") {
        prompt = msg.content;
      } else if (Array.isArray(msg.content)) {
        const textParts = [];
        const hasStoredImages = attachments.some((a) => a.kind === "image");
        for (const p of msg.content) {
          if (typeof p?.text === "string") {
            textParts.push(p.text);
          } else if (p?.type === "image_url" && isSafeImageDataUrl(p?.image_url?.url) && !hasStoredImages) {
            const url = p.image_url.url.trim();
            const ext = url.slice(11, url.indexOf(";")).toLowerCase();
            attachments.push(...normalizeStoredAttachments([{
              kind: "image", name: `image-${attachments.length + 1}.${ext}`, data_url: url,
            }]));
          }
        }
        prompt = textParts.join("\n");
      }
      current = {
        prompt,
        attachments,
        answer: "",
        reasoning: "",
        finalReasoning: "",
        steps: [],
        state: "interrupted",
        error: "",
        usage: "",
        usageRaw: null,
        thinkingDurationMs: null,
      };
      continue;
    }

    if (!current) continue;

    if (role === "assistant") {
      const msgReasoning = typeof msg.reasoning === "string"
        ? msg.reasoning
        : (typeof msg.reasoning_content === "string" ? msg.reasoning_content : "");
      const toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls.filter((tc) => tc?.function) : [];

      if (toolCalls.length > 0) {
        pendingStep = {
          content: typeof msg.content === "string" ? msg.content : "",
          reasoning: msgReasoning,
          tool_calls: toolCalls,
          results: toolCalls.map((tc, i) => ({
            call_id: tc.id || `call_${i}`,
            name: tc.function?.name || "tool",
            arguments: typeof tc.function?.arguments === "string"
              ? tc.function.arguments
              : JSON.stringify(tc.function?.arguments || {}),
            status: "done",
            ok: true,
            content: "",
            error: null,
            details: null,
            _missing: true,
          })),
        };
        current.steps.push(pendingStep);
      } else {
        current.answer = typeof msg.content === "string" ? msg.content : "";
        current.finalReasoning = msgReasoning;
        current.usageRaw = msg.usage && typeof msg.usage === "object" ? msg.usage : null;
        current.usage = current.usageRaw ? formatUsageLine(current.usageRaw) : "";
        current.error = typeof msg.error === "string" ? msg.error : "";
        current.state = typeof msg.state === "string" && msg.state
          ? msg.state
          : (current.answer.trim() ? "complete" : "empty");
        pendingStep = null;
      }
      continue;
    }

    if (role === "tool" && pendingStep) {
      const callId = msg.tool_call_id || "";
      let target = pendingStep.results.find((r) => r.call_id === callId);
      if (!target) {
        target = {
          call_id: callId || `call_${pendingStep.results.length}`,
          name: msg.name || "tool",
          arguments: "{}",
          status: "done",
          ok: true,
          content: "",
          error: null,
          details: null,
        };
        pendingStep.results.push(target);
      }
      target._missing = false;
      target.status = msg.details?.status === "running" ? "running" : "done";
      target.content = typeof msg.content === "string" ? msg.content : "";
      if (msg.details && typeof msg.details === "object") {
        target.ok = msg.details.ok !== false && target.status !== "running";
        target.error = typeof msg.details.error === "string" ? msg.details.error : null;
        target.details = msg.details;
      }
    }
  }

  flushTurn(true);
  return turns;
}

export function completedTurnState(turn, reason) {
  if (reason === "tool_calls") return "tool_calls";
  if (reason === "length") return "limit";
  if (reason !== "stop") return "interrupted";
  return turn.answer.trim() ? "complete" : "empty";
}

export async function readSSEStream(response, { onEvent, onDone, isCancelled = () => false }) {
  if (!response.body || !response.headers.get("Content-Type")?.startsWith("text/event-stream")) {
    throw new Error("Server did not return an event stream.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  function processLine(rawLine) {
    const line = rawLine.trim();
    if (!line.startsWith("data:")) return false;
    const data = line.slice(5).trim();
    if (data === "[DONE]") {
      onDone();
      return true;
    }
    if (data) onEvent(JSON.parse(data));
    return false;
  }

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (isCancelled()) return "cancelled";
      if (done) {
        if (buffer.trim()) {
          if (processLine(buffer)) return "done";
        }
        return "interrupted";
      }
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, end);
        buffer = buffer.slice(end + 1);
        if (processLine(line)) return "done";
        if (isCancelled()) return "cancelled";
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

/**
 * Parse named Server-Sent Event frames (`id:`, `event:`, `data:`) from
 * `GET /v1/runs/{run_id}/events`. Ignores `: keepalive` comment lines.
 */
export async function readRunEventStream(response, { onEvent, isCancelled = () => false }) {
  if (!response.body || !response.headers.get("Content-Type")?.startsWith("text/event-stream")) {
    throw new Error("Server did not return an event stream.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let currentId = null;
  let currentEvent = "message";
  let dataLines = [];
  let sawTerminal = false;

  function dispatchFrame() {
    if (!dataLines.length) {
      currentId = null;
      currentEvent = "message";
      return false;
    }
    const rawData = dataLines.join("\n").trim();
    const id = currentId;
    const event = currentEvent || "message";
    currentId = null;
    currentEvent = "message";
    dataLines = [];
    if (!rawData) return false;
    let parsed = null;
    try {
      parsed = JSON.parse(rawData);
    } catch {
      return false;
    }
    if (event === "done" || event === "cancelled" || event === "error" ||
        (event === "snapshot" && parsed?.status && parsed.status !== "running")) {
      sawTerminal = true;
    }
    if (typeof onEvent === "function") {
      onEvent({ id, event, data: parsed });
    }
    return sawTerminal;
  }

  function processLine(rawLine) {
    const line = rawLine.endsWith("\r") ? rawLine.slice(0, -1) : rawLine;
    if (line === "") {
      return dispatchFrame();
    }
    if (line.startsWith(":")) {
      return false;
    }
    const colon = line.indexOf(":");
    const field = colon >= 0 ? line.slice(0, colon) : line;
    let val = colon >= 0 ? line.slice(colon + 1) : "";
    if (val.startsWith(" ")) val = val.slice(1);
    if (field === "id") {
      const parsedId = Number.parseInt(val, 10);
      currentId = Number.isInteger(parsedId) ? parsedId : null;
    } else if (field === "event") {
      currentEvent = val || "message";
    } else if (field === "data") {
      dataLines.push(val);
    }
    return false;
  }

  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (isCancelled()) return "cancelled";
      if (done) {
        if (buffer) {
          for (const tailLine of buffer.split("\n")) {
            if (processLine(tailLine)) return "done";
          }
        }
        if (dispatchFrame()) return "done";
        return sawTerminal ? "done" : "eof";
      }
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, end);
        buffer = buffer.slice(end + 1);
        if (processLine(line)) return "done";
        if (isCancelled()) return "cancelled";
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

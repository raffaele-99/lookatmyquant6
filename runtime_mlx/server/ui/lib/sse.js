/**
 * Pure OpenAI-compatible Server-Sent Events (SSE) stream reader,
 * incremental tool-call accumulator, and canonical conversation converters.
 */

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

  function addDelta(deltaCalls) {
    if (!Array.isArray(deltaCalls)) return;
    for (const tc of deltaCalls) {
      if (!tc || typeof tc !== "object") continue;
      const idx = Number.isInteger(tc.index) ? tc.index : byIndex.size;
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
      if (typeof tc.id === "string" && tc.id) entry.id = tc.id;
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

/**
 * Convert UI turns to OpenAI-compatible message list.
 * When `forStorage` is true, retains partial turns + state/usage/details for cross-device resume.
 */
export function turnsToMessages(turns, { forStorage = false } = {}) {
  const messages = [];
  for (const turn of turns || []) {
    if (!forStorage && turn.state !== "complete") continue;
    messages.push({ role: "user", content: turn.prompt });

    const steps = Array.isArray(turn.steps) ? turn.steps : [];
    for (const step of steps) {
      const toolCalls = Array.isArray(step.tool_calls) ? step.tool_calls : [];
      if (!toolCalls.length) continue;
      const stepMsg = {
        role: "assistant",
        content: step.content ? step.content : null,
        tool_calls: toolCalls,
      };
      if (step.reasoning) {
        if (forStorage) stepMsg.reasoning = step.reasoning;
        else stepMsg.reasoning_content = step.reasoning;
      }
      messages.push(stepMsg);

      const results = Array.isArray(step.results) ? step.results : [];
      for (const res of results) {
        if (res.status === "running") continue;
        const toolMsg = {
          role: "tool",
          tool_call_id: res.call_id,
          name: res.name,
          content: typeof res.content === "string" ? res.content : "",
        };
        if (forStorage) {
          toolMsg.details = {
            ok: res.ok !== false,
            ...(res.error ? { error: res.error } : {}),
            ...(res.details && typeof res.details === "object" ? res.details : {}),
          };
        }
        messages.push(toolMsg);
      }
    }

    const hasFinal = Boolean(turn.answer) || Boolean(turn.reasoning) || turn.state === "complete" || forStorage;
    if (hasFinal) {
      const finalMsg = {
        role: "assistant",
        content: turn.answer || "",
      };
      const finalReasoning = steps.length ? (turn.finalReasoning || "") : (turn.reasoning || "");
      if (finalReasoning) {
        if (forStorage) finalMsg.reasoning = finalReasoning;
        else finalMsg.reasoning_content = finalReasoning;
      }
      if (forStorage) {
        if (turn.usageRaw && typeof turn.usageRaw === "object") finalMsg.usage = turn.usageRaw;
        if (turn.state) finalMsg.state = turn.state;
        if (turn.error) finalMsg.error = turn.error;
      }
      messages.push(finalMsg);
    }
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
 */
export function messagesToTurns(messages) {
  const turns = [];
  let current = null;
  let pendingStep = null;

  function flushTurn() {
    if (!current) return;
    const reasonParts = [];
    for (const s of current.steps) {
      if (s.reasoning) reasonParts.push(s.reasoning);
      for (const r of s.results || []) {
        if (r._missing || r.status === "running") {
          r.status = "done";
          r.ok = false;
          if (!r.error) r.error = "Interrupted.";
        }
        delete r._missing;
      }
    }
    if (current.finalReasoning) reasonParts.push(current.finalReasoning);
    current.reasoning = reasonParts.join("\n\n");
    if (current.state === "waiting") {
      current.state = "reloaded";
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
      flushTurn();
      const prompt = typeof msg.content === "string"
        ? msg.content
        : Array.isArray(msg.content)
          ? msg.content.map((p) => (typeof p?.text === "string" ? p.text : "")).join("\n")
          : "";
      current = {
        prompt,
        answer: "",
        reasoning: "",
        finalReasoning: "",
        steps: [],
        state: "interrupted",
        error: "",
        usage: "",
        usageRaw: null,
      };
      continue;
    }

    if (!current) continue;

    if (role === "assistant") {
      const msgReasoning = typeof msg.reasoning === "string"
        ? msg.reasoning
        : (typeof msg.reasoning_content === "string" ? msg.reasoning_content : "");
      const toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];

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

  flushTurn();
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

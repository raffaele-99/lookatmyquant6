import { createActivityLight, h, icon } from "../lib/dom.js";
import { extractHostname } from "../lib/format.js";
import { parseToolArgs } from "../lib/sse.js";
import { prefersReducedMotion } from "../lib/viewport.js";
import { ToolDisclosure, destroyToolDisclosure, updateToolDisclosure } from "./tool_disclosure.js";

const LIVE_SNIPPET_LIMIT = 72;
const QUERY_SNIPPET_LIMIT = 54;

function truncateInline(text, limit) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return "";
  return clean.length > limit ? `${clean.slice(0, limit - 1).trimEnd()}…` : clean;
}

/**
 * Extracts a concise 1-line live snippet from the most recent meaningful line
 * of streaming reasoning so collapsed thinking shows real-time progress.
 */
export function extractLiveThinkingSnippet(reasoning, maxLen = LIVE_SNIPPET_LIMIT) {
  const raw = String(reasoning || "").trim();
  if (!raw) return "";
  const lines = raw.split(/\r?\n/);
  let chosen = "";
  for (let i = lines.length - 1; i >= 0; i--) {
    const cleaned = lines[i]
      .replace(/^\s*(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s+)+/, "")
      .replace(/[*_`]+/g, "")
      .replace(/\s+/g, " ")
      .trim();
    if (cleaned.length >= 4) {
      chosen = cleaned;
      break;
    }
  }
  if (!chosen) {
    chosen = raw.replace(/[*_`]+/g, "").replace(/\s+/g, " ").trim();
  }
  return truncateInline(chosen, maxLen);
}

/**
 * Builds the exact chronological timeline of thinking and tool items for one turn:
 * Round 0 thinking -> Round 0 tools -> Round 1 thinking -> Round 1 tools -> Final thinking.
 */
export function buildActivityTimeline(turn) {
  const items = [];
  const steps = Array.isArray(turn?.steps) ? turn.steps : [];

  for (let si = 0; si < steps.length; si++) {
    const step = steps[si];
    const stepReasoning = typeof step?.reasoning === "string" ? step.reasoning.trim() : "";
    if (stepReasoning) {
      items.push({
        kind: "thinking",
        key: `think:${si}`,
        text: stepReasoning,
      });
    }
    const results = Array.isArray(step?.results) ? step.results : [];
    for (let ri = 0; ri < results.length; ri++) {
      const res = results[ri];
      if (!res || typeof res !== "object") continue;
      items.push({
        kind: "tool",
        key: `tool:${si}:${res.call_id || ri}`,
        result: res,
      });
    }
  }

  const trailingRaw = steps.length > 0
    ? (typeof turn?.finalReasoning === "string" ? turn.finalReasoning : "")
    : (typeof turn?.finalReasoning === "string" && turn.finalReasoning.trim()
        ? turn.finalReasoning
        : (typeof turn?.reasoning === "string" ? turn.reasoning : ""));
  const trailingReasoning = trailingRaw.trim();
  if (trailingReasoning) {
    items.push({
      kind: "thinking",
      key: `think:final:${steps.length}`,
      text: trailingReasoning,
    });
  }

  return items;
}

function describeRunningTools(runningTools) {
  const first = runningTools[0];
  const args = parseToolArgs(first.arguments);
  const extra = runningTools.length > 1 ? ` (+${runningTools.length - 1})` : "";
  if (first.name === "web_search") {
    const q = truncateInline(first.details?.query || args.query || "", QUERY_SNIPPET_LIMIT);
    return q ? `Searching "${q}"…${extra}` : `Searching…${extra}`;
  }
  if (first.name === "web_fetch") {
    const rawUrl = first.details?.final_url || first.details?.url || args.url || "";
    const host = extractHostname(rawUrl);
    return host ? `Fetching ${host}…${extra}` : `Fetching page…${extra}`;
  }
  if (first.name === "mail_search") {
    const q = truncateInline(first.details?.query || args.query || args.subject || args.sender || "", QUERY_SNIPPET_LIMIT);
    return q ? `Searching mail "${q}"…${extra}` : `Searching mail…${extra}`;
  }
  if (first.name === "mail_read") {
    return `Reading email…${extra}`;
  }
  if (first.name === "mail_list_folders") {
    return `Listing mail folders…${extra}`;
  }
  if (first.name === "files_search") {
    const q = truncateInline(first.details?.query || args.query || "", QUERY_SNIPPET_LIMIT);
    return q ? `Searching files "${q}"…${extra}` : `Searching files…${extra}`;
  }
  if (first.name === "files_read") {
    const rawPath = String(first.details?.path || args.path || "").trim();
    const leaf = rawPath ? rawPath.split("/").pop() : "";
    return leaf ? `Reading ${truncateInline(leaf, 42)}…${extra}` : `Reading file…${extra}`;
  }
  return `Running ${first.name || "tool"}…${extra}`;
}

/**
 * Formats the collapsed 1-line header for both live-working and finished states.
 */
export function formatActivitySummary(turn, items) {
  const isWaiting = turn?.state === "waiting";
  const hasAnswer = Boolean(turn?.answer && String(turn.answer).trim());
  const runningTools = [];
  let hasThinking = false;
  let lastThinkingText = "";
  let searchCount = 0;
  let fetchCount = 0;
  let mailCount = 0;
  let fileCount = 0;
  let otherToolCount = 0;

  for (const item of items) {
    if (item.kind === "thinking") {
      hasThinking = true;
      lastThinkingText = item.text;
    } else if (item.kind === "tool") {
      const res = item.result;
      if (res.status === "running") runningTools.push(res);
      if (res.name === "web_search") searchCount++;
      else if (res.name === "web_fetch") fetchCount++;
      else if (String(res.name || "").startsWith("mail_")) mailCount++;
      else if (String(res.name || "").startsWith("files_")) fileCount++;
      else otherToolCount++;
    }
  }

  const isWorking = isWaiting && (!hasAnswer || runningTools.length > 0);
  if (isWorking) {
    if (runningTools.length > 0) {
      return {
        working: true,
        lead: describeRunningTools(runningTools),
        snippet: "",
      };
    }
    const snippet = items.at(-1)?.kind === "thinking" ? extractLiveThinkingSnippet(lastThinkingText) : "";
    return {
      working: true,
      lead: snippet ? "Thinking" : "Thinking…",
      snippet: snippet ? `"${snippet}"` : "",
    };
  }

  const parts = [];
  const totalTools = searchCount + fetchCount + mailCount + fileCount + otherToolCount;
  if (hasThinking) {
    const durMs = Number.isFinite(turn?.thinkingDurationMs) && turn.thinkingDurationMs >= 200
      ? turn.thinkingDurationMs
      : null;
    if (totalTools === 0 && durMs !== null) {
      parts.push(`Thought for ${(durMs / 1000).toFixed(1)}s`);
    } else {
      parts.push("Thought");
    }
  }
  if (searchCount > 0) parts.push(`${searchCount} ${searchCount === 1 ? "search" : "searches"}`);
  if (fetchCount > 0) parts.push(`${fetchCount} ${fetchCount === 1 ? "page" : "pages"}`);
  if (mailCount > 0) parts.push(`${mailCount} ${mailCount === 1 ? "email" : "emails"}`);
  if (fileCount > 0) parts.push(`${fileCount} ${fileCount === 1 ? "file" : "files"}`);
  if (otherToolCount > 0) parts.push(`${otherToolCount} ${otherToolCount === 1 ? "tool" : "tools"}`);

  return {
    working: false,
    lead: parts.join(" · ") || "Activity",
    snippet: "",
  };
}

/**
 * Unified collapsible chronological Activity block (live working preview ->
 * compact finished summary -> expandable thinking & tool timeline).
 */
export function ActivityBlock() {
  const light = createActivityLight({ className: "activity-block__light", period: 1650 });
  light.el.hidden = true;
  const doneIconHost = h(
    "span",
    { className: "activity-block__icon", "aria-hidden": "true" },
    icon("spark", "icon--sm"),
  );
  const leadEl = h("span", { className: "activity-block__lead" });
  const sepEl = h("span", { className: "activity-block__sep", hidden: true, "aria-hidden": "true" }, "·");
  const snippetEl = h("span", { className: "activity-block__snippet", hidden: true });
  const titleWrap = h("span", { className: "activity-block__title" }, leadEl, sepEl, snippetEl);
  const chevronEl = icon("chevron", "icon--sm activity-block__chevron");

  const summaryEl = h(
    "summary",
    { className: "activity-block__summary" },
    light.el,
    doneIconHost,
    titleWrap,
    chevronEl,
  );
  const timelineEl = h("div", { className: "activity-block__timeline" });
  const detailsEl = h("details", { className: "activity-block", hidden: true }, summaryEl, timelineEl);

  detailsEl._activityState = {
    light,
    doneIconHost,
    leadEl,
    sepEl,
    snippetEl,
    timelineEl,
    nodesByKey: new Map(),
    orderedKeys: [],
    lastLead: null,
    lastSnippet: null,
    lastWorking: null,
  };

  return detailsEl;
}

export function updateActivityBlock(detailsEl, turn, { reducedMotion = null } = {}) {
  const state = detailsEl?._activityState;
  if (!state) return false;

  const reduced = typeof reducedMotion === "boolean" ? reducedMotion : prefersReducedMotion();
  const items = buildActivityTimeline(turn);
  if (!items.length) {
    detailsEl.hidden = true;
    delete detailsEl.dataset.working;
    state.light.el.hidden = true;
    state.light.setActive(false);
    if (state.nodesByKey.size > 0) {
      for (const entry of state.nodesByKey.values()) {
        if (entry.kind === "tool") destroyToolDisclosure(entry.chip);
        entry.node.remove();
      }
      state.nodesByKey.clear();
      state.orderedKeys = [];
    }
    return false;
  }

  detailsEl.hidden = false;
  const { working, lead, snippet } = formatActivitySummary(turn, items);

  if (working) detailsEl.dataset.working = "true";
  else delete detailsEl.dataset.working;

  state.light.el.hidden = !working;
  state.light.setActive(working, { reducedMotion: reduced });
  state.doneIconHost.hidden = working;

  if (lead !== state.lastLead) {
    state.lastLead = lead;
    state.leadEl.textContent = lead;
  }
  if (snippet !== state.lastSnippet) {
    state.lastSnippet = snippet;
    state.sepEl.hidden = !snippet;
    state.snippetEl.hidden = !snippet;
    state.snippetEl.textContent = snippet;
  }
  state.lastWorking = working;

  // Keyed reconciliation of timeline nodes in exact chronological order.
  const nextKeys = [];
  const seen = new Set();

  for (const item of items) {
    seen.add(item.key);
    nextKeys.push(item.key);
    let entry = state.nodesByKey.get(item.key);

    if (item.kind === "thinking") {
      if (!entry || entry.kind !== "thinking") {
        if (entry?.kind === "tool") destroyToolDisclosure(entry.chip);
        const textEl = h("div", { className: "activity-step__text" }, item.text);
        const node = h("div", { className: "activity-step activity-step--thinking" }, textEl);
        entry = { kind: "thinking", node, textEl, lastText: item.text };
        state.nodesByKey.set(item.key, entry);
      } else if (entry.lastText !== item.text) {
        entry.lastText = item.text;
        entry.textEl.textContent = item.text;
      }
    } else if (item.kind === "tool") {
      const res = item.result;
      const toolProps = {
        name: res.name,
        argumentsText: res.arguments,
        status: res.status || "done",
        ok: res.ok !== false,
        content: res.content || "",
        error: res.error || null,
        details: res.details || null,
      };
      if (!entry || entry.kind !== "tool") {
        const chip = ToolDisclosure(toolProps);
        const node = h("div", { className: "activity-step activity-step--tool" }, chip);
        entry = { kind: "tool", node, chip };
        state.nodesByKey.set(item.key, entry);
      } else {
        updateToolDisclosure(entry.chip, toolProps);
      }
    }
  }

  for (const [key, entry] of state.nodesByKey.entries()) {
    if (!seen.has(key)) {
      if (entry.kind === "tool") destroyToolDisclosure(entry.chip);
      entry.node.remove();
      state.nodesByKey.delete(key);
    }
  }

  const orderChanged =
    nextKeys.length !== state.orderedKeys.length ||
    nextKeys.some((k, idx) => state.orderedKeys[idx] !== k);
  if (orderChanged) {
    state.orderedKeys = nextKeys;
    // Appending a round must keep keyboard focus inside an earlier disclosure.
    for (const [i, key] of nextKeys.entries()) {
      const node = state.nodesByKey.get(key).node;
      const current = state.timelineEl.children[i];
      if (node === current) continue;
      if (current) state.timelineEl.insertBefore(node, current);
      else state.timelineEl.append(node);
    }
  }

  return true;
}

export function setActivityBlockReducedMotion(detailsEl, reduced) {
  const state = detailsEl?._activityState;
  if (!state) return;
  state.light.setActive(!state.light.el.hidden, { reducedMotion: Boolean(reduced) });
  for (const entry of state.nodesByKey.values()) {
    if (entry.kind === "tool" && entry.chip?._toolState?.light) {
      entry.chip._toolState.light.setActive(entry.chip.className.includes("tool-chip--running"), {
        reducedMotion: Boolean(reduced),
      });
    }
  }
}

export function destroyActivityBlock(detailsEl) {
  const state = detailsEl?._activityState;
  if (!state) return;
  state.light.destroy();
  for (const entry of state.nodesByKey.values()) {
    if (entry.kind === "tool") destroyToolDisclosure(entry.chip);
  }
  state.nodesByKey.clear();
  state.orderedKeys = [];
}

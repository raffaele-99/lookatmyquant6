import { createActivityLight, h, icon } from "../lib/dom.js";
import { extractHostname, fmtBytes, safeHttpUrl } from "../lib/format.js";
import { parseToolArgs } from "../lib/sse.js";
import { prefersReducedMotion } from "../lib/viewport.js";
import { Badge, StatusDot } from "./badge.js";

const MAX_PREVIEW_CHARS = 600;
const MAX_PREVIEW_LINES = 10;
const MAX_VISIBLE_RESULTS = 8;
const TRUNCATION_NOTICE_RE = /\n*\[\s*Output truncated:[^\]]*\]\s*$/i;

function truncateQuery(text, limit = 64) {
  const clean = String(text || "").replace(/\s+/g, " ").trim();
  if (!clean) return "";
  return clean.length > limit ? `${clean.slice(0, limit - 1)}…` : clean;
}

function truncateExcerpt(text) {
  const raw = String(text || "").trim();
  if (!raw) return "";
  const lines = raw.split(/\r?\n/);
  const clippedLines = lines.slice(0, MAX_PREVIEW_LINES).join("\n");
  if (clippedLines.length > MAX_PREVIEW_CHARS) {
    return `${clippedLines.slice(0, MAX_PREVIEW_CHARS - 1).trimEnd()}…`;
  }
  return lines.length > MAX_PREVIEW_LINES ? `${clippedLines}\n…` : clippedLines;
}

function parseSearchContent(content) {
  if (typeof content !== "string") return { results: null, truncated: false };
  const truncated = TRUNCATION_NOTICE_RE.test(content);
  const cleaned = truncated ? content.replace(TRUNCATION_NOTICE_RE, "").trim() : content.trim();
  if (!cleaned.startsWith("[")) return { results: null, truncated };
  try {
    const parsed = JSON.parse(cleaned);
    if (Array.isArray(parsed)) return { results: parsed, truncated };
  } catch {
    return { results: null, truncated };
  }
  return { results: null, truncated };
}

function renderSearchBody(parsed, content, ok, error, details) {
  if (!ok) {
    return h("p", { className: "tool-chip__note tool-chip__note--danger" }, truncateExcerpt(error || content || "Search failed."));
  }
  const { results, truncated } = parsed;
  if (!results) {
    return h("p", { className: "tool-chip__note" }, truncateExcerpt(content || "No results."));
  }
  if (!results.length) {
    return h("p", { className: "tool-chip__note" }, "No results found.");
  }

  const items = results.slice(0, MAX_VISIBLE_RESULTS).map((item) => {
    const title = String(item?.title || item?.url || "Result").trim();
    const href = safeHttpUrl(item?.url);
    const host = extractHostname(item?.url);
    const desc = typeof item?.description === "string" ? item.description.trim() : "";

    const titleNode = href
      ? h(
        "a",
        {
          className: "tool-result__link",
          href,
          target: "_blank",
          rel: "noopener noreferrer",
        },
        title,
      )
      : h("span", { className: "tool-result__title" }, title);

    return h(
      "li",
      { className: "tool-result" },
      h("div", { className: "tool-result__head" }, titleNode, host ? h("span", { className: "tool-result__host" }, host) : null),
      desc ? h("p", { className: "tool-result__desc" }, desc) : null,
    );
  });

  const nodes = [h("ul", { className: "tool-results" }, items)];
  const extras = [];
  if (results.length > MAX_VISIBLE_RESULTS) extras.push(`+${results.length - MAX_VISIBLE_RESULTS} more`);
  if (truncated || details?.truncated) extras.push("Truncated");
  if (extras.length) {
    nodes.push(h("p", { className: "tool-chip__note" }, extras.join(" · ")));
  }
  return nodes;
}

function renderFetchBody(url, content, ok, error, details) {
  const targetUrl = details?.final_url || details?.url || url || "";
  const href = ok ? safeHttpUrl(targetUrl) : null;
  const urlRow = href
    ? h(
      "a",
      {
        className: "tool-fetch__url",
        href,
        target: "_blank",
        rel: "noopener noreferrer",
      },
      targetUrl,
    )
    : (targetUrl ? h("span", { className: "tool-fetch__url tool-fetch__url--plain" }, targetUrl) : null);

  if (!ok) {
    return [
      urlRow,
      h("p", { className: "tool-chip__note tool-chip__note--danger" }, truncateExcerpt(error || content || "Fetch failed.")),
    ];
  }

  const preview = truncateExcerpt(content);
  return [
    urlRow,
    preview ? h("div", { className: "tool-chip__preview" }, preview) : h("p", { className: "tool-chip__note" }, "Empty response."),
  ];
}

function buildContent(
  { name, argumentsText, status = "running", ok = true, content = "", error = null, details = null },
  runningLight,
) {
  const args = parseToolArgs(argumentsText);
  const isRunning = status === "running";
  const isError = !isRunning && !ok;

  let summaryIcon = "search";
  let summaryLabel = name || "Tool";
  const summaryBadges = [];
  let bodyNodes = [];

  if (name === "web_search") {
    summaryIcon = "search";
    const query = truncateQuery(details?.query || args.query || "");
    const parsed = isRunning ? { results: null, truncated: false } : parseSearchContent(content);
    if (isRunning) {
      summaryLabel = query ? `Searching "${query}"` : "Searching…";
    } else if (isError) {
      summaryLabel = query ? `Search failed · "${query}"` : "Search failed";
    } else {
      const count = Number.isInteger(details?.result_count)
        ? details.result_count
        : (Array.isArray(parsed.results) ? parsed.results.length : 0);
      summaryLabel = query ? `Searched "${query}"` : "Searched web";
      summaryBadges.push(
        Badge({
          label: count > 0 ? `${count} ${count === 1 ? "result" : "results"}` : "No results",
          tone: "neutral",
        }),
      );
      if (parsed.truncated || details?.truncated) {
        summaryBadges.push(Badge({ label: "Truncated", tone: "warn" }));
      }
    }
    bodyNodes = isRunning ? [] : [renderSearchBody(parsed, content, ok, error, details)];
  } else if (name === "web_fetch") {
    summaryIcon = "globe";
    const rawUrl = details?.final_url || details?.url || args.url || "";
    const host = extractHostname(rawUrl);
    if (isRunning) {
      summaryLabel = `Fetching ${host}`;
    } else if (isError) {
      summaryLabel = `Fetch failed · ${host}`;
    } else {
      summaryLabel = `Fetched ${host}`;
      if (Number.isFinite(details?.output_bytes) && details.output_bytes > 0) {
        summaryBadges.push(Badge({ label: fmtBytes(details.output_bytes), tone: "neutral" }));
      }
    }
    bodyNodes = isRunning ? [] : renderFetchBody(rawUrl, content, ok, error, details);
  } else {
    summaryIcon = "link";
    summaryLabel = isRunning ? `Running ${name}` : (isError ? `${name} failed` : name);
    bodyNodes = isRunning ? [] : [h("div", { className: "tool-chip__preview" }, truncateExcerpt(error || content || "Done."))];
  }

  const leadingNode = isRunning
    ? runningLight.el
    : isError
      ? StatusDot({ tone: "danger" })
      : icon(summaryIcon, "icon--sm");

  const summaryChildren = [
    leadingNode,
    h("span", { className: "tool-chip__label" }, summaryLabel),
    ...summaryBadges,
    !isRunning ? icon("chevron", "icon--sm tool-chip__chevron") : null,
  ];

  const classes = ["tool-chip"];
  if (isRunning) classes.push("tool-chip--running");
  if (isError) classes.push("tool-chip--error");

  return {
    classes: classes.join(" "),
    summaryChildren,
    bodyNodes,
    isRunning,
  };
}

function sameProps(prev, next) {
  if (!prev) return false;
  if (
    prev.name !== next.name ||
    prev.argumentsText !== next.argumentsText ||
    prev.status !== next.status ||
    prev.ok !== next.ok ||
    prev.content !== next.content ||
    prev.error !== next.error
  ) {
    return false;
  }
  const pd = prev.details || null;
  const nd = next.details || null;
  if (pd === nd) return true;
  if (!pd || !nd) return false;
  return (
    pd.query === nd.query &&
    pd.url === nd.url &&
    pd.final_url === nd.final_url &&
    pd.result_count === nd.result_count &&
    pd.output_bytes === nd.output_bytes &&
    Boolean(pd.truncated) === Boolean(nd.truncated)
  );
}

/**
 * Reusable collapsible inline tool-activity chip with stable running ActivityLight
 * and strict input diffing (zero DOM churn on unchanged SSE frames).
 */
export function ToolDisclosure(props) {
  const summary = h("summary", { className: "tool-chip__summary" });
  const body = h("div", { className: "tool-chip__body" });
  const detailsEl = h("details", { className: "tool-chip" }, summary, body);
  detailsEl._toolState = {
    light: createActivityLight({ period: 1450 }),
    lastProps: null,
  };
  updateToolDisclosure(detailsEl, props);
  return detailsEl;
}

export function updateToolDisclosure(detailsEl, props) {
  let state = detailsEl._toolState;
  if (!state) {
    state = { light: createActivityLight({ period: 1450 }), lastProps: null };
    detailsEl._toolState = state;
  }

  const normalized = {
    name: props.name || "",
    argumentsText: props.argumentsText || "",
    status: props.status || "running",
    ok: props.ok !== false,
    content: props.content || "",
    error: props.error || null,
    details: props.details || null,
  };

  const isRunning = normalized.status === "running";
  state.light.setActive(isRunning, { reducedMotion: prefersReducedMotion() });
  if (sameProps(state.lastProps, normalized)) return;
  state.lastProps = normalized;

  const { classes, summaryChildren, bodyNodes } = buildContent(normalized, state.light);
  detailsEl.className = classes;
  const summary = detailsEl.firstElementChild;
  const body = detailsEl.lastElementChild;
  if (summary) summary.replaceChildren(...summaryChildren.filter(Boolean));
  if (body) {
    body.hidden = isRunning;
    body.replaceChildren(...bodyNodes.flat().filter(Boolean));
  }
}

export function destroyToolDisclosure(detailsEl) {
  detailsEl?._toolState?.light?.destroy();
}

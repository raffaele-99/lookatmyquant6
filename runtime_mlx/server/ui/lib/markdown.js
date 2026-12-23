import { announce, downloadTextFile, h } from "./dom.js";

const LANG_EXT = {
  py: "py",
  python: "py",
  js: "js",
  javascript: "js",
  mjs: "mjs",
  ts: "ts",
  typescript: "ts",
  tsx: "tsx",
  jsx: "jsx",
  swift: "swift",
  rs: "rs",
  rust: "rs",
  go: "go",
  c: "c",
  cpp: "cpp",
  cxx: "cpp",
  h: "h",
  java: "java",
  kt: "kt",
  rb: "rb",
  ruby: "rb",
  sh: "sh",
  bash: "sh",
  zsh: "zsh",
  shell: "sh",
  json: "json",
  yaml: "yml",
  yml: "yml",
  toml: "toml",
  xml: "xml",
  html: "html",
  css: "css",
  sql: "sql",
  md: "md",
  markdown: "md",
  csv: "csv",
  diff: "diff",
  patch: "patch",
};

const SCHEME_SEP = ":" + "/" + "/";
const ASCII_PUNCT_RE = /[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/;
const WORD_CHAR_RE = /[\p{L}\p{N}]/u;
const EXPLICIT_SCHEME_RE = /^[a-z][a-z0-9+.-]*:/i;
const MAX_BLOCKQUOTE_DEPTH = 8;

const DEFAULT_INLINE_CTX = Object.freeze({
  inLink: false,
  inStrong: false,
  inEm: false,
  inDel: false,
});

function isWordChar(ch) {
  return Boolean(ch) && WORD_CHAR_RE.test(ch);
}

function isSpace(ch) {
  return ch === " " || ch === "\t" || ch === "\n" || ch === "\r";
}

function unescapeMarkdown(str) {
  return str.replace(/\\([!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~])/g, "$1");
}

function countChar(str, target) {
  let count = 0;
  for (let i = 0; i < str.length; i++) {
    if (str[i] === target) count++;
  }
  return count;
}

function startsWithHttpScheme(text, pos) {
  const slice = text.slice(pos, pos + 8).toLowerCase();
  if (slice.startsWith("https" + SCHEME_SEP)) return 8;
  if (slice.startsWith("http" + SCHEME_SEP)) return 7;
  return 0;
}

/**
 * Validate link destinations: allow only http:, https:, and mailto: URLs.
 * Disallowed schemes (javascript:, data:, vbscript:, etc.) return null.
 */
function safeLinkUrl(raw) {
  if (typeof raw !== "string") return null;
  let candidate = raw.trim();
  if (candidate.startsWith("<") && candidate.endsWith(">")) {
    candidate = candidate.slice(1, -1).trim();
  }
  candidate = unescapeMarkdown(candidate);
  if (!candidate || /[\s\u0000-\u001f\u007f]/.test(candidate)) return null;

  const lower = candidate.toLowerCase();
  if (lower.startsWith("mailto:")) {
    const rest = candidate.slice(7);
    const addr = rest.split("?", 1)[0];
    if (!addr || addr.startsWith("//") || !/^[^\s@]+@[^\s@]+$/.test(addr)) return null;
    if (typeof URL === "function") {
      try {
        const parsed = new URL(candidate);
        return parsed.protocol === "mailto:" ? parsed.href : null;
      } catch {
        return null;
      }
    }
    return candidate;
  }

  const isHttps = lower.startsWith("https" + SCHEME_SEP);
  const isHttp = lower.startsWith("http" + SCHEME_SEP);
  if (!isHttps && !isHttp) return null;

  if (typeof URL === "function") {
    try {
      const parsed = new URL(candidate);
      if ((parsed.protocol === "http:" || parsed.protocol === "https:") && parsed.hostname) {
        return parsed.href;
      }
      return null;
    } catch {
      return null;
    }
  }

  const rest = candidate.slice(isHttps ? 8 : 7);
  const authority = rest.split(/[/?#]/, 1)[0];
  if (!authority || authority.includes("@")) return null;
  const host = authority.replace(/:\d+$/, "");
  if (!host || host.startsWith(".") || host.endsWith(".")) return null;
  return candidate;
}

function matchCodeSpan(text, pos) {
  if (text[pos] !== "`") return null;
  let ticks = 1;
  while (pos + ticks < text.length && text[pos + ticks] === "`") ticks++;
  let i = pos + ticks;
  while (i < text.length) {
    if (text[i] === "`") {
      let run = 1;
      while (i + run < text.length && text[i + run] === "`") run++;
      if (run === ticks) {
        let content = text.slice(pos + ticks, i);
        if (content.length >= 2 && content.startsWith(" ") && content.endsWith(" ") && content.trim()) {
          content = content.slice(1, -1);
        }
        return { unclosed: false, content, end: i + run };
      }
      i += run;
    } else {
      i++;
    }
  }
  return { unclosed: true, content: text.slice(pos, pos + ticks), end: pos + ticks };
}

function matchMarkdownLink(text, pos) {
  if (text[pos] !== "[") return null;
  let depth = 1;
  let i = pos + 1;
  while (i < text.length && depth > 0) {
    const ch = text[i];
    if (ch === "\\" && i + 1 < text.length && ASCII_PUNCT_RE.test(text[i + 1])) {
      i += 2;
      continue;
    }
    if (ch === "`") {
      const code = matchCodeSpan(text, i);
      i = code.end;
      continue;
    }
    if (ch === "[") depth++;
    else if (ch === "]") depth--;
    if (depth > 0) i++;
  }
  if (depth !== 0 || text[i] !== "]") return null;
  const label = text.slice(pos + 1, i);
  if (text[i + 1] !== "(") return null;

  let j = i + 2;
  while (j < text.length && (text[j] === " " || text[j] === "\t")) j++;
  if (j >= text.length) return { incomplete: true, end: j };

  let rawDest = "";
  if (text[j] === "<") {
    const startDest = j + 1;
    j++;
    while (j < text.length && text[j] !== ">" && text[j] !== "<" && text[j] !== "\n") {
      if (text[j] === "\\" && j + 1 < text.length && ASCII_PUNCT_RE.test(text[j + 1])) {
        j += 2;
        continue;
      }
      j++;
    }
    if (j >= text.length) return { incomplete: true, end: j };
    if (text[j] !== ">") return null;
    rawDest = text.slice(startDest, j);
    j++;
  } else {
    const startDest = j;
    let parenDepth = 0;
    while (j < text.length) {
      const ch = text[j];
      if (ch === "\\" && j + 1 < text.length && ASCII_PUNCT_RE.test(text[j + 1])) {
        j += 2;
        continue;
      }
      if (isSpace(ch)) break;
      if (ch === "(") {
        parenDepth++;
        j++;
      } else if (ch === ")") {
        if (parenDepth === 0) break;
        parenDepth--;
        j++;
      } else {
        j++;
      }
    }
    rawDest = text.slice(startDest, j);
    if (j >= text.length) return { incomplete: true, end: j };
  }

  const afterDest = j;
  while (j < text.length && (text[j] === " " || text[j] === "\t")) j++;
  if (j >= text.length) return { incomplete: true, end: j };

  let title = "";
  if (text[j] !== ")") {
    if (j === afterDest) return null;
    const openQuote = text[j];
    const closeQuote = openQuote === '"' ? '"' : openQuote === "'" ? "'" : openQuote === "(" ? ")" : null;
    if (!closeQuote) return null;
    j++;
    const titleStart = j;
    while (j < text.length && text[j] !== closeQuote) {
      if (text[j] === "\\" && j + 1 < text.length && ASCII_PUNCT_RE.test(text[j + 1])) {
        j += 2;
        continue;
      }
      if (text[j] === "\n") return null;
      j++;
    }
    if (j >= text.length) return { incomplete: true, end: j };
    title = unescapeMarkdown(text.slice(titleStart, j));
    j++;
    while (j < text.length && (text[j] === " " || text[j] === "\t")) j++;
    if (j >= text.length) return { incomplete: true, end: j };
    if (text[j] !== ")") return null;
  }

  return {
    incomplete: false,
    label,
    rawDest,
    title,
    end: j + 1,
  };
}

function matchAngleAutolink(text, pos) {
  if (text[pos] !== "<") return null;
  let i = pos + 1;
  while (i < text.length && text[i] !== ">" && text[i] !== "<" && !isSpace(text[i])) i++;
  if (i >= text.length || text[i] !== ">") return null;
  const inner = text.slice(pos + 1, i);
  const href = safeLinkUrl(inner);
  if (!href) return null;
  return { href, label: inner, end: i + 1 };
}

function matchBareUrl(text, pos) {
  const prefixLen = startsWithHttpScheme(text, pos);
  if (!prefixLen) return null;
  if (pos > 0 && isWordChar(text[pos - 1])) return null;

  let end = pos + prefixLen;
  while (end < text.length) {
    const ch = text[end];
    if (isSpace(ch) || ch === "<" || ch === ">" || ch === '"' || ch === "`") break;
    end++;
  }

  let raw = text.slice(pos, end);
  while (raw.length > prefixLen) {
    const last = raw[raw.length - 1];
    if (
      last === "." || last === "," || last === ";" || last === ":" ||
      last === "!" || last === "?" || last === "'" || last === '"' ||
      last === "*" || last === "_" || last === "~"
    ) {
      raw = raw.slice(0, -1);
    } else if (last === ")" && countChar(raw, ")") > countChar(raw, "(")) {
      raw = raw.slice(0, -1);
    } else if (last === "]" && countChar(raw, "]") > countChar(raw, "[")) {
      raw = raw.slice(0, -1);
    } else if (last === "}" && countChar(raw, "}") > countChar(raw, "{")) {
      raw = raw.slice(0, -1);
    } else {
      break;
    }
  }

  const href = safeLinkUrl(raw);
  if (!href) return null;
  return { href, label: raw, end: pos + raw.length };
}

function findClosingDelim(text, from, delim, isUnderscore) {
  const ch = delim[0];
  const dLen = delim.length;
  let i = from;
  while (i < text.length) {
    const cur = text[i];
    if (cur === "\\" && i + 1 < text.length && ASCII_PUNCT_RE.test(text[i + 1])) {
      i += 2;
      continue;
    }
    if (cur === "`") {
      const code = matchCodeSpan(text, i);
      i = code.end;
      continue;
    }
    if (cur === "[") {
      const link = matchMarkdownLink(text, i);
      if (link && !link.incomplete && safeLinkUrl(link.rawDest)) {
        i = link.end;
        continue;
      }
    }
    if (cur === "<") {
      const auto = matchAngleAutolink(text, i);
      if (auto) {
        i = auto.end;
        continue;
      }
    }
    if ((cur === "h" || cur === "H") && startsWithHttpScheme(text, i)) {
      const bare = matchBareUrl(text, i);
      if (bare) {
        i = bare.end;
        continue;
      }
    }
    if (cur === ch) {
      let run = 1;
      while (i + run < text.length && text[i + run] === ch) run++;
      const prev = text[i - 1];
      const afterRun = text[i + run];
      const canClose =
        i > from &&
        !isSpace(prev) &&
        (!isUnderscore || !isWordChar(afterRun));

      if (canClose) {
        if (run === dLen) return i;
        if (ch !== "~" && run === 3 && (dLen === 1 || dLen === 2)) {
          return i + run - dLen;
        }
      }
      i += run;
      continue;
    }
    i++;
  }
  return -1;
}

/**
 * XSS-safe inline GFM renderer.
 * Every piece of model output is inserted via DOM text nodes and validated attributes.
 */
function appendInline(parent, text, ctx = DEFAULT_INLINE_CTX) {
  let pos = 0;
  let buf = "";

  function flushBuf() {
    if (buf) {
      parent.append(buf);
      buf = "";
    }
  }

  while (pos < text.length) {
    const ch = text[pos];

    // Backslash escapes for Markdown punctuation.
    if (ch === "\\" && pos + 1 < text.length && ASCII_PUNCT_RE.test(text[pos + 1])) {
      buf += text[pos + 1];
      pos += 2;
      continue;
    }

    // Inline code spans (highest precedence after backslash escapes).
    if (ch === "`") {
      const code = matchCodeSpan(text, pos);
      if (code.unclosed) {
        buf += code.content;
      } else {
        flushBuf();
        parent.append(h("code", null, code.content));
      }
      pos = code.end;
      continue;
    }

    // Markdown links: [label](url) and [label](url "title").
    if (ch === "[" && !ctx.inLink) {
      const link = matchMarkdownLink(text, pos);
      if (link) {
        if (link.incomplete) {
          buf += text.slice(pos, link.end);
          pos = link.end;
          continue;
        }
        const href = safeLinkUrl(link.rawDest);
        if (href) {
          flushBuf();
          const a = h("a", {
            href,
            target: "_blank",
            rel: "noopener noreferrer",
            title: link.title || null,
          });
          appendInline(a, link.label, { ...ctx, inLink: true });
          parent.append(a);
          pos = link.end;
          continue;
        }
        // Block unsafe schemes (javascript:, data:, vbscript:, etc.) as a single literal text span.
        if (EXPLICIT_SCHEME_RE.test(unescapeMarkdown(link.rawDest.trim()))) {
          buf += text.slice(pos, link.end);
          pos = link.end;
          continue;
        }
      }
      buf += ch;
      pos++;
      continue;
    }

    // Angle autolinks: <https:...>, <http:...>, <mailto:...>.
    if (ch === "<" && !ctx.inLink) {
      const auto = matchAngleAutolink(text, pos);
      if (auto) {
        flushBuf();
        parent.append(
          h("a", { href: auto.href, target: "_blank", rel: "noopener noreferrer" }, auto.label),
        );
        pos = auto.end;
        continue;
      }
      buf += ch;
      pos++;
      continue;
    }

    // Bare HTTP(S) autolinks outside code spans and links.
    if ((ch === "h" || ch === "H") && !ctx.inLink) {
      const bare = matchBareUrl(text, pos);
      if (bare) {
        flushBuf();
        parent.append(
          h("a", { href: bare.href, target: "_blank", rel: "noopener noreferrer" }, bare.label),
        );
        pos = bare.end;
        continue;
      }
    }

    // Strikethrough: ~~text~~.
    if (ch === "~" && text[pos + 1] === "~" && text[pos + 2] !== "~" && !ctx.inDel) {
      const next = text[pos + 2];
      if (next && !isSpace(next)) {
        const close = findClosingDelim(text, pos + 2, "~~", false);
        if (close !== -1) {
          flushBuf();
          const del = h("del");
          appendInline(del, text.slice(pos + 2, close), { ...ctx, inDel: true });
          parent.append(del);
          pos = close + 2;
          continue;
        }
      }
      buf += "~~";
      pos += 2;
      continue;
    }

    // Emphasis: ***bold-italic***, **bold**, *italic*, ___bold-italic___, __bold__, _italic_.
    if (ch === "*" || ch === "_") {
      const isUnderscore = ch === "_";
      let run = 1;
      while (pos + run < text.length && text[pos + run] === ch) run++;
      const prev = text[pos - 1];
      const next = text[pos + run];
      const canOpen =
        Boolean(next) &&
        !isSpace(next) &&
        (!isUnderscore || !isWordChar(prev));

      if (canOpen) {
        if (run === 3 && !ctx.inStrong && !ctx.inEm) {
          const close3 = findClosingDelim(text, pos + 3, ch.repeat(3), isUnderscore);
          if (close3 !== -1) {
            flushBuf();
            const strong = h("strong");
            const em = h("em");
            appendInline(em, text.slice(pos + 3, close3), { ...ctx, inStrong: true, inEm: true });
            strong.append(em);
            parent.append(strong);
            pos = close3 + 3;
            continue;
          }
          const close1 = findClosingDelim(text, pos + 3, ch, isUnderscore);
          const close2 = findClosingDelim(text, pos + 3, ch.repeat(2), isUnderscore);
          if (close1 !== -1 && close2 !== -1) {
            flushBuf();
            if (close1 > close2) {
              const em = h("em");
              appendInline(em, text.slice(pos + 1, close1), { ...ctx, inEm: true });
              parent.append(em);
              pos = close1 + 1;
            } else {
              const strong = h("strong");
              appendInline(strong, text.slice(pos + 2, close2), { ...ctx, inStrong: true });
              parent.append(strong);
              pos = close2 + 2;
            }
            continue;
          }
          if (close2 !== -1) {
            buf += ch;
            pos += 1;
            continue;
          }
          if (close1 !== -1) {
            buf += ch.repeat(2);
            pos += 2;
            continue;
          }
        } else if (run === 2 && !ctx.inStrong) {
          const close = findClosingDelim(text, pos + 2, ch.repeat(2), isUnderscore);
          if (close !== -1) {
            flushBuf();
            const strong = h("strong");
            appendInline(strong, text.slice(pos + 2, close), { ...ctx, inStrong: true });
            parent.append(strong);
            pos = close + 2;
            continue;
          }
        } else if (run === 1 && !ctx.inEm) {
          const close = findClosingDelim(text, pos + 1, ch, isUnderscore);
          if (close !== -1) {
            flushBuf();
            const em = h("em");
            appendInline(em, text.slice(pos + 1, close), { ...ctx, inEm: true });
            parent.append(em);
            pos = close + 1;
            continue;
          }
        }
      }

      buf += ch.repeat(run);
      pos += run;
      continue;
    }

    buf += ch;
    pos++;
  }

  flushBuf();
}

async function copyCodeNode(codeNode) {
  if (navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(codeNode.textContent);
      return "copied";
    } catch {
      // Fallback to browser selection copy command.
    }
  }
  const selection = document.getSelection();
  if (!selection) return "unavailable";
  const original = Array.from({ length: selection.rangeCount }, (_, i) => selection.getRangeAt(i));
  const range = document.createRange();
  range.selectNodeContents(codeNode);
  selection.removeAllRanges();
  selection.addRange(range);
  try {
    if (document.execCommand("copy")) {
      selection.removeAllRanges();
      for (const savedRange of original) selection.addRange(savedRange);
      return "copied";
    }
  } catch {
    // Keep selection for manual copy.
  }
  return "selected";
}

function splitTableCells(line) {
  const trimmed = line.trim();
  if (!trimmed.includes("|")) return null;
  const cells = [];
  let cur = "";
  let slashes = 0;
  let lastSeparator = -1;
  for (let i = 0; i < trimmed.length; i++) {
    const char = trimmed[i];
    if (char === "|" && slashes % 2 === 1) {
      cur = cur.slice(0, -1) + "|";
    } else if (char === "|") {
      lastSeparator = i;
      if (i === 0) continue;
      cells.push(cur.trim());
      cur = "";
    } else {
      cur += char;
    }
    slashes = char === "\\" ? slashes + 1 : 0;
  }
  if (lastSeparator < 0) return null;
  if (lastSeparator !== trimmed.length - 1) cells.push(cur.trim());
  return cells;
}

function parseTableSeparator(line) {
  const cells = splitTableCells(line);
  if (!cells || !cells.length) return null;
  const aligns = [];
  for (const cell of cells) {
    if (!/^:?-+:?$/.test(cell)) return null;
    if (cell.startsWith(":") && cell.endsWith(":")) aligns.push("center");
    else if (cell.endsWith(":")) aligns.push("right");
    else aligns.push("left");
  }
  return aligns;
}

function buildTableBlock(headerCells, aligns, bodyRows) {
  const colCount = aligns.length;
  const cellClass = (idx) => {
    const a = aligns[idx] || "left";
    return a === "center" ? "md-cell--center" : a === "right" ? "md-cell--right" : null;
  };

  const headCells = [];
  for (let c = 0; c < colCount; c++) {
    const th = h("th", { scope: "col", className: cellClass(c) });
    appendInline(th, headerCells[c] || "");
    headCells.push(th);
  }
  const thead = h("thead", null, h("tr", null, headCells));

  const tbodyRows = bodyRows.map((row) => {
    const tds = [];
    for (let c = 0; c < colCount; c++) {
      const td = h("td", { className: cellClass(c) });
      appendInline(td, row[c] || "");
      tds.push(td);
    }
    return h("tr", null, tds);
  });

  const table = h("table", { className: "md-table" }, thead, h("tbody", null, tbodyRows));
  return h("div", { className: "md-table-wrap", dataset: { scrollX: "true" }, tabIndex: 0 }, table);
}

function extensionForLanguage(language) {
  const key = String(language || "").trim().toLowerCase();
  return LANG_EXT[key] || "txt";
}

function buildCodeBlock(language, text, cleanups) {
  const code = h("code", null, text);
  const pre = h("pre", { tabIndex: 0, "aria-label": "Code sample" }, code);
  let resetTimer = null;
  let copyVersion = 0;

  const saveBtn = h(
    "button",
    {
      type: "button",
      className: "btn btn--ghost btn--sm code-save",
      "aria-label": "Save code",
      title: "Save code",
      onClick: () => {
        const ext = extensionForLanguage(language);
        const ok = downloadTextFile(`snippet.${ext}`, code.textContent || text);
        announce(ok ? `Saved snippet.${ext}.` : "Could not save code.");
      },
    },
    "Save",
  );

  const copyBtn = h(
    "button",
    {
      type: "button",
      className: "btn btn--ghost btn--sm code-copy",
      "aria-label": "Copy code",
      onClick: async () => {
        const version = ++copyVersion;
        const result = await copyCodeNode(code);
        if (version !== copyVersion || copyBtn.isConnected === false) return;
        clearTimeout(resetTimer);
        const feedback = {
          copied: ["Copied", "Code copied."],
          selected: ["Selected", "Code selected. Use your browser’s Copy command."],
          unavailable: ["Copy failed", "Could not copy the code."],
        };
        const [label, msg] = feedback[result];
        copyBtn.textContent = label;
        announce(msg);
        resetTimer = setTimeout(() => {
          resetTimer = null;
          if (copyBtn.isConnected) copyBtn.textContent = "Copy";
        }, 2200);
      },
    },
    "Copy",
  );

  cleanups.push(() => {
    ++copyVersion;
    if (resetTimer !== null) clearTimeout(resetTimer);
    resetTimer = null;
    copyBtn.textContent = "Copy";
  });

  const header = h(
    "figcaption",
    { className: "code-head" },
    h("span", null, language || "Code"),
    h("div", { className: "code-head__actions" }, saveBtn, copyBtn),
  );
  return h("figure", { className: "code-block" }, header, pre);
}

function renderBlocks(target, lines, cleanups, depth = 0) {
  const lists = [];
  const paragraph = [];

  function flushParagraph() {
    if (!paragraph.length) return;
    const p = h("p");
    appendInline(p, paragraph.join("\n"));
    target.append(p);
    paragraph.length = 0;
  }

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line.trim()) {
      flushParagraph();
      continue;
    }

    // Blockquotes: merge consecutive > lines into <blockquote> with nested Markdown blocks.
    if (depth < MAX_BLOCKQUOTE_DEPTH) {
      const quoteMatch = line.match(/^ {0,3}> ?(.*)$/);
      if (quoteMatch) {
        flushParagraph();
        lists.length = 0;
        const quoteLines = [quoteMatch[1]];
        while (i + 1 < lines.length) {
          const nextQuote = lines[i + 1].match(/^ {0,3}> ?(.*)$/);
          if (!nextQuote) break;
          quoteLines.push(nextQuote[1]);
          i++;
        }
        const blockquote = h("blockquote");
        renderBlocks(blockquote, quoteLines, cleanups, depth + 1);
        if (blockquote.childNodes?.length || blockquote.children?.length) {
          target.append(blockquote);
        }
        continue;
      }
    }

    // GFM pipe table detection (header row + separator row).
    if (i + 1 < lines.length && line.includes("|")) {
      const aligns = parseTableSeparator(lines[i + 1]);
      if (aligns) {
        const headerCells = splitTableCells(line);
        if (headerCells && headerCells.length === aligns.length) {
          flushParagraph();
          lists.length = 0;
          const bodyRows = [];
          i += 2;
          while (i < lines.length && lines[i].trim() && lines[i].includes("|")) {
            const cells = splitTableCells(lines[i]);
            if (!cells) break;
            bodyRows.push(cells);
            i++;
          }
          i--;
          target.append(buildTableBlock(headerCells, aligns, bodyRows));
          continue;
        }
      }
    }

    const fenceMatch = line.match(/^ {0,3}(`{3,}|~{3,})[ \t]*(\S*)/);
    const fence = fenceMatch && !(fenceMatch[1][0] === "`" && line.slice(line.indexOf(fenceMatch[1]) + fenceMatch[1].length).includes("`"))
      ? fenceMatch
      : null;
    const heading = line.match(/^ {0,3}(#{1,6})[ \t]+(.+)$/);
    const divider = /^ {0,3}(?:(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,})$/.test(line);
    if (fence || heading || divider) {
      flushParagraph();
      lists.length = 0;
      if (fence) {
        const codeLines = [];
        const closeRe = new RegExp(`^ {0,3}${fence[1][0]}{${fence[1].length},}\\s*$`);
        while (++i < lines.length && !closeRe.test(lines[i])) codeLines.push(lines[i]);
        if (i === lines.length && codeLines.at(-1) === "") codeLines.pop();
        target.append(buildCodeBlock(fence[2].slice(0, 36), codeLines.join("\n"), cleanups));
      } else if (heading) {
        const level = Math.min(6, heading[1].length + 1);
        const el = h(`h${level}`);
        appendInline(el, heading[2].replace(/\s+#+\s*$/, ""));
        target.append(el);
      } else {
        target.append(h("hr"));
      }
      continue;
    }

    const item = line.match(/^([ \t]*)([-+*]|\d{1,9}[.)])[ \t]+(.*)$/);
    if (item) {
      flushParagraph();
      const indent = item[1].replaceAll("\t", "    ").length;
      const tag = /^\d/.test(item[2]) ? "ol" : "ul";
      while (lists.length && lists.at(-1).indent > indent) lists.pop();
      if (lists.at(-1)?.indent === indent && lists.at(-1).list.localName !== tag) lists.pop();
      if (lists.at(-1)?.indent !== indent) {
        const list = h(tag);
        const start = tag === "ol" ? parseInt(item[2], 10) : 1;
        if (start !== 1) list.start = start;
        (lists.at(-1)?.item ?? target).append(list);
        lists.push({ indent, list, item: null, content: null });
      }
      const current = lists.at(-1);
      const task = tag === "ul" ? item[3].match(/^\[([ xX])\](?:[ \t]+(.*)|)$/) : null;
      if (task) {
        const checked = task[1].toLowerCase() === "x";
        current.list.classList?.add("md-task-list");
        current.item = h("li", { className: checked ? "md-task-item md-task-item--done" : "md-task-item" });
        const indicator = h("input", {
          type: "checkbox",
          className: "md-task-checkbox",
          checked,
          disabled: true,
          tabIndex: -1,
          "aria-label": checked ? "Completed" : "Not completed",
        });
        indicator.checked = checked;
        const label = h("span", { className: "md-task-label" });
        appendInline(label, task[2] || "");
        current.item.append(indicator, label);
        current.content = label;
      } else {
        current.item = h("li");
        appendInline(current.item, item[3]);
        current.content = current.item;
      }
      current.list.append(current.item);
      continue;
    }

    const current = lists.at(-1);
    if (current && line.search(/\S/) > current.indent) {
      const contentTarget = current.content ?? current.item;
      contentTarget.append("\n");
      appendInline(contentTarget, line.trimStart());
    } else {
      lists.length = 0;
      paragraph.push(line);
    }
  }
  flushParagraph();
}

export function renderReply(container, text) {
  const fragment = document.createDocumentFragment();
  const cleanups = [];
  const lines = String(text || "").split(/\r\n?|\n/);
  renderBlocks(fragment, lines, cleanups, 0);
  if (!container.classList.contains?.("rich-reply")) {
    container.classList.add("rich-reply");
  }
  container.replaceChildren(fragment);
  return () => cleanups.forEach((cancel) => cancel());
}

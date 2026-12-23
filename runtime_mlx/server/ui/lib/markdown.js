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

/**
 * XSS-safe markdown renderer for assistant replies.
 * Insert model output as text nodes.
 */
function appendInline(parent, text, allowBold = true) {
  const pattern = allowBold
    ? /\\([\\`*_])|(`+)([^\n]+?)\2(?!`)|\*\*(\S(?:[^\n]*?\S)?)\*\*|__(\S(?:[^\n]*?\S)?)__/g
    : /\\([\\`*_])|(`+)([^\n]+?)\2(?!`)/g;
  let start = 0;
  for (const match of text.matchAll(pattern)) {
    if (match.index > start) parent.append(text.slice(start, match.index));
    if (match[1]) {
      parent.append(match[1]);
    } else if (match[2]) {
      const inline = match[3];
      const trimmed = inline.startsWith(" ") && inline.endsWith(" ") && inline.trim()
        ? inline.slice(1, -1)
        : inline;
      parent.append(h("code", null, trimmed));
    } else {
      const strong = h("strong");
      appendInline(strong, match[4] ?? match[5], false);
      parent.append(strong);
    }
    start = match.index + match[0].length;
  }
  if (start < text.length) parent.append(text.slice(start));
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

export function renderReply(container, text) {
  const fragment = document.createDocumentFragment();
  const cleanups = [];
  const lines = String(text || "").split(/\r\n?|\n/);
  const lists = [];
  const paragraph = [];

  function flushParagraph() {
    if (!paragraph.length) return;
    const p = h("p");
    appendInline(p, paragraph.join("\n"));
    fragment.append(p);
    paragraph.length = 0;
  }

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (!line.trim()) {
      flushParagraph();
      continue;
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
          fragment.append(buildTableBlock(headerCells, aligns, bodyRows));
          continue;
        }
      }
    }

    const fence = line.match(/^ {0,3}(`{3,}|~{3,})[ \t]*(\S*)/);
    const heading = line.match(/^ {0,3}(#{1,6})[ \t]+(.+)$/);
    const divider = /^ {0,3}(?:-{3,}|\*{3,}|_{3,})\s*$/.test(line);
    if (fence || heading || divider) {
      flushParagraph();
      lists.length = 0;
      if (fence) {
        const codeLines = [];
        const closeRe = new RegExp(`^ {0,3}${fence[1][0]}{${fence[1].length},}\\s*$`);
        while (++i < lines.length && !closeRe.test(lines[i])) codeLines.push(lines[i]);
        if (i === lines.length && codeLines.at(-1) === "") codeLines.pop();
        fragment.append(buildCodeBlock(fence[2].slice(0, 36), codeLines.join("\n"), cleanups));
      } else if (heading) {
        const level = Math.min(6, heading[1].length + 1);
        const el = h(`h${level}`);
        appendInline(el, heading[2].replace(/\s+#+\s*$/, ""));
        fragment.append(el);
      } else {
        fragment.append(h("hr"));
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
        (lists.at(-1)?.item ?? fragment).append(list);
        lists.push({ indent, list, item: null });
      }
      const current = lists.at(-1);
      current.item = h("li");
      appendInline(current.item, item[3]);
      current.list.append(current.item);
      continue;
    }

    const current = lists.at(-1);
    if (current && line.search(/\S/) > current.indent) {
      current.item.append("\n");
      appendInline(current.item, line.trimStart());
    } else {
      lists.length = 0;
      paragraph.push(line);
    }
  }
  flushParagraph();
  container.classList.add("rich-reply");
  container.replaceChildren(fragment);
  return () => cleanups.forEach((cancel) => cancel());
}

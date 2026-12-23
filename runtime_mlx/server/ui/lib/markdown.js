import { announce, h } from "./dom.js";

/**
 * XSS-safe markdown renderer for assistant replies.
 * All model output is inserted strictly via DOM text nodes (zero innerHTML).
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

function buildCodeBlock(language, text) {
  const code = h("code", null, text);
  const pre = h("pre", { tabIndex: 0, "aria-label": "Code sample" }, code);
  let resetTimer = null;
  const copyBtn = h(
    "button",
    {
      type: "button",
      className: "btn btn--ghost btn--sm code-copy",
      "aria-label": "Copy code",
      onClick: async () => {
        const result = await copyCodeNode(code);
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
  const header = h("figcaption", { className: "code-head" }, h("span", null, language || "Code"), copyBtn);
  return h("figure", { className: "code-block" }, header, pre);
}

export function renderReply(container, text) {
  const fragment = document.createDocumentFragment();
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
        fragment.append(buildCodeBlock(fence[2].slice(0, 36), codeLines.join("\n")));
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
}

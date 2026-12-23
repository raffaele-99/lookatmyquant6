/**
 * Pure-browser chat attachment helpers for image and text/code uploads.
 * Previews use data URLs. The helpers also load in JavaScriptCore.
 */

export const MAX_ATTACHMENTS = 8;
export const MAX_TEXT_BYTES = 256 * 1024;
export const MAX_IMAGE_BYTES = 32 * 1024 * 1024;
export const IMAGE_COMPRESS_THRESHOLD_BYTES = 1_200_000;
export const IMAGE_MAX_DIM = 1568;
export const IMAGE_JPEG_QUALITY = 0.85;

const ALLOWED_IMAGE_MIMES = new Set([
  "image/png",
  "image/jpeg",
  "image/jpg",
  "image/webp",
  "image/gif",
]);

const SAFE_IMAGE_DATA_URL_RE = /^data:(image\/(?:png|jpeg|jpg|webp|gif));base64,[A-Za-z0-9+/]+={0,2}$/i;

const IMAGE_EXT_RE = /\.(?:png|jpe?g|webp|gif|heic|heif|avif|bmp)$/i;

const TEXT_EXT_RE =
  /\.(?:txt|md|markdown|json|jsonl|ya?ml|toml|xml|html?|css|scss|less|m?js|cjs|jsx|tsx?|py|pyi|swift|rs|go|c|h|cc|hh|cpp|hpp|java|kt|kts|rb|php|sh|bash|zsh|fish|sql|csv|tsv|log|ini|cfg|conf|env|diff|patch|svg|graphql|proto|r|lua|pl|tex|rst|org|dockerfile|makefile|gitignore)$/i;

const TEXT_MIME_EXACT = new Set([
  "application/json",
  "application/ld+json",
  "application/xml",
  "application/javascript",
  "application/x-javascript",
  "application/typescript",
  "application/x-sh",
  "application/x-yaml",
  "application/yaml",
  "application/toml",
  "application/sql",
  "image/svg+xml",
]);

export const IMAGE_ACCEPT_ATTR = "image/*";
export const TEXT_ACCEPT_ATTR =
  "text/*,.txt,.md,.json,.jsonl,.yaml,.yml,.toml,.xml,.csv,.tsv,.py,.js,.mjs,.ts,.tsx,.jsx,.swift,.rs,.go,.c,.h,.cpp,.hpp,.html,.css,.sql,.sh,.log,.diff,.patch";
export const ALL_ACCEPT_ATTR = `${IMAGE_ACCEPT_ATTR},${TEXT_ACCEPT_ATTR}`;

let attIdSeq = 0;

function nextAttachmentId() {
  return `att_${++attIdSeq}_${Date.now().toString(36)}`;
}

export function isSafeImageDataUrl(url) {
  return typeof url === "string" && SAFE_IMAGE_DATA_URL_RE.test(url.trim());
}

export function estimateDataUrlBytes(dataUrl) {
  if (typeof dataUrl !== "string") return 0;
  const comma = dataUrl.indexOf(",");
  if (comma < 0) return 0;
  const b64 = dataUrl.slice(comma + 1).replace(/\s+/g, "");
  if (!b64) return 0;
  const padding = b64.endsWith("==") ? 2 : (b64.endsWith("=") ? 1 : 0);
  return Math.max(0, Math.floor((b64.length * 3) / 4) - padding);
}

export function utf8ByteLength(text) {
  const value = String(text ?? "");
  if (typeof TextEncoder === "function") {
    return new TextEncoder().encode(value).length;
  }
  let bytes = 0;
  for (let i = 0; i < value.length; i++) {
    const code = value.charCodeAt(i);
    if (code < 0x80) bytes += 1;
    else if (code < 0x800) bytes += 2;
    else if (code >= 0xd800 && code <= 0xdbff && value.charCodeAt(i + 1) >= 0xdc00 && value.charCodeAt(i + 1) <= 0xdfff) {
      bytes += 4;
      i++;
    } else bytes += 3;
  }
  return bytes;
}

export function computeFitDimensions(width, height, maxDim = IMAGE_MAX_DIM) {
  const w = Number.isFinite(width) && width > 0 ? Math.round(width) : 0;
  const h = Number.isFinite(height) && height > 0 ? Math.round(height) : 0;
  if (!w || !h) return { width: 0, height: 0, scaled: false };
  const cap = Number.isFinite(maxDim) && maxDim > 0 ? maxDim : IMAGE_MAX_DIM;
  if (w <= cap && h <= cap) return { width: w, height: h, scaled: false };
  const scale = cap / Math.max(w, h);
  return {
    width: Math.max(1, Math.round(w * scale)),
    height: Math.max(1, Math.round(h * scale)),
    scaled: true,
  };
}

export function isImageFile(file) {
  if (!file) return false;
  const type = String(file.type || "").toLowerCase();
  if (type === "image/svg+xml") return false;
  if (type.startsWith("image/")) return true;
  const name = String(file.name || "");
  return IMAGE_EXT_RE.test(name);
}

export function isTextFile(file) {
  if (!file) return false;
  const type = String(file.type || "").toLowerCase().split(";")[0].trim();
  if (type.startsWith("text/") || TEXT_MIME_EXACT.has(type)) return true;
  if (type.endsWith("+json") || type.endsWith("+xml")) return true;
  const name = String(file.name || "");
  if (TEXT_EXT_RE.test(name)) return true;
  return !type && !IMAGE_EXT_RE.test(name);
}

function normalizeName(rawName, fallback) {
  const clean = String(rawName || "").replace(/[\r\n\0]/g, "").trim();
  return (clean || fallback).slice(0, 160);
}

function escapeAttrName(name) {
  return String(name || "file").replace(/["\r\n<>]/g, "_");
}

export function sanitizeAttachmentForSend(att) {
  if (!att || typeof att !== "object") return null;
  if (att.kind === "image") {
    const dataUrl = typeof att.data_url === "string" ? att.data_url.trim() : "";
    const mime = SAFE_IMAGE_DATA_URL_RE.exec(dataUrl)?.[1]?.toLowerCase();
    if (!mime) return null;
    const out = {
      kind: "image",
      name: normalizeName(att.name, "image.jpg"),
      mime_type: mime === "image/jpg" ? "image/jpeg" : mime,
      data_url: dataUrl,
    };
    const size = Number.isInteger(att.size_bytes) && att.size_bytes >= 0
      ? att.size_bytes
      : estimateDataUrlBytes(att.data_url);
    out.size_bytes = size;
    return out;
  }
  if (att.kind === "text" && typeof att.text === "string") {
    const out = {
      kind: "text",
      name: normalizeName(att.name, "file.txt"),
      mime_type: String(att.mime_type || "text/plain"),
      text: att.text,
    };
    out.size_bytes = Number.isInteger(att.size_bytes) && att.size_bytes >= 0
      ? att.size_bytes
      : utf8ByteLength(att.text);
    return out;
  }
  return null;
}

export function normalizeStoredAttachments(raw) {
  if (!Array.isArray(raw) || !raw.length) return [];
  const out = [];
  for (const item of raw) {
    const clean = sanitizeAttachmentForSend(item);
    if (!clean) continue;
    out.push({
      id: typeof item?.id === "string" && item.id ? item.id : nextAttachmentId(),
      ...clean,
    });
  }
  return out;
}

/**
 * Build OpenAI-compatible `user` message `content` from prompt + attachments
 * for legacy `/v1/chat/completions` requests.
 */
export function formatAttachmentUserContent(prompt, attachments) {
  const list = Array.isArray(attachments) ? attachments : [];
  const basePrompt = typeof prompt === "string" ? prompt : "";
  if (!list.length) return basePrompt;

  const textBlocks = [];
  const images = [];
  for (const att of list) {
    if (!att || typeof att !== "object") continue;
    if (att.kind === "text" && typeof att.text === "string") {
      textBlocks.push(`<file name="${escapeAttrName(att.name)}">\n${att.text}\n</file>`);
    } else if (att.kind === "image" && isSafeImageDataUrl(att.data_url)) {
      images.push(att);
    }
  }

  const combinedText = textBlocks.length
    ? (basePrompt ? `${textBlocks.join("\n\n")}\n\n${basePrompt}` : textBlocks.join("\n\n"))
    : basePrompt;

  if (!images.length) return combinedText;

  const parts = [];
  if (combinedText) parts.push({ type: "text", text: combinedText });
  for (const img of images) {
    parts.push({ type: "image_url", image_url: { url: img.data_url } });
  }
  return parts;
}

function readFileAsDataUrl(file) {
  return new Promise((resolve, reject) => {
    if (typeof FileReader !== "function") {
      reject(new Error("File reading is unavailable."));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => reject(new Error("Could not read file."));
    reader.readAsDataURL(file);
  });
}

function readFileAsText(file) {
  if (typeof file.text === "function") {
    return file.text();
  }
  return new Promise((resolve, reject) => {
    if (typeof FileReader !== "function") {
      reject(new Error("File reading is unavailable."));
      return;
    }
    const reader = new FileReader();
    reader.onload = () => resolve(typeof reader.result === "string" ? reader.result : "");
    reader.onerror = () => reject(new Error("Could not read file."));
    reader.readAsText(file, "utf-8");
  });
}

function loadImageElement(dataUrl) {
  return new Promise((resolve, reject) => {
    if (typeof Image !== "function") {
      reject(new Error("Image decoding unavailable."));
      return;
    }
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("Could not decode image."));
    img.src = dataUrl;
  });
}

async function compressImageDataUrl(rawDataUrl, file, mime) {
  const needsFormatConvert = !ALLOWED_IMAGE_MIMES.has(mime);
  const overThreshold = (file.size || 0) > IMAGE_COMPRESS_THRESHOLD_BYTES;

  if (typeof document === "undefined" || typeof document.createElement !== "function" || typeof Image !== "function") {
    if (isSafeImageDataUrl(rawDataUrl)) {
      return {
        dataUrl: rawDataUrl,
        mime: mime === "image/jpg" ? "image/jpeg" : mime,
        sizeBytes: estimateDataUrlBytes(rawDataUrl),
      };
    }
    throw new Error("Unsupported image format.");
  }

  const img = await loadImageElement(rawDataUrl);

  const natW = img.naturalWidth || img.width || 0;
  const natH = img.naturalHeight || img.height || 0;
  const fit = computeFitDimensions(natW, natH, IMAGE_MAX_DIM);

  if (!fit.width || !fit.height) throw new Error("Could not read image dimensions.");
  if (!fit.scaled && !overThreshold && !needsFormatConvert && isSafeImageDataUrl(rawDataUrl)) {
    return {
      dataUrl: rawDataUrl,
      mime: mime === "image/jpg" ? "image/jpeg" : mime,
      sizeBytes: estimateDataUrlBytes(rawDataUrl),
    };
  }

  const canvas = document.createElement("canvas");
  canvas.width = fit.width;
  canvas.height = fit.height;
  const outMime = "image/jpeg";
  let outDataUrl;
  try {
    const ctx = canvas.getContext?.("2d");
    if (!ctx) throw new Error("Could not compress image.");
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, fit.width, fit.height);
    ctx.drawImage(img, 0, 0, fit.width, fit.height);
    outDataUrl = canvas.toDataURL(outMime, IMAGE_JPEG_QUALITY);
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }

  if (!isSafeImageDataUrl(outDataUrl)) {
    throw new Error("Could not encode image.");
  }
  return {
    dataUrl: outDataUrl,
    mime: outMime,
    sizeBytes: estimateDataUrlBytes(outDataUrl),
  };
}

export async function processFile(file, { visionSupported = true } = {}) {
  if (!file) return { ok: false, error: "Empty file." };
  const name = normalizeName(file.name, isImageFile(file) ? "image.jpg" : "file.txt");

  if (isImageFile(file)) {
    if (visionSupported === false) {
      return {
        ok: false,
        code: "vision_not_supported",
        error: "Active model does not support images.",
      };
    }
    if (Number.isFinite(file.size) && file.size > MAX_IMAGE_BYTES) {
      return { ok: false, error: `${name} exceeds the image size limit.` };
    }
    try {
      const rawDataUrl = await readFileAsDataUrl(file);
      const rawMime = String(file.type || "").toLowerCase().split(";")[0].trim();
      const { dataUrl, mime, sizeBytes } = await compressImageDataUrl(rawDataUrl, file, rawMime);
      if (!isSafeImageDataUrl(dataUrl)) {
        return { ok: false, error: `${name} is not a supported image.` };
      }
      if (sizeBytes > MAX_IMAGE_BYTES) {
        return { ok: false, error: `${name} exceeds the image size limit.` };
      }
      const outName = mime === "image/jpeg" && !/\.jpe?g$/i.test(name)
        ? name.replace(IMAGE_EXT_RE, "") + ".jpg"
        : name;
      return {
        ok: true,
        attachment: {
          id: nextAttachmentId(),
          kind: "image",
          name: outName,
          mime_type: mime,
          data_url: dataUrl,
          size_bytes: sizeBytes,
        },
      };
    } catch (err) {
      return { ok: false, error: err?.message || `Could not attach ${name}.` };
    }
  }

  if (!isTextFile(file)) {
    return { ok: false, error: `Unsupported file type: ${name}.` };
  }

  if (Number.isFinite(file.size) && file.size > MAX_TEXT_BYTES) {
    return { ok: false, error: `${name} exceeds the 256 KB text limit.` };
  }

  try {
    const text = await readFileAsText(file);
    if (text.includes("\0")) {
      return { ok: false, error: `Unsupported binary file: ${name}.` };
    }
    const sizeBytes = utf8ByteLength(text);
    if (sizeBytes > MAX_TEXT_BYTES) {
      return { ok: false, error: `${name} exceeds the 256 KB text limit.` };
    }
    return {
      ok: true,
      attachment: {
        id: nextAttachmentId(),
        kind: "text",
        name,
        mime_type: String(file.type || "text/plain") || "text/plain",
        text,
        size_bytes: sizeBytes,
      },
    };
  } catch (err) {
    return { ok: false, error: err?.message || `Could not read ${name}.` };
  }
}

export async function processFiles(fileList, { existingCount = 0, visionSupported = true } = {}) {
  const files = Array.from(fileList || []).filter(Boolean);
  const added = [];
  const warnings = [];
  let count = Number.isInteger(existingCount) && existingCount >= 0 ? existingCount : 0;

  for (const file of files) {
    if (count >= MAX_ATTACHMENTS) {
      warnings.push(`Up to ${MAX_ATTACHMENTS} attachments per message.`);
      break;
    }
    const result = await processFile(file, { visionSupported });
    if (result.ok && result.attachment) {
      added.push(result.attachment);
      count++;
    } else if (result.error && !warnings.includes(result.error)) {
      warnings.push(result.error);
    }
  }

  return { added, warnings };
}

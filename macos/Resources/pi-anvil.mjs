/**
 * Dynamic Pi coding-agent provider extension for Anvil.
 *
 * Registers the active local Anvil server as the `anvil` provider without
 * modifying `~/.pi/agent/models.json`.
 *
 * Usage:
 *   ANVIL_BASE_URL=http://127.0.0.1:5267/v1 \
 *   pi -e /Applications/Anvil.app/Contents/Resources/pi-anvil.mjs \
 *     --provider anvil --model <model-id>
 */
export default async function (pi) {
  const baseUrl = (process.env.ANVIL_BASE_URL || "http://127.0.0.1:5267/v1").replace(/\/+$/, "");
  const apiKey = process.env.ANVIL_API_KEY || "anvil";
  const fallbackId = process.env.ANVIL_MODEL || "";
  const fallbackCtx = Number(process.env.ANVIL_CONTEXT_WINDOW) || 262144;

  const buildThinkingMap = (efforts) => {
    const allowed = new Set(Array.isArray(efforts) ? efforts.map((v) => String(v).toLowerCase()) : []);
    if (allowed.size === 0) return undefined;
    const pick = (level) => (allowed.has(level) ? level : null);
    return {
      off: pick("off"),
      minimal: pick("minimal"),
      low: pick("low"),
      medium: pick("medium"),
      high: pick("high"),
      xhigh: pick("xhigh"),
      max: pick("max") ?? pick("xhigh"),
    };
  };

  const toModel = (entry) => {
    const contextWindow = Number(entry.context_length) || fallbackCtx;
    const maxTokens = Math.min(32768, Math.max(4096, Math.floor(contextWindow / 4)));
    const thinkingLevelMap = buildThinkingMap(entry.available_reasoning_efforts);
    return {
      id: String(entry.id),
      name: String(entry.id),
      reasoning: true,
      ...(thinkingLevelMap ? { thinkingLevelMap } : {}),
      input: entry.vision_supported ? ["text", "image"] : ["text"],
      contextWindow,
      maxTokens,
      cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    };
  };

  let models = [];
  if (!process.env.PI_OFFLINE) {
    try {
      const headers = apiKey ? { Authorization: `Bearer ${apiKey}` } : {};
      const res = await fetch(`${baseUrl}/models`, {
        headers,
        signal: AbortSignal.timeout(1500),
      });
      if (res.ok) {
        const body = await res.json();
        if (Array.isArray(body?.data)) {
          models = body.data.filter((item) => item && typeof item.id === "string").map(toModel);
        }
      }
    } catch {
      // Server may still be starting or offline; fall back to ANVIL_MODEL below.
    }
  }

  if (models.length === 0 && fallbackId) {
    models = [toModel({ id: fallbackId, context_length: fallbackCtx })];
  }

  if (models.length > 0) {
    pi.registerProvider("anvil", {
      name: "Anvil",
      baseUrl,
      api: "openai-completions",
      apiKey,
      models,
    });
  }
}

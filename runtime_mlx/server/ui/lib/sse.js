/**
 * Pure OpenAI-compatible Server-Sent Events (SSE) stream reader and chat helpers.
 */

export function buildConversationHistory(turns, systemPrompt = "") {
  const history = [];
  if (systemPrompt) history.push({ role: "system", content: systemPrompt });
  for (const turn of turns) {
    if (turn.state !== "complete") continue;
    history.push({ role: "user", content: turn.prompt });
    const assistant = { role: "assistant", content: turn.answer };
    if (turn.reasoning) assistant.reasoning_content = turn.reasoning;
    history.push(assistant);
  }
  return history;
}

export function completedTurnState(turn, reason) {
  if (reason === "length") return "limit";
  if (reason !== "stop") return "interrupted";
  return turn.answer.trim() ? "complete" : "empty";
}

export async function readSSEStream(response, { onEvent, onDone, isCancelled = () => false }) {
  if (!response.body || !response.headers.get("Content-Type")?.startsWith("text/event-stream")) {
    throw new Error("The server did not send a chat reply. Send again to retry.");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (isCancelled()) return "cancelled";
      if (done) return "interrupted";
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, end).trim();
        buffer = buffer.slice(end + 1);
        if (!line.startsWith("data:")) continue;
        const data = line.slice(5).trim();
        if (data === "[DONE]") {
          onDone();
          return "done";
        }
        if (data) onEvent(JSON.parse(data));
      }
    }
  } finally {
    reader.cancel().catch(() => {});
  }
}

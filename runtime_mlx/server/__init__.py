"""OpenAI- and Anthropic-compatible HTTP server package (`lamq6 serve`)."""

from __future__ import annotations

import sys
import time

from .app import (
    BoundedHTTPServer,
    DEFAULT_PORT,
    ServerState,
    _make_hf_progress_tqdm,
    add_serve_args,
    clear_engine_prompt_cache,
    main,
    resolve_model_with_progress,
    serve,
)
from .engine import Engine
from .handlers import (
    MAX_CONNECTIONS,
    MAX_REQUEST_BYTES,
    REQUEST_TIMEOUT,
    RequestHandler,
    ServerContext,
    make_handler,
)
from .management import (
    ModelLifecycleManager,
    RuntimeSettings,
    build_catalog_payload,
)
from .runs import (
    AgentRun,
    MAX_EVENT_RING,
    MAX_FINISHED_RUNS,
    MAX_TOOL_ROUNDS,
    RunManager,
)
from .static_ui import (
    ALLOWED_MIME_TYPES,
    UI_DIR,
    UI_HEADERS,
    UI_PAGE,
    read_ui_asset,
    resolve_ui_asset,
)
from .parsers import (
    OutputParser,
    Qwen4OutputParser,
    SPECIAL,
    _reject_json_constant,
)
from .protocols import (
    EFFORTS,
    REPEAT_GUARD_MAX_RESULT_CHARS,
    REPEAT_GUARD_MIN_STREAK,
    ClientGone,
    RequestError,
    _anthropic_content,
    _canon_tool_args,
    _image_source,
    _is_loopback,
    _number,
    _prepare_vision,
    _qwen4_effort,
    anthropic_to_openai,
    apply_repetition_guard,
    format_anthropic_message,
    format_chat_completion,
    format_responses_object,
    normalize_messages,
    request_tools,
    responses_to_openai,
    tool_parameter_schemas,
)


def log(msg: str) -> None:
    """Print a timestamped server log line to stderr."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


__all__ = [
    "ALLOWED_MIME_TYPES",
    "AgentRun",
    "BoundedHTTPServer",
    "ClientGone",
    "DEFAULT_PORT",
    "EFFORTS",
    "Engine",
    "MAX_CONNECTIONS",
    "MAX_EVENT_RING",
    "MAX_FINISHED_RUNS",
    "MAX_REQUEST_BYTES",
    "MAX_TOOL_ROUNDS",
    "ModelLifecycleManager",
    "OutputParser",
    "Qwen4OutputParser",
    "REPEAT_GUARD_MAX_RESULT_CHARS",
    "REPEAT_GUARD_MIN_STREAK",
    "REQUEST_TIMEOUT",
    "RequestError",
    "RequestHandler",
    "RunManager",
    "RuntimeSettings",
    "SPECIAL",
    "ServerContext",
    "ServerState",
    "UI_DIR",
    "UI_HEADERS",
    "UI_PAGE",
    "_anthropic_content",
    "_canon_tool_args",
    "_image_source",
    "_is_loopback",
    "_make_hf_progress_tqdm",
    "_number",
    "_prepare_vision",
    "_qwen4_effort",
    "_reject_json_constant",
    "add_serve_args",
    "anthropic_to_openai",
    "apply_repetition_guard",
    "build_catalog_payload",
    "clear_engine_prompt_cache",
    "format_anthropic_message",
    "format_chat_completion",
    "format_responses_object",
    "log",
    "main",
    "make_handler",
    "normalize_messages",
    "read_ui_asset",
    "request_tools",
    "resolve_model_with_progress",
    "resolve_ui_asset",
    "responses_to_openai",
    "serve",
    "tool_parameter_schemas",
]

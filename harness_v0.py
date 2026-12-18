"""Harness prototype v0 for Physical-Engineering's Last Exam (PLE).

Runs inside the kit's serve protocol (`taskbridge.run(handler)`, see
data/kit/docs/protocol.md) but imports neither `taskbridge` nor a model SDK at
module level: the session and the model client are duck-typed, so the whole
loop runs offline against a fake session and a scripted model
(tests/test_ple_v0.py). No paid API is called anywhere in the tests.

What v0 guards against, in the order a task meets it:

* Protocol violations. Every request is checked against the wire rules before
  it is sent (`validate_frame`): ids, required fields, NUL bytes, write and
  frame size caps, usage integers. 20 malformed frames end a task, so a bad
  model tool call becomes an error message to the model, never a frame.
* HTTP 400 from the model gateway. `sanitize_request` strips the request
  fields that docs/models.md lists as 400 causes (Claude Opus 5.5 sampling
  parameters, thinking budgets and forced tool choice; Gemini 4 Argon thinking
  budgets and effort values; provider-hosted tools). A 400 is never resent
  unchanged: a context overflow trims old tool output and retries, any other
  400 ends the model loop while the deliverables already written still count.
* Transient faults. 429, 5xx, timeouts and dropped connections are retried
  with backoff that never sleeps past the task deadline.
* Timeouts and cancellation. Exec timeouts are clamped to the time left, the
  loop wraps up WRAP_UP_SEC before the limit (tools listed, tool_choice none),
  and `cancel` returns the latest summary at once. The summary, or until there
  is one the list of files written so far, is mirrored to
  `session.final_message`, which taskbridge sends if the handler is cut off.
* Cost. Every call's tokens are reported (`usage` frames) and priced from a
  price table; budgets on calls, tokens and USD force an early wrap-up.

Loop: explore (cheap effort, read-only tools) -> work (full effort) -> verify
in a fresh context (medium effort) -> at most `max_fix_rounds` fix rounds.
The model is fixed per entry (the evaluation key serves one model), so the
cost lever is reasoning effort per phase, not routing between models.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import os
import random
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# protocol limits (docs/protocol.md)
# ---------------------------------------------------------------------------

MAX_FRAME_BYTES = 16 * 2**20
MAX_WRITE_BYTES = 10_000_000
MAX_ID_CHARS = 128
MAX_USAGE_INT = 2**53 - 1
MAX_MALFORMED_FRAMES = 20
DEFAULT_EXEC_TIMEOUT = 120
EXEC_TIMEOUT_CAP = 600
REQUEST_FIELDS = {"exec": ("command",), "read_file": ("path",), "write_file": ("path", "content_b64"), "http": ("url",)}
ONE_WAY_TYPES = {"log", "usage", "done", "error"}

# ---------------------------------------------------------------------------
# model rules (docs/models.md)
# ---------------------------------------------------------------------------

SPONSORED_MODELS = (
    "gemini-4-carbon", "gemini-4-neon", "gemini-4-hydrogen", "gemini-4-argon", "gemini-3.8-flash",
    "gemini-3.1-pro-preview", "gemma-4-26b", "claude-opus-5-5", "gpt-oss-120b", "glm-5.2", "llama-4-maverick",
)
OPUS_FORBIDDEN = ("temperature", "top_p", "top_k")
HOSTED_TOOL_KEYS = ("web_search_options",)
EFFORT_ORDER = ("low", "medium", "high", "max")
PHASE_EFFORT = {"explore": "low", "work": "max", "verify": "medium", "wrap_up": "low"}
CONTEXT_FULL = re.compile(
    r"context.?(length|window)|prompt is too long|maximum prompt length|exceed[^.]{0,40}(token|context)", re.I
)
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
RETRY_WAITS = (5.0, 15.0, 30.0, 60.0, 120.0)
MAX_OVERFLOW_TRIMS = 3
CUT_KEEP = 1000

WRAP_UP_SEC = 240.0
RESULT_CHARS = 20_000
MAX_NUDGES = 3


class FrameError(ValueError):
    """A frame that the evaluator would count as malformed."""


class ToolCallError(ValueError):
    """A model tool call that cannot be executed; the message goes back to the model."""


class ModelHTTPError(Exception):
    def __init__(self, status: int, message: str = ""):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


class ModelTimeout(Exception):
    """Timeout, dropped connection, or a stream that ended without a finish reason."""


class FatalModelError(Exception):
    """The model loop cannot continue (non-retryable 4xx, retries exhausted)."""


class OutOfTime(Exception):
    """Not enough time left to wait for another model attempt."""


class Cancelled(Exception):
    """Stand-in for taskbridge.Cancelled in offline runs."""


class TaskError(Exception):
    """Stand-in for taskbridge.TaskError in offline runs."""


# ---------------------------------------------------------------------------
# frame validation
# ---------------------------------------------------------------------------


def _check_text(frame: dict[str, Any], key: str, allow_empty: bool = False) -> None:
    value = frame.get(key)
    if value is None:
        raise FrameError(f"{frame.get('type')}: missing {key}")
    if not isinstance(value, str):
        raise FrameError(f"{frame.get('type')}: {key} must be a string")
    if not value and not allow_empty:
        raise FrameError(f"{frame.get('type')}: empty {key}")
    if "\x00" in value:
        raise FrameError(f"{frame.get('type')}: NUL byte in {key}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise FrameError(f"{frame.get('type')}: {key} is not valid UTF-8") from exc


def validate_frame(frame: dict[str, Any]) -> None:
    """Raise FrameError if the evaluator would reject `frame` as malformed."""
    kind = frame.get("type")
    if kind in REQUEST_FIELDS:
        _check_text(frame, "id")
        if len(frame["id"]) > MAX_ID_CHARS:
            raise FrameError(f"{kind}: id longer than {MAX_ID_CHARS} characters")
        for key in REQUEST_FIELDS[kind]:
            _check_text(frame, key, allow_empty=key == "content_b64")
        timeout = frame.get("timeout_sec")
        if timeout is not None and (isinstance(timeout, bool) or not isinstance(timeout, int) or timeout < 1):
            raise FrameError(f"{kind}: timeout_sec must be a positive integer")
        if kind == "write_file":
            try:
                size = len(base64.b64decode(frame["content_b64"], validate=True))
            except (binascii.Error, ValueError) as exc:
                raise FrameError("write_file: content_b64 is not valid base64") from exc
            if size > MAX_WRITE_BYTES:
                raise FrameError(f"write_file: {size} bytes is over the {MAX_WRITE_BYTES} byte limit")
    elif kind == "usage":
        model = frame.get("model")
        if model is not None and not isinstance(model, str):
            raise FrameError("usage: model must be a string or null")
        for key in ("input_tokens", "output_tokens", "cache_read_tokens"):
            count = frame.get(key)
            if count is None:
                continue
            if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= MAX_USAGE_INT:
                raise FrameError(f"usage: {key} must be an integer in 0..2^53-1")
    elif kind in ("done", "error", "log"):
        key = {"done": "final_message", "error": "message", "log": "text"}[kind]
        if not isinstance(frame.get(key, ""), str):
            raise FrameError(f"{kind}: {key} must be a string")
    else:
        raise FrameError(f"unknown frame type {kind!r}")
    if len(json.dumps(frame).encode("utf-8")) > MAX_FRAME_BYTES:
        raise FrameError("frame larger than 16 MiB")


# ---------------------------------------------------------------------------
# request sanitizing and effort routing
# ---------------------------------------------------------------------------


def model_family(model: str) -> str:
    m = model.lower()
    for family in ("claude", "gemini", "gemma", "gpt-oss", "glm", "llama"):
        if family in m:
            return family
    return "other"


def allowed_efforts(model: str) -> tuple[str, ...]:
    """Claude and GLM accept max; Gemini and the rest stop at high (docs/models.md)."""
    return EFFORT_ORDER if model_family(model) in ("claude", "glm") else EFFORT_ORDER[:3]


def effort_for(model: str, phase: str) -> str:
    wanted = PHASE_EFFORT.get(phase, "high")
    allowed = allowed_efforts(model)
    return wanted if wanted in allowed else allowed[-1]


def sanitize_request(model: str, request: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return a copy of a Chat Completions request without known HTTP 400 causes, plus notes."""
    out = dict(request)
    notes: list[str] = []
    family = model_family(model)
    if isinstance(out.get("messages"), list):
        # An assistant turn that only called tools has no text. OpenAI accepts `"content": null` there,
        # Ollama answers 400 "invalid message content type: <nil>"; leaving the key out is valid for both.
        out["messages"] = [
            {k: v for k, v in m.items() if k != "content"}
            if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls") and m.get("content") is None
            else m
            for m in out["messages"]
        ]
        # An empty reply (no text, no tool calls) must not go back as null either: Ollama rejects it too.
        out["messages"] = [
            {**m, "content": ""}
            if isinstance(m, dict) and m.get("role") == "assistant" and not m.get("tool_calls") and m.get("content") is None
            else m
            for m in out["messages"]
        ]
    if "tools" in out:
        tools = [t for t in out["tools"] if isinstance(t, dict) and t.get("type") == "function"]
        if len(tools) != len(out["tools"]):
            notes.append("dropped provider-hosted tools")
        out["tools"] = tools
        if not tools:
            out.pop("tools")
            out.pop("tool_choice", None)
    for key in HOSTED_TOOL_KEYS:
        if out.pop(key, None) is not None:
            notes.append(f"dropped {key}")
    effort = out.get("reasoning_effort")
    if effort is not None and effort not in allowed_efforts(model):
        out["reasoning_effort"] = allowed_efforts(model)[-1]
        notes.append(f"reasoning_effort {effort!r} -> {out['reasoning_effort']!r}")
    if family == "claude":
        for key in OPUS_FORBIDDEN:
            if out.pop(key, None) is not None:
                notes.append(f"dropped {key}")
        thinking = out.get("thinking")
        if isinstance(thinking, dict) and (thinking.get("type") == "disabled" or "budget_tokens" in thinking):
            out.pop("thinking")
            notes.append("dropped thinking budget")
        choice = out.get("tool_choice")
        if choice is not None and choice not in ("auto", "none"):
            out["tool_choice"] = "auto"
            notes.append(f"tool_choice {choice!r} -> 'auto'")
        if "max_tokens" not in out and "max_completion_tokens" not in out:
            out["max_completion_tokens"] = 32_000
    if family == "gemini":
        if out.pop("thinking", None) is not None:
            notes.append("dropped thinking budget")
        extra = out.get("extra_body")
        if isinstance(extra, dict) and isinstance(extra.get("thinkingConfig"), dict):
            cfg = dict(extra["thinkingConfig"])
            if cfg.pop("thinkingBudget", None) is not None:
                notes.append("dropped thinkingBudget")
            out["extra_body"] = {**extra, "thinkingConfig": cfg}
    return out, notes


def mark_cache(model: str, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mark the system prompt and newest message for Claude prompt caching (others cache automatically)."""
    if model_family(model) != "claude" or not messages:
        return messages
    out = list(messages)
    for i in sorted({0, len(out) - 1}):
        content = out[i].get("content")
        if isinstance(content, str) and content:
            out[i] = {**out[i], "content": [{"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}]}
    return out


# ---------------------------------------------------------------------------
# tool calls
# ---------------------------------------------------------------------------


def _function(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False},
        },
    }


TOOLS: dict[str, dict[str, Any]] = {
    "bash": _function(
        "bash", "Run a bash command in the task's working directory. Each call is a fresh shell.",
        {"command": {"type": "string"}, "timeout_sec": {"type": "integer", "minimum": 1}}, ["command"]),
    "read_file": _function(
        "read_file", "Read a text file. Use offset and max_chars to page through large files.",
        {"path": {"type": "string"}, "offset": {"type": "integer", "minimum": 0},
         "max_chars": {"type": "integer", "minimum": 1}}, ["path"]),
    "write_file": _function(
        "write_file", "Create or overwrite a text file (parent directories are created).",
        {"path": {"type": "string"}, "content": {"type": "string"}, "append": {"type": "boolean"}},
        ["path", "content"]),
}
READ_ONLY_TOOLS = ("bash", "read_file")
_JSON_TYPES = {"string": str, "integer": int, "boolean": bool}


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON text as the model produced it
    # Provider fields beyond the standard ones, sent back verbatim with the call in later requests: Gemini 3+
    # puts the thought signature in `extra_content` and answers HTTP 400 when a replayed call lacks it.
    extra: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)
    function_extra: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


def parse_tool_call(call: ToolCall, allowed: tuple[str, ...] = tuple(TOOLS)) -> dict[str, Any]:
    """Validate a model tool call against its schema; raise ToolCallError with a message for the model."""
    if call.name not in allowed:
        raise ToolCallError(f"unknown tool {call.name!r}; available: {', '.join(allowed)}")
    try:
        args = json.loads(call.arguments) if call.arguments.strip() else {}
    except json.JSONDecodeError as exc:
        raise ToolCallError(f"arguments are not valid JSON ({exc.msg} at char {exc.pos})") from exc
    if not isinstance(args, dict):
        raise ToolCallError("arguments must be a JSON object")
    params = TOOLS[call.name]["function"]["parameters"]
    unknown = set(args) - set(params["properties"])
    if unknown:
        raise ToolCallError(f"unknown argument(s) {sorted(unknown)}; allowed: {sorted(params['properties'])}")
    for key in params["required"]:
        if key not in args:
            raise ToolCallError(f"missing required argument {key!r}")
    for key, value in args.items():
        spec = params["properties"][key]
        expected = _JSON_TYPES[spec["type"]]
        if (isinstance(value, bool) and expected is not bool) or not isinstance(value, expected):
            raise ToolCallError(f"argument {key!r} must be a {spec['type']}")
        if "minimum" in spec and value < spec["minimum"]:
            raise ToolCallError(f"argument {key!r} must be >= {spec['minimum']}")
    for key in ("command", "path"):
        if key in args:
            if not args[key].strip():
                raise ToolCallError(f"argument {key!r} is empty")
            if "\x00" in args[key]:
                raise ToolCallError(f"argument {key!r} contains a NUL byte")
    if "content" in args and len(args["content"].encode("utf-8")) > MAX_WRITE_BYTES:
        raise ToolCallError("content is over 10 MB; write the file in parts with append=true")
    return args


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Price:
    """USD per million tokens. Fill from the Vertex AI Model Garden pricing pages."""

    input_per_mtok: float
    output_per_mtok: float
    cache_read_per_mtok: float | None = None


# Unknown until read from cloud.google.com/model-garden/pricing; None reports tokens only.
PRICES: dict[str, Price | None] = {m: None for m in SPONSORED_MODELS}


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0  # all prompt tokens, cached ones included (protocol convention)
    output_tokens: int = 0
    cache_read_tokens: int = 0


@dataclass
class CostTracker:
    price: Price | None = None
    max_calls: int | None = None
    max_tokens: int | None = None
    max_usd: float | None = None
    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0

    def record(self, usage: Usage) -> None:
        self.calls += 1
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens
        self.cache_read_tokens += usage.cache_read_tokens

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def usd(self) -> float | None:
        if self.price is None:
            return None
        cached = min(self.cache_read_tokens, self.input_tokens)
        cache_rate = self.price.cache_read_per_mtok if self.price.cache_read_per_mtok is not None \
            else self.price.input_per_mtok
        return ((self.input_tokens - cached) * self.price.input_per_mtok + cached * cache_rate
                + self.output_tokens * self.price.output_per_mtok) / 1e6

    def over_budget(self) -> str | None:
        if self.max_calls is not None and self.calls >= self.max_calls:
            return f"call budget reached ({self.calls} calls)"
        if self.max_tokens is not None and self.total_tokens >= self.max_tokens:
            return f"token budget reached ({self.total_tokens} tokens)"
        usd = self.usd
        if self.max_usd is not None and usd is not None and usd >= self.max_usd:
            return f"cost budget reached (${usd:.2f})"
        return None


# ---------------------------------------------------------------------------
# time
# ---------------------------------------------------------------------------


class Deadline:
    """Task clock from limits.agent_timeout_sec (None means untimed)."""

    def __init__(self, total_sec: float | None, clock: Callable[[], float] = time.monotonic,
                 wrap_up_sec: float = WRAP_UP_SEC):
        self.clock = clock
        self.start = clock()
        self.total = total_sec
        self.wrap_up_sec = wrap_up_sec

    def remaining(self) -> float:
        if self.total is None:
            return float("inf")
        return self.total - (self.clock() - self.start)

    def elapsed_share(self) -> float:
        if not self.total:
            return 0.0
        return min(1.0, (self.clock() - self.start) / self.total)

    def at(self, share: float) -> float:
        """Absolute clock time at `share` of the task budget (inf when untimed)."""
        return float("inf") if self.total is None else self.start + share * self.total

    def should_wrap_up(self, phase_end: float = float("inf")) -> bool:
        return self.remaining() <= self.wrap_up_sec or self.clock() >= phase_end

    def exec_timeout(self, requested: int | None, cap: int = EXEC_TIMEOUT_CAP) -> int:
        """Clamp an exec timeout to the cap and to the time left minus 2 s (protocol rule)."""
        timeout = min(int(requested or DEFAULT_EXEC_TIMEOUT), cap)
        left = self.remaining()
        if left != float("inf"):
            timeout = min(timeout, int(left - 2))
        return max(1, timeout)


# ---------------------------------------------------------------------------
# model calls
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelReply:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = "stop"
    extra: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)  # message-level provider fields


Sleep = Callable[[float], Awaitable[None]]


async def call_with_retries(
    complete: Callable[[dict[str, Any]], Awaitable[ModelReply]],
    request: dict[str, Any],
    deadline: Deadline,
    sleep: Sleep = asyncio.sleep,
    on_overflow: Callable[[dict[str, Any]], dict[str, Any] | None] | None = None,
    rng: random.Random | None = None,
    log: Callable[[str], None] | None = None,
) -> ModelReply:
    """One model call with the retry rules from docs/models.md ("Tips for calling models")."""
    rng = rng or random.Random(0)
    failures = 0
    trims = 0
    while True:
        try:
            reply = await complete(request)
            if reply.finish_reason in ("", None):  # stream ended without a finish reason
                raise ModelTimeout("reply ended without a finish reason")
            return reply
        except ModelHTTPError as exc:
            if exc.status == 400:
                if on_overflow is not None and CONTEXT_FULL.search(exc.message) and trims < MAX_OVERFLOW_TRIMS:
                    trimmed = on_overflow(request)
                    if trimmed is None:
                        raise FatalModelError(f"context full and nothing left to trim: {exc}") from exc
                    request, trims = trimmed, trims + 1
                    if log:
                        log(f"context overflow, trimmed history ({trims})")
                    continue
                raise FatalModelError(f"invalid request, not retried: {exc}") from exc
            if exc.status not in RETRYABLE_STATUS and exc.status < 500:
                raise FatalModelError(f"non-retryable model error: {exc}") from exc
            reason = str(exc)
        except ModelTimeout as exc:
            reason = f"timeout: {exc}"
        if failures >= len(RETRY_WAITS):
            raise FatalModelError(f"model call failed {failures + 1} times; last: {reason}")
        wait = RETRY_WAITS[failures] * rng.uniform(0.8, 1.2)
        failures += 1
        if deadline.remaining() - wait <= deadline.wrap_up_sec:
            raise OutOfTime(f"no time to retry after {reason}")
        if log:
            log(f"retry {failures} in {wait:.0f}s after {reason}")
        await sleep(wait)


def trim_oldest_tool_result(messages: list[dict[str, Any]], keep: int = CUT_KEEP) -> bool:
    """Shorten the oldest long tool result in place (head and tail kept); False if none is left."""
    for i, m in enumerate(messages):
        content = m.get("content")
        if m.get("role") == "tool" and isinstance(content, str) and len(content) > keep + 100:
            half = keep // 2
            cut = f"{content[:half]}\n[... {len(content) - keep} characters cut ...]\n{content[-half:]}"
            messages[i] = {**m, "content": cut}
            return True
    return False


def trim_tool_results(request: dict[str, Any], keep: int = CUT_KEEP) -> dict[str, Any] | None:
    """Request copy with the oldest long tool result shortened; None if nothing is left to cut."""
    messages = list(request.get("messages", []))
    return {**request, "messages": messages} if trim_oldest_tool_result(messages, keep) else None


def assistant_message(reply: ModelReply) -> dict[str, Any]:
    """History entry for a reply. Text-less tool-call turns keep null content (dropped when sent); a reply with
    neither text nor tool calls is stored as "" (OpenAI-compatible servers such as Ollama reject null there)."""
    message: dict[str, Any] = {**reply.extra, "role": "assistant",
                               "content": reply.text or (None if reply.tool_calls else "")}
    if reply.tool_calls:
        message["tool_calls"] = [
            {**c.extra, "id": c.id, "type": "function",
             "function": {**c.function_extra, "name": c.name, "arguments": c.arguments}}
            for c in reply.tool_calls]
    return message


# Standard fields of a chat message, a tool call and its function. Anything else a provider sends is kept and
# replayed with the message (see ToolCall.extra).
MESSAGE_FIELDS = frozenset({"role", "content", "tool_calls", "function_call", "refusal", "audio", "annotations",
                            "reasoning_content", "reasoning"})
CALL_FIELDS = frozenset({"index", "id", "type", "function"})
FUNCTION_FIELDS = frozenset({"name", "arguments"})


def extra_fields(part: Any, known: frozenset[str]) -> dict[str, Any]:
    """Non-null fields of `part` outside `known`: dict keys, or the OpenAI SDK's undeclared `model_extra`."""
    fields = part if isinstance(part, dict) else (getattr(part, "model_extra", None) or {})
    return {k: v for k, v in fields.items() if k not in known and v is not None}


def merged(old: Any, new: Any) -> Any:
    """Merge one stream delta's extra value into the accumulated one: dicts by key, lists appended, else replaced."""
    if isinstance(old, dict) and isinstance(new, dict):
        return {**old, **{k: merged(old.get(k), v) for k, v in new.items()}}
    if isinstance(old, list) and isinstance(new, list):
        return old + new
    return new


def context_chars(messages: list[dict[str, Any]]) -> int:
    return sum(len(json.dumps(m)) for m in messages)


def reply_from_openai(response: Any) -> ModelReply:
    """Convert an OpenAI-SDK chat completion object to a ModelReply."""
    choice = response.choices[0]
    message = choice.message
    calls = tuple(
        ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments or "",
                 extra=extra_fields(c, CALL_FIELDS), function_extra=extra_fields(c.function, FUNCTION_FIELDS))
        for c in (message.tool_calls or [])
    )
    usage = getattr(response, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None)
    return ModelReply(
        text=message.content or "",
        tool_calls=calls,
        usage=Usage(
            input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            cache_read_tokens=int(getattr(details, "cached_tokens", 0) or 0),
        ),
        finish_reason=choice.finish_reason or "",
        extra=extra_fields(message, MESSAGE_FIELDS),
    )


def stream_setting(value: str | None) -> bool:
    """HARNESS_STREAM: '1', 'true', 'yes' or 'on' streams every call (SSE); unset or '0' does not."""
    value = (value or "0").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off", ""):
        return False
    raise RuntimeError(f"HARNESS_STREAM={value!r}: expected 1 or 0")


class StreamedReply:
    """Accumulates streamed chat-completion chunks (SDK objects or dicts) into one ModelReply."""

    def __init__(self) -> None:
        self.text: list[str] = []
        self.calls: dict[int, dict[str, Any]] = {}
        self.finish_reason = ""
        self.usage = Usage()
        self.extra: dict[str, Any] = {}  # message-level provider fields, replayed with the message

    def add(self, chunk: Any) -> None:
        usage = _field(chunk, "usage")
        if usage is not None:
            details = _field(usage, "prompt_tokens_details")
            self.usage = Usage(int(_field(usage, "prompt_tokens") or 0), int(_field(usage, "completion_tokens") or 0),
                               int(_field(details, "cached_tokens") or 0) if details is not None else 0)
        for choice in _field(chunk, "choices") or []:
            delta = _field(choice, "delta")
            if delta is not None:
                self.extra = merged(self.extra, extra_fields(delta, MESSAGE_FIELDS))
                if _field(delta, "content"):
                    self.text.append(_field(delta, "content"))
                for part in _field(delta, "tool_calls") or []:
                    index = int(_field(part, "index") or 0)
                    call = self.calls.setdefault(
                        index, {"id": "", "name": "", "arguments": [], "extra": {}, "function_extra": {}})
                    call["extra"] = merged(call["extra"], extra_fields(part, CALL_FIELDS))
                    call["id"] = _field(part, "id") or call["id"]
                    function = _field(part, "function")
                    if function is not None:
                        call["name"] = _field(function, "name") or call["name"]
                        call["function_extra"] = merged(call["function_extra"],
                                                        extra_fields(function, FUNCTION_FIELDS))
                        if _field(function, "arguments"):
                            call["arguments"].append(_field(function, "arguments"))
            if _field(choice, "finish_reason"):
                self.finish_reason = _field(choice, "finish_reason")

    def reply(self) -> ModelReply:
        """The accumulated reply; finish_reason stays "" when the stream was cut (call_with_retries retries)."""
        calls = tuple(ToolCall(c["id"] or f"call_{i}", c["name"], "".join(c["arguments"]),
                               extra=c["extra"], function_extra=c["function_extra"])
                      for i, c in sorted(self.calls.items()) if c["name"])
        return ModelReply(text="".join(self.text), tool_calls=calls, usage=self.usage, finish_reason=self.finish_reason,
                          extra=self.extra)


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


class OpenAIChatClient:
    """Chat Completions client for the evaluator's proxy (reads OPENAI_BASE_URL / OPENAI_API_KEY).

    Non-streaming by default. With stream=True (HARNESS_STREAM=1 in submission.yaml env:) every call is an SSE
    stream: bytes start flowing at once, so a tunnel that needs the response to start within about two minutes
    (Cloudflare answers 524) or a proxy idle limit never cuts a long generation.
    """

    def __init__(self, timeout_sec: float = 1700.0, stream: bool | None = None):
        from openai import AsyncOpenAI  # lazy: not installed in the local test environment
        import os

        self._client = AsyncOpenAI(timeout=timeout_sec, max_retries=0)  # retries are ours
        self.stream = stream_setting(os.environ.get("HARNESS_STREAM")) if stream is None else stream

    async def complete(self, request: dict[str, Any]) -> ModelReply:
        import openai

        try:
            if self.stream:
                acc = StreamedReply()
                stream = await self._client.chat.completions.create(
                    **request, stream=True, stream_options={"include_usage": True})
                async for chunk in stream:
                    acc.add(chunk)
                return acc.reply()
            response = await self._client.chat.completions.create(**request)
        except openai.APIStatusError as exc:
            raise ModelHTTPError(exc.status_code, str(exc)) from exc
        except (openai.APITimeoutError, openai.APIConnectionError) as exc:
            raise ModelTimeout(str(exc)) from exc
        except openai.APIError as exc:  # an error event inside a stream: retry like a cut stream
            raise ModelTimeout(f"stream error: {exc}") from exc
        return reply_from_openai(response)


# ---------------------------------------------------------------------------
# the agent
# ---------------------------------------------------------------------------

EXPLORE_PROMPT = """You are a licensed professional engineer preparing to solve a task in a Linux container \
with no internet. Explore before you solve: list the project files, open the drawings, schedules, specs and \
code excerpts that matter, and note units and governing code clauses. Then reply, without tool calls, with a \
plan: every required deliverable (exact path and format), the method and governing equations, the inputs each \
step uses, and the independent checks you will run (hand calculation, units, code limits, totals)."""

WORK_PROMPT = """You are a licensed professional engineer. Produce the deliverables the task asks for, at the \
exact paths and in the exact formats it names. Compute numbers with scripts (python3 is available) rather than \
in your head, keep units explicit, cite the code clause or input file behind each design value, and check every \
result against an independent estimate. Write the deliverable files early and refine them; a partial file that \
exists is graded, a perfect one that was never written is not. When done, reply without tool calls with a short \
summary: each deliverable path, what it contains, key results, and assumptions."""

VERIFY_PROMPT = """You are the checking engineer. Using read-only tools, inspect the deliverables named in the \
summary against the task. Check that each file exists at the required path and format, numbers are internally \
consistent, units and code limits are right, and nothing the task requires is missing. Reply with PASS on the \
first line if there is nothing material to fix; otherwise reply with a numbered list of concrete issues."""

WRAP_UP_MESSAGE = "Time or budget is almost up. Stop using tools and reply with your summary now."
NUDGE_WRITE = "You have not written any deliverable yet. Write your current best version of every deliverable now, then keep refining."
NUDGE_CONTINUE = "Continue. Use the tools, or reply with your summary if you are done."
NUDGE_EMPTY = "Your last reply was empty. Continue: call a tool, or reply with your summary if you are done."


@dataclass
class HarnessConfig:
    model: str
    price: Price | None = None
    max_calls: int | None = None  # set from dev-run call counts; a cap that bites mid-work costs score
    max_tokens: int | None = None
    max_usd: float | None = None
    max_fix_rounds: int = 2
    explore_share: float = 0.15  # explore phase ends at this share of the task time
    verify_share: float = 0.80  # the work phase ends here, leaving time to verify and fix
    wrap_up_sec: float = WRAP_UP_SEC
    result_chars: int = RESULT_CHARS
    max_output_tokens: int = 32_000
    # Trim old tool output before the history reaches this size (~4 chars per token), so a
    # context-overflow 400 should not happen. 400k chars is about 100k tokens; lower it for
    # models with small windows (docs/models.md only states Gemini 4 Argon's, 1,048,576).
    max_context_chars: int = 400_000
    # "auto" sends the phase's reasoning_effort; "off" omits the field, for model servers that reject it
    # (Ollama answers 400 "does not support thinking" for models without a thinking mode); "none" sends
    # reasoning_effort "none" on every call, which turns thinking off on servers whose models think by default.
    reasoning_effort: str = "auto"

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> HarnessConfig:
        env = dict(os.environ if env is None else env)
        model = env.get("MODEL_NAME", "")
        if not model:
            raise RuntimeError("MODEL_NAME is not set (the evaluator sets it from submission.yaml)")
        max_usd = env.get("HARNESS_MAX_USD")
        price = PRICES.get(model)
        if env.get("HARNESS_PRICE_IN") and env.get("HARNESS_PRICE_OUT"):
            # USD per million tokens for the model actually called; enables the HARNESS_MAX_USD cap.
            cached = env.get("HARNESS_PRICE_CACHED")
            price = Price(float(env["HARNESS_PRICE_IN"]), float(env["HARNESS_PRICE_OUT"]),
                          float(cached) if cached else None)
        return cls(
            model=model,
            price=price,
            max_calls=int(env["HARNESS_MAX_CALLS"]) if env.get("HARNESS_MAX_CALLS") else None,
            max_tokens=int(env["HARNESS_MAX_TOKENS"]) if env.get("HARNESS_MAX_TOKENS") else None,
            max_usd=float(max_usd) if max_usd else None,
            max_output_tokens=int(env.get("MAX_OUTPUT_TOKENS", "32000")),
            max_context_chars=int(env.get("HARNESS_MAX_CONTEXT_CHARS", "400000")),
            reasoning_effort=reasoning_effort_setting(env.get("HARNESS_REASONING_EFFORT", "auto")),
        )


def reasoning_effort_setting(value: str) -> str:
    """'auto' (default), 'off' or 'none'; anything else is a configuration error worth failing on at start."""
    value = (value or "auto").strip().lower()
    if value not in ("auto", "off", "none"):
        raise RuntimeError(f"HARNESS_REASONING_EFFORT={value!r}: expected 'auto', 'off' or 'none'")
    return value


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n[... {len(text) - limit} characters cut ...]\n{text[-half:]}"


class Harness:
    def __init__(
        self,
        session: Any,
        complete: Callable[[dict[str, Any]], Awaitable[ModelReply]],
        config: HarnessConfig,
        *,
        sleep: Sleep = asyncio.sleep,
        clock: Callable[[], float] = time.monotonic,
        cancelled: tuple[type[BaseException], ...] = (Cancelled,),
        task_errors: tuple[type[BaseException], ...] = (TaskError,),
    ):
        self.session = session
        self.complete = complete
        self.config = config
        self.sleep = sleep
        self.cancelled = cancelled
        self.task_errors = task_errors
        task = session.task
        limits = task.get("limits") or {}
        self.instruction: str = task["instruction"]
        self.workdir: str = task.get("workdir") or "/app"
        self.exec_cap = int(limits.get("exec_timeout_sec") or EXEC_TIMEOUT_CAP)
        self.deadline = Deadline(limits.get("agent_timeout_sec"), clock, config.wrap_up_sec)
        self.tracker = CostTracker(config.price, config.max_calls, config.max_tokens, config.max_usd)
        self.rng = random.Random(0)
        self.writes = 0
        self.rejected_calls = 0
        self.summary = "No deliverable was written."
        self.has_summary = False
        self.written: list[str] = []
        self.notes: list[str] = []

    # -- plumbing ------------------------------------------------------------

    async def _log(self, text: str) -> None:
        try:
            await self.session.log(text[:2000])
        except self.cancelled:
            raise
        except Exception:  # noqa: BLE001 - a lost log line must never stop the task
            self.notes.append(f"log failed: {text[:80]}")

    def _publish(self, text: str) -> None:
        self.summary = text
        if hasattr(self.session, "final_message"):
            self.session.final_message = text

    def _set_summary(self, text: str) -> None:
        if text.strip():
            self.has_summary = True
            self._publish(text.strip())

    def _note_write(self, path: str) -> None:
        """Until the model writes its summary, the final message lists the files written so far."""
        if path not in self.written:
            self.written.append(path)
        if not self.has_summary:
            self._publish(f"Deliverables written so far: {', '.join(self.written)}")

    def _request(self, messages: list[dict[str, Any]], tools: tuple[str, ...], phase: str) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.config.model,
            "messages": mark_cache(self.config.model, messages),
            "reasoning_effort": effort_for(self.config.model, phase),
            "max_completion_tokens": self.config.max_output_tokens,  # as in the kit's minimal sample
        }
        if tools:
            # The wrap-up keeps the tool list (the history holds tool calls) but forbids new calls,
            # as the kit's minimal sample does.
            request["tools"] = [TOOLS[name] for name in tools]
            request["tool_choice"] = "none" if phase == "wrap_up" else "auto"
        clean, notes = sanitize_request(self.config.model, request)
        self.notes.extend(notes)
        return clean

    async def _ask(self, messages: list[dict[str, Any]], tools: tuple[str, ...], phase: str) -> ModelReply:
        while context_chars(messages) > self.config.max_context_chars and trim_oldest_tool_result(messages):
            pass  # proactive: cheaper than an overflow 400, which may count against the task
        reply = await call_with_retries(
            self.complete, self._request(messages, tools, phase), self.deadline, self.sleep,
            on_overflow=trim_tool_results, rng=self.rng, log=self.notes.append,
        )
        self.tracker.record(reply.usage)
        await self.session.usage(self.config.model, reply.usage.input_tokens, reply.usage.output_tokens,
                                 reply.usage.cache_read_tokens)
        return reply

    # -- tools -----------------------------------------------------------------

    async def _run_tool(self, call: ToolCall, allowed: tuple[str, ...]) -> str:
        try:
            args = parse_tool_call(call, allowed)
        except ToolCallError as exc:
            self.rejected_calls += 1
            return f"error: {exc}"
        try:
            if call.name == "bash":
                timeout = self.deadline.exec_timeout(args.get("timeout_sec"), self.exec_cap)
                result = await self.session.exec(args["command"], timeout)
                flags = (" [output truncated]" if result.get("truncated") else "") + \
                        (" [timed out]" if result.get("timed_out") else "")
                return _clip(f"exit_code={result.get('exit_code')}{flags}\n{result.get('output', '')}",
                             self.config.result_chars)
            if call.name == "read_file":
                data = await self.session.read_file(args["path"])
                text = data.decode("utf-8", errors="replace")
                offset = args.get("offset", 0)
                limit = args.get("max_chars", self.config.result_chars)
                chunk = text[offset:offset + limit]
                more = f"\n[{len(text) - offset - len(chunk)} more characters]" if offset + limit < len(text) else ""
                return _clip(chunk, self.config.result_chars) + more
            await self.session.write_file(args["path"], args["content"].encode("utf-8"),
                                          append=args.get("append", False))
            self.writes += 1
            self._note_write(args["path"])
            return f"wrote {args['path']}"
        except self.task_errors as exc:
            return f"error: {exc}"

    # -- conversation ----------------------------------------------------------

    async def _converse(self, messages: list[dict[str, Any]], tools: tuple[str, ...], phase: str,
                        phase_end: float = float("inf")) -> str:
        """Run tool-using turns until the model replies without tools, time runs out, or the budget is spent."""
        nudges = 0
        nudged_write = False
        while True:
            budget = self.tracker.over_budget()
            if budget or self.deadline.should_wrap_up(phase_end):
                if budget:
                    self.notes.append(budget)  # budgets are soft: one tool-less wrap-up call per phase
                messages.append({"role": "user", "content": WRAP_UP_MESSAGE})
                reply = await self._ask(messages, tools, "wrap_up")
                messages.append({"role": "assistant", "content": reply.text})
                return reply.text
            reply = await self._ask(messages, tools, phase)
            messages.append(assistant_message(reply))
            if not reply.tool_calls:
                if reply.text.strip():
                    return reply.text
                nudges += 1
                if nudges > MAX_NUDGES:
                    return ""
                messages.append({"role": "user", "content": NUDGE_EMPTY if not reply.text else NUDGE_CONTINUE})
                continue
            nudges = 0
            for call in reply.tool_calls:
                result = await self._run_tool(call, tools)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            if (phase == "work" and not nudged_write and self.writes == 0
                    and self.deadline.elapsed_share() >= 0.5):
                messages.append({"role": "user", "content": NUDGE_WRITE})
                nudged_write = True

    def _task_message(self, extra: str = "") -> str:
        return f"Working directory: {self.workdir}\n\nTask:\n{self.instruction}" + (f"\n\n{extra}" if extra else "")

    async def run(self) -> str:
        """Explore, work, verify and fix; always returns a summary, never raises."""
        try:
            explore = [{"role": "system", "content": EXPLORE_PROMPT}, {"role": "user", "content": self._task_message()}]
            plan = await self._converse(explore, READ_ONLY_TOOLS, "explore", self.deadline.at(self.config.explore_share))
            work = [{"role": "system", "content": WORK_PROMPT},
                    {"role": "user", "content": self._task_message(f"Plan from the exploration step:\n{plan}")}]
            self._set_summary(await self._converse(work, tuple(TOOLS), "work", self.deadline.at(self.config.verify_share)))
            for _ in range(self.config.max_fix_rounds):
                if self.deadline.should_wrap_up() or self.tracker.over_budget():
                    break
                check = [{"role": "system", "content": VERIFY_PROMPT},
                         {"role": "user", "content": self._task_message(
                             f"Plan:\n{plan}\n\nThe engineer's summary:\n{self.summary}")}]
                verdict = await self._converse(check, READ_ONLY_TOOLS, "verify")
                if verdict.strip().upper().startswith("PASS") or not verdict.strip():
                    break
                work.append({"role": "user", "content": f"The checking engineer found these issues:\n{verdict}\n\n"
                                                        "Fix them in the deliverable files, then reply with an "
                                                        "updated summary."})
                self._set_summary(await self._converse(work, tuple(TOOLS), "work"))
        except self.cancelled:
            self.notes.append("cancelled by the evaluator")
        except (FatalModelError, OutOfTime) as exc:
            self.notes.append(f"model loop stopped: {exc}")
            await self._safe_log(f"model loop stopped: {exc}")
        except Exception as exc:  # noqa: BLE001 - the task must still end with done
            self.notes.append(f"harness error: {type(exc).__name__}: {exc}")
            await self._safe_log(f"harness error: {type(exc).__name__}: {exc}")
        return self.summary

    async def _safe_log(self, text: str) -> None:
        try:
            await self._log(text)
        except BaseException:  # noqa: BLE001 - cancelled while logging: nothing more to do
            pass


async def solve(session: Any, complete: Callable[[dict[str, Any]], Awaitable[ModelReply]], config: HarnessConfig,
                **kwargs: Any) -> str:
    return await Harness(session, complete, config, **kwargs).run()


def main() -> None:  # pragma: no cover - needs the kit's taskbridge.py and the evaluator proxy
    import taskbridge  # copied from data/kit/sample_submissions into the submission repo

    config = HarnessConfig.from_env()
    client = OpenAIChatClient()

    async def handler(session: Any) -> str:
        return await solve(session, client.complete, config,
                           cancelled=(taskbridge.Cancelled,), task_errors=(taskbridge.TaskError,))

    taskbridge.run(handler)


if __name__ == "__main__":  # pragma: no cover
    main()

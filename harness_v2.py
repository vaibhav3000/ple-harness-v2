"""Harness v2 for PLE: constraint ledger, deterministic gates, clean-context critic, cache-stable context.

Builds on harness_v1 (finish gate, checkpoints, salvage, deadline-bounded calls). Everything is
generic: the only task knowledge is the instruction and the files and MCP servers of the task.

Phase 0, before the first model turn (zero tokens)
    ple_sweep.py runs in the container: WORKSPACE_MANIFEST.json and ranked candidate obligations
    (regex sweep with file, page and line spans). MCP servers, if any, add their tool catalog.
Ledger
    record_constraints / map_obligations keep an append-only constraint ledger (ple_constraints).
    From the 25% checkpoint a family-coverage audit holds `finish` until the top-ranked obligations
    are mapped or dismissed and every family they name has a row. The hold is bounded (rounds and
    the T-15 min cutoff) and write_file stays open, so it delays `done` but never blocks it.
Finish gate
    v1 checks (files open, self-check exits 0, register audit, hedges), then ple_gates.py in the
    container: ledger rows land in deliverable rows with verdicts, numeric rows carry units,
    workbooks hold no error or uncached cells, quantities agree across files and the summary, no
    placeholders or hedges, and the clash and topology kernel when a geometry export is given.
    Red reports return tickets. Three red reports in a row with the same failing ids trip the
    thrash breaker and the finish is accepted.
Critic
    One tool-less call per cycle (at most 2) sees only the manifest, the ledger, the gate report and
    capped deliverable extracts. Tickets that cite no ledger id, obligation id or file are dropped.
Context and cost
    Within a phase the history is append-only (v0 trimmed old tool results in place, which breaks
    the cached prefix). Over the size limit it is compacted once into STATE_BRIEF.md. exec output
    is ANSI-stripped, repeated lines collapsed and long output saved to a restorable file; repeated
    identical reads are answered with a pointer. Budget comes in two tranches: base, plus a rescue
    tranche that unlocks only while a deterministic gate is red.
"""

from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import io
import json
import math
import posixpath
import re
import time
import zipfile
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import harness_v0 as v0
import harness_v1 as v1
import ple_constraints as pc
import ple_gates as pg
import ple_sweep as ps
from harness_v0 import ModelReply, ToolCall, ToolCallError

STATE_DIR = "/tmp/ple_state"
SPEC_PATH = f"{STATE_DIR}/gates_spec.json"
REPORT_PATH = f"{STATE_DIR}/gates_report.json"  # ple_gates writes it next to the spec
EXTRACTS_PATH = f"{STATE_DIR}/extracts.json"
GATES_TOOL = f"{v1.TOOLS_DIR}/ple_gates.py"
SWEEP_TOOL = f"{v1.TOOLS_DIR}/ple_sweep.py"
GATES_SRC = Path(str(pg.__file__)).read_text(encoding="utf-8")
SWEEP_SRC = Path(str(ps.__file__)).read_text(encoding="utf-8")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")
MAX_TICKETS = 25
ONCE_CHECKS = ("form",)  # advisory: ticketed the first time a finding appears, never blocking after

# ---------------------------------------------------------------------------
# tools (plain JSON Schema: type, properties, required, enum, items, description)
# ---------------------------------------------------------------------------

_STR: dict[str, Any] = {"type": "string"}
_ROW = {
    "type": "object",
    "properties": {
        "id": _STR,
        "family": {"type": "string", "enum": list(pc.FAMILIES)},
        "binding": {"type": "string", "enum": list(pc.BINDINGS)},
        "source_span": {
            "type": "object",
            "description": "Where the requirement is stated: file plus page, line or cell, and the quoted text.",
            "properties": {"file": _STR, "page": {"type": "integer"}, "line": {"type": "integer"}, "cell": _STR,
                           "text": _STR},
            "required": ["file", "text"]},
        "predicate": {"type": "string", "description": "<=, <, >=, > or == for a numeric limit; else the rule in words"},
        "unit": _STR,
        "deliverable_target": {"type": "string",
                               "description": "<file>#row:<id>, <file>#<Sheet>!<Cell> or <file>#text:<snippet>"},
        "verifier_type": {"type": "string", "enum": list(pc.VERIFIER_TYPES)},
        "status": {"type": "string", "enum": list(pc.STATUSES)},
        "evidence": {
            "type": "object",
            "description": "Design value and limit, each with its unit (for example '12.5 kN' and '15 kN'), and "
                           "where the deliverable shows them.",
            "properties": {"value": _STR, "limit": _STR, "where": _STR}},
    },
    "required": list(pc.REQUIRED),
}
RECORD_TOOL = v0._function(
    "record_constraints", "Append rows to the constraint ledger. It is append-only: send a row again with the same "
                          "id to revise it.", {"rows": {"type": "array", "items": _ROW}}, ["rows"])
MAP_TOOL = v0._function(
    "map_obligations", "Map ranked obligations (O-0001, ...) to ledger ids or dismiss them with a reason; dismiss "
                       "every obligation of a superseded or irrelevant document at once with dismiss_files.",
    {"mappings": {"type": "array", "items": {"type": "object", "properties": {
        "obligation": {"type": "string", "description": "O-#### id from the phase 0 sweep"},
        "constraint_id": {"type": "string", "description": "ledger id that covers it"},
        "dismiss_reason": {"type": "string", "description": "why it does not bind this deliverable"}},
        "required": ["obligation"]}},
     "dismiss_files": {"type": "array", "items": {"type": "object", "properties": {"file": _STR, "reason": _STR},
                                                  "required": ["file", "reason"]}}},
    ["mappings"])
FINISH_V2 = json.loads(json.dumps(v1.FINISH_TOOL))
FINISH_V2["function"]["parameters"]["properties"]["geometry"] = {
    "type": "string", "description": "Path of the geometry export (see the work prompt) when the deliverable places "
                                     "3D elements that must not clash; the gate runs the clash and topology kernel."}
TOOLS: dict[str, dict[str, Any]] = {**v1.TOOLS, "finish": FINISH_V2, "record_constraints": RECORD_TOOL,
                                    "map_obligations": MAP_TOOL}
MCP_DESCRIBE_TOOL = v0._function(
    "mcp_describe", "Look up a task MCP tool: its exact name gives its description and argument schema; any other "
                    "word lists the matching tool names.",
    {"name": {"type": "string"},
     "server": {"type": "string", "description": "server name, needed only when two servers share a tool name"}},
    ["name"])
MCP_CALL_TOOL = v0._function(
    "mcp_call", "Call a task MCP tool (project applications such as documents, spreadsheets, email or CAD). Returns "
                "its text result; save_to also writes the full result to a file in the workspace.",
    {"tool": {"type": "string"},
     "arguments": {"type": "string", "description": "JSON object with the tool's arguments, for example "
                                                    "{\"path\": \"specs/a.pdf\"}; {} or empty for none"},
     "server": {"type": "string", "description": "server name, needed only when two servers share a tool name"},
     "save_to": {"type": "string", "description": "optional file path for the full result"}},
    ["tool"])
TOOLS.update({"mcp_describe": MCP_DESCRIBE_TOOL, "mcp_call": MCP_CALL_TOOL})
LEDGER_TOOLS = ("record_constraints", "map_obligations")
MCP_TOOLS = ("mcp_describe", "mcp_call")
SURVEY_TOOLS = v1.READ_ONLY_TOOLS + LEDGER_TOOLS
WORK_TOOLS = v1.WORK_TOOLS + LEDGER_TOOLS
MCP_RULES = """Task MCP servers. This task serves project applications as MCP tools (listed in the first \
message). Use mcp_describe to see a tool's arguments and mcp_call to run it. Save large results into the \
workspace with save_to and process them with bash."""


def parse_call(call: ToolCall, allowed: Sequence[str]) -> dict[str, Any]:
    """v1 rules, plus the ledger and MCP tools and finish's optional geometry path."""
    if call.name in MCP_TOOLS:
        return parse_mcp_call(call, allowed)
    if call.name not in (*LEDGER_TOOLS, "finish"):
        return v1.parse_call(call, tuple(a for a in allowed if a not in LEDGER_TOOLS))
    if call.name not in allowed:
        raise ToolCallError(f"unknown tool {call.name!r}; available: {', '.join(allowed)}")
    try:
        args = json.loads(call.arguments) if call.arguments.strip() else {}
    except json.JSONDecodeError as exc:
        raise ToolCallError(f"arguments are not valid JSON ({exc.msg} at char {exc.pos})") from exc
    if not isinstance(args, dict):
        raise ToolCallError("arguments must be a JSON object")
    if call.name == "finish":
        geometry = args.pop("geometry", None)
        parsed = v1.parse_call(ToolCall(call.id, "finish", json.dumps(args)), ("finish",))
        if geometry is not None:
            if not isinstance(geometry, str) or not geometry.strip():
                raise ToolCallError("argument 'geometry' must be a non-empty path")
            parsed["geometry"] = geometry.strip()
        return parsed
    if call.name == "record_constraints":
        if not isinstance(args.get("rows"), list) or not args["rows"]:
            raise ToolCallError("record_constraints needs a non-empty 'rows' list")
        return args
    if not isinstance(args.get("mappings", []), list) or not isinstance(args.get("dismiss_files", []), list):
        raise ToolCallError("map_obligations takes a 'mappings' list and an optional 'dismiss_files' list")
    return args


def parse_mcp_call(call: ToolCall, allowed: Sequence[str]) -> dict[str, Any]:
    """Schema check for mcp_describe and mcp_call; `arguments` arrives as JSON text and leaves as a dict."""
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
        if not isinstance(args.get(key), str) or not args[key].strip():
            raise ToolCallError(f"argument {key!r} must be a non-empty string")
    for key, value in args.items():
        if key != "arguments" and not isinstance(value, str):
            raise ToolCallError(f"argument {key!r} must be a string")
    if call.name == "mcp_call":
        raw = args.get("arguments", "")
        if isinstance(raw, dict):  # some models send the object itself; accept it
            parsed: Any = raw
        else:
            try:
                parsed = json.loads(raw) if str(raw).strip() else {}
            except json.JSONDecodeError as exc:
                raise ToolCallError(f"'arguments' is not valid JSON ({exc.msg}); pass a JSON object as text") from exc
        if not isinstance(parsed, dict):
            raise ToolCallError("'arguments' must be a JSON object")
        args["arguments"] = parsed
    return args


def mcp_result_text(result: dict[str, Any]) -> tuple[str, bool]:
    """(text, is_error) from an MCP tools/call result; non-text content is named, not dumped."""
    parts: list[str] = []
    for item in result.get("content") or []:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            parts.append(str(item.get("text", "")))
        elif kind == "resource":
            res = item.get("resource") or {}
            parts.append(str(res["text"]) if "text" in res
                         else f"[binary resource {res.get('uri', '')} ({res.get('mimeType', '')}) omitted]")
        elif kind == "resource_link":
            parts.append(f"[resource link {item.get('uri', '')} {item.get('name', '')}]".strip())
        else:
            parts.append(f"[{kind} content ({item.get('mimeType', '')}) omitted]")
    if not parts and result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], indent=1))
    return "\n".join(parts), bool(result.get("isError"))


# ---------------------------------------------------------------------------
# output compression and critic helpers
# ---------------------------------------------------------------------------


def collapse_repeats(text: str) -> str:
    """Strip ANSI codes and collapse runs of identical lines into one line plus a count."""
    out: list[str] = []
    prev: str | None = None
    run = 0
    for line in ANSI.sub("", text).splitlines():
        if line == prev:
            run += 1
            continue
        if run:
            out.append(f"[previous line repeated {run} more times]")
        out.append(line)
        prev, run = line, 0
    if run:
        out.append(f"[previous line repeated {run} more times]")
    return "\n".join(out)


def compress(text: str, limit: int, pointer: str | None) -> str:
    """Collapse repeats, then keep head, tail, tracebacks and numeric lines, with a restore pointer."""
    clean = collapse_repeats(text)
    if len(clean) <= limit:
        return clean
    out = v1.trim_output(clean, limit)
    return out + (f"\n[full output saved to {pointer}; page it with sed -n 'START,ENDp']" if pointer else "")


def rpc_reply(response: dict[str, Any], want_id: int) -> dict[str, Any]:
    """The JSON-RPC answer with `want_id` from a plain JSON or a server-sent-events reply."""
    status = int(response.get("status") or 0)
    if status >= 400:
        raise ValueError(f"HTTP {status}")
    body = response.get("body", b"")
    text = body.decode("utf-8", "replace") if isinstance(body, (bytes, bytearray)) else str(body)
    stripped = text.strip()
    candidates: list[Any] = []
    if stripped.startswith(("{", "[")):
        data = json.loads(stripped)
        candidates = data if isinstance(data, list) else [data]
    else:
        for line in text.splitlines():
            if line.startswith("data:"):
                try:
                    data = json.loads(line[5:].strip())
                except ValueError:
                    continue  # keep-alive or a partial event; the reply is on another line
                candidates += data if isinstance(data, list) else [data]
    for item in candidates:
        if isinstance(item, dict) and item.get("id") == want_id:
            return item
    raise ValueError(f"no JSON-RPC reply with id {want_id}")


def parse_tickets(text: str) -> list[dict[str, Any]]:
    """Tickets from the critic's JSON reply (code fences and prose around it tolerated)."""
    match = re.search(r"\{.*\}", text or "", re.S)
    if not match:
        return []
    try:
        tickets = json.loads(match.group(0)).get("tickets", [])
    except (ValueError, AttributeError):
        return []
    if not isinstance(tickets, list):
        return []
    return [t for t in tickets if isinstance(t, dict) and str(t.get("issue", "")).strip()]


def is_cited(ticket: dict[str, Any], ids: set[str], files: set[str]) -> bool:
    """A ticket counts only if it cites a ledger or obligation id, or a known file (full path or its tail)."""
    cites = ticket.get("cites") or []
    for raw in cites if isinstance(cites, list) else [cites]:
        cite = str(raw).strip().replace("\\", "/")
        if not cite:
            continue
        if cite in ids or cite in files:
            return True
        if len(cite) >= 4 and any(f.replace("\\", "/").endswith("/" + cite.lstrip("/")) for f in files):
            return True
    return False


# ---------------------------------------------------------------------------
# budget
# ---------------------------------------------------------------------------


class TrancheTracker(v0.CostTracker):
    """A base dollar tranche, plus a rescue tranche unlocked only while a deterministic gate is red."""

    def __init__(self, price: v0.Price | None, max_calls: int | None, max_tokens: int | None,
                 base_usd: float | None, rescue_usd: float, gate_red: Callable[[], bool]):
        super().__init__(price=price, max_calls=max_calls, max_tokens=max_tokens, max_usd=base_usd)
        self.rescue_usd = rescue_usd
        self.gate_red = gate_red
        self.rescue_used = False

    def over_budget(self) -> str | None:
        reason = super().over_budget()
        if reason and reason.startswith("cost budget") and not self.rescue_used and self.rescue_usd > 0 \
                and self.gate_red():
            self.rescue_used = True
            self.max_usd = (self.max_usd or 0.0) + self.rescue_usd
            return super().over_budget()
        return reason


def tranches(price: v0.Price | None, base_usd: float | None, rescue_usd: float,
             max_usd: float | None) -> tuple[float | None, float]:
    """(base, rescue) dollars. Without a price there is no dollar cap; HARNESS_MAX_USD caps base plus rescue."""
    if price is None:
        return max_usd, 0.0
    base = base_usd if base_usd is not None else max_usd
    if base is None:
        return None, 0.0
    if max_usd is None:
        return base, rescue_usd
    base = min(base, max_usd)
    return base, max(0.0, min(rescue_usd, max_usd - base))


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------

LEDGER_RULES = f"""Constraint ledger. It serves the deliverables, it does not replace them: write a working first \
version of every required file early, and until those files exist ledger calls are capped. Phase 0 swept the \
documents for obligation sentences (O-0001, ...). Record the requirements your design applies with \
record_constraints, many rows per call (id, family, binding: hard for safety, capacity, code limits and gates; \
source_span: file, page, line or cell and the quoted text; predicate, unit, deliverable_target, verifier_type, \
status once decided, evidence: value and limit with units). Map or dismiss ranked obligations with \
map_obligations (a superseded document at once). From 25% of the time a coverage audit holds finish until the top \
obligations are mapped and each family they name has a row. The harness keeps {STATE_DIR}/constraints.json; do \
not write it yourself.
Before accepting finish the harness runs deterministic gates on the ledger and the deliverables: every ledger \
row must land in a deliverable row that shows a verdict or the numbers; numeric rows need value and limit with \
units, and the status must match them; a hard row recorded as fail is a violation to fix; workbooks may hold no \
error cells and no formulas without cached values (write computed values, or recalculate the workbook); the same \
labelled quantity must agree within 0.5% across files and the summary; no placeholders and no hedging."""

GEOMETRY_RULES = f"""Geometry. If the deliverable places 3D elements that must not clash, export their boxes to \
{STATE_DIR}/geometry.json and pass that path to finish as `geometry`: {{"tolerance": mm, "joint_tolerance": mm, \
"elements": [{{"id", "service" (null for obstacles), "kind", "min": [x, y, z], "max": [x, y, z]}}], \
"connections": [[id, id], ...], "entries": {{service: [x, y, z]}}, "clearances": [{{"a": kind, "b": kind, \
"min": mm}}]}}. Every pair is clash-checked, including two segments of one service that meet at a joint: end \
them at the joint instead of overlapping them. Connections only shape the topology check (orphan branches, \
unreached entries). Run `python3 {GATES_TOOL} --geometry {STATE_DIR}/geometry.json` in your self-check; it \
exits 1 when any check fails."""

CRITIC_PROMPT = """You are an independent checking engineer. You cannot see how the work was done: only the \
workspace manifest, the ranked obligations, the constraint ledger, the deterministic gate report, the summary and \
extracts of the deliverables. Find requirements the ledger misses or gets wrong, deliverable values that \
contradict the ledger or each other, and gate findings the summary ignores. Reply with JSON only: {"tickets": \
[{"issue": "...", "cites": ["<ledger id, O-#### obligation id, or file path>"]}]}. Every ticket must cite at \
least one ledger id, obligation id or file; uncited tickets are discarded. Reply {"tickets": []} when nothing \
material is wrong."""

CRITIC_TICKETS = ("An independent reviewer raised these issues:\n{tickets}\nFix what is real, update the ledger, "
                  "re-run your self-check, then call finish again.")


@dataclass
class HarnessV2Config(v1.HarnessV1Config):
    max_gate_rounds: int = 5
    thrash_repeats: int = 3
    coverage_share: float = 0.25
    coverage_top_k: int = 40
    coverage_rounds: int = 2  # finish refusals the coverage hold may cost
    critic_cycles: int = 2
    critic_extract_chars: int = 4000
    critic_max_chars: int = 60_000
    sweep_timeout_sec: int = 300
    base_usd: float | None = 5.0  # dollars at the frozen competition prices
    rescue_usd: float = 2.5
    # The fixed reserves (wrap_up_sec 240, gate_cutoff_sec 900, final_reserve_sec 60) fit multi-hour tasks; on a
    # short task each is capped at this share of the task time (6-hour tasks keep the fixed values).
    wrap_up_share: float = 0.10
    gate_cutoff_share: float = 0.15
    final_reserve_share: float = 0.04
    min_reserve_sec: float = 30.0
    # Deliverable-first guard: after this many work-phase requests (or this share of max_calls, whichever is
    # first) with a required file still missing or unchanged from the task's starting copy, a directive.
    guard_calls: int = 12
    guard_share: float = 0.35
    guard_max_fires: int = 2
    ledger_calls_pending: int = 4  # ledger calls allowed while a required file is still pending
    survey_read_holds: int = 2  # survey plans refused while a file the instruction names is unread
    # Images for a vision model (HARNESS_VISION=1): read_file on a PNG/JPEG/GIF/WebP attaches it to the next
    # message. Off by default, so text-only runs and their requests are unchanged.
    vision: bool = False
    vision_max_images: int = 24  # per run
    vision_max_bytes: int = 3_000_000  # per image


def guard_threshold(config: HarnessV2Config) -> int:
    """Work-phase requests before the deliverable-first guard checks the required files."""
    at = config.guard_calls
    if config.max_calls:
        at = min(at, max(1, math.ceil(config.guard_share * config.max_calls)))
    return at


def anchor_contract(contract: v1.Contract, files: Sequence[str]) -> v1.Contract:
    """Re-anchor relative `output/...` deliverables the instruction left unrooted.

    With no "You are working in" line, extract_contract resolves `output/x` against the workdir. When the
    workspace has no such folder there but exactly one folder below it holds `output/x` (or an `output/`
    folder), that folder is the project root. Absolute paths and ambiguous cases are left alone.
    """
    base = contract.base_dir.rstrip("/")
    norm = [f.replace("\\", "/") for f in files]
    moved: dict[str, str] = {}
    for path in contract.required_paths:
        if not path.startswith(base + "/"):
            continue
        rel = path[len(base) + 1:]
        first = rel.split("/", 1)[0]
        if "/" not in rel or path in norm or any(f.startswith(f"{base}/{first}/") for f in norm):
            continue
        roots = {f[:-len(rel) - 1] for f in norm if f.endswith("/" + rel)} or \
                {f.split(f"/{first}/", 1)[0] for f in norm if f"/{first}/" in f}
        roots = {r for r in roots if r.startswith(base + "/")}
        if len(roots) == 1:
            moved[path] = f"{roots.pop()}/{rel}"
    if not moved:
        return contract
    return dataclasses.replace(contract, required_paths=tuple(sorted(moved.get(p, p) for p in contract.required_paths)))


NAMED_FILE_RE = re.compile(
    r"(?<![\w/.:-])((?:[\w.-]+/)*[\w-][\w.-]*\.(?:md|txt|pdf|json|csv|tsv|xlsx|xlsm|xls|docx|doc|yaml|yml|toml|ifc|"
    r"dxf|py|png|jpe?g|eml|html?|xml))(?![\w/-])", re.I)
MAX_MUST_READ = 6


def named_files(instruction: str, files: Sequence[str], base_dir: str, exclude: Sequence[str] = ()) -> list[str]:
    """Workspace files the instruction names (for example "read `task.md` there first"), at most MAX_MUST_READ.

    A name counts only when it resolves to one manifest file: the path under base_dir, else the one file whose
    path ends with it. Deliverables (`exclude`) and anything under an output/ folder are not inputs to read.
    """
    norm = [f.replace("\\", "/") for f in files]
    base = base_dir.rstrip("/")
    found: list[str] = []
    for name in NAMED_FILE_RE.findall(instruction):
        name = name.lstrip("./")
        direct = name if name.startswith("/") else f"{base}/{name}"
        hits = [direct] if direct in norm else [f for f in norm if f.endswith("/" + name)]
        if len(hits) != 1:
            continue
        path = hits[0]
        if path in exclude or "/output/" in path or path in found:
            continue
        found.append(path)
        if len(found) >= MAX_MUST_READ:
            break
    return found


SURVEY_READ_HOLD = ("Before the plan: the instruction names these files and you have not opened them yet:\n{paths}\n"
                    "Read them (read_file, or bash for PDFs and workbooks), then reply with your plan.")
SURVEY_TEMPLATES = ("\nAlso inspect the task's template and input files before you plan the deliverables:\n{paths}")


def pending_paths(paths: Sequence[str], hashes: Sequence[str | None], baseline: dict[str, str]) -> list[str]:
    """Required files that are missing, empty, or byte-identical to the task's starting copy."""
    return [p for p, digest in zip(paths, hashes) if digest is None or digest == baseline.get(p)]


HASH_SCRIPT = r'''
import hashlib, json, os, sys
out = []
for p in json.loads(sys.argv[1]):
    if os.path.isfile(p) and os.path.getsize(p) > 0:
        with open(p, "rb") as fh:
            out.append(hashlib.sha256(fh.read()).hexdigest()[:16])
    elif os.path.isdir(p) and os.listdir(p):
        out.append("dir")
    else:
        out.append(None)
print("PLE_HASHES " + json.dumps(out))
'''
BINARY_HINT = (".zip", ".xlsx", ".xlsm", ".docx", ".pptx", ".pdf", ".ifc", ".dxf", ".png")
DELIVERABLE_GUARD = ("Deliverable-first guard: after {calls} work requests these required files are still missing, "
                     "invalid or unchanged from the starting copy:\n{paths}\nStop analysis. A placeholder does not "
                     "count: the file must be a real one of its format, built from the task's documents. Your next tool calls must write a "
                     "working first version to exactly these paths{how}, then verify it (open it, or run it). Refine "
                     "only after that. Ledger tools are paused until these files exist.")
LEDGER_PAUSED = ("Ledger paused: write a working first version of {paths} first (ledger calls are capped until the "
                 "required files exist). Then send the remaining rows in one record_constraints call.")
LEDGER_NO_CHANGE = "no change: the ledger already holds exactly these rows. Move on to the deliverables."

# Valid-deliverable overwrite guard: write_file may not replace a deliverable that opens as its format with
# content that does not (or with a stub). The formats mirror v1.CHECK_SCRIPT.
GUARDED_EXT = (".xlsx", ".xlsm", ".docx", ".pptx", ".zip", ".pdf", ".py", ".json", ".dxf", ".ifc")
STUB_EXT = (".xlsx", ".xlsm", ".docx", ".pptx", ".zip", ".pdf", ".dxf", ".ifc")
STUB_BYTES = 64
OOXML_PART = {".xlsx": "xl/workbook.xml", ".xlsm": "xl/workbook.xml", ".docx": "word/document.xml",
              ".pptx": "ppt/presentation.xml"}
OVERWRITE_REFUSED = ("refused: {path} already holds a valid file ({existing}) and this write would replace it with "
                     "{problem}. The existing file was preserved. To change it, build the new version with a "
                     "python3 script run through bash (openpyxl, ezdxf, reportlab, zipfile) and check that it opens.")


def content_problem(path: str, data: bytes) -> str | None:
    """Why `data` would not open as a file of `path`'s guarded format (or is a stub); None when it would."""
    ext = posixpath.splitext(path)[1].lower()
    if ext not in GUARDED_EXT:
        return None
    if ext in STUB_EXT and len(data.strip()) < STUB_BYTES:
        return f"a {len(data)}-byte stub"
    try:
        if ext == ".zip" or ext in OOXML_PART:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                names = [i.filename for i in archive.infolist() if not i.is_dir()]
            if ext in OOXML_PART and OOXML_PART[ext] not in names:
                return f"a file that is not a valid Office file (no {OOXML_PART[ext]})"
            if not names:
                return "a zip with no files"
        elif ext == ".pdf" and not data.startswith(b"%PDF"):
            return "a file that does not start like a pdf"
        elif ext == ".json":
            json.loads(data.decode("utf-8"))
        elif ext == ".py":
            compile(data.decode("utf-8"), path, "exec")
        elif ext in (".dxf", ".ifc"):
            body = data.decode("utf-8", errors="replace")
            needles = ("SECTION", "EOF") if ext == ".dxf" else ("ISO-10303-21", "FILE_SCHEMA")
            missing = [n for n in needles if n not in body]
            if missing:
                return f"a {ext[1:].upper()} file without {', '.join(missing)}"
    except (zipfile.BadZipFile, ValueError, SyntaxError) as exc:  # JSON and Unicode decode errors are ValueErrors
        return f"content that does not open ({type(exc).__name__}: {exc})"[:240]
    return None


# Office documents for read_file: workbooks, Word files, PDFs and drawings come back as readable text (sheets
# with their header and first rows, paragraphs and tables, extracted text, layers and entities), not as a
# pointer to extract them with bash, which weaker models do not follow up.
RENDERED_EXT = (".xlsx", ".xlsm", ".docx", ".pdf", ".dxf")
RENDER_ROWS = 25  # rows shown per sheet
RENDER_CELL_CHARS = 60
RENDER_TEXTS = 40  # DXF text entities listed
RENDER_SHAPES = 30  # DXF geometry entities listed with coordinates


def _cell_text(value: str) -> str:
    value = " ".join(value.split())
    return value if len(value) <= RENDER_CELL_CHARS else value[:RENDER_CELL_CHARS - 3] + "..."


def render_xlsx(data: bytes) -> str:
    sheets = pg.read_xlsx(data)
    out = [f"workbook with {len(sheets)} sheet(s): {', '.join(repr(s) for s in sheets)}"]
    for sheet, cells in sheets.items():
        grid: dict[int, dict[int, str]] = {}
        for c in cells:
            text = (c.value or "").strip()
            if c.formula:
                text = f"={c.formula}" + (f" -> {text}" if text else " (not calculated)")
            if text:
                col, row = pg._col_row(c.ref)
                grid.setdefault(row, {})[col] = _cell_text(text)
        rows = sorted(grid)
        width = max((max(r) for r in grid.values()), default=0)
        out.append(f"\n## sheet {sheet!r}: " + (f"{len(rows)} non-empty rows, {width} columns, first row is "
                                                f"row {rows[0]}" if rows else "empty"))
        for r in rows[:RENDER_ROWS]:
            out.append(f"row {r}: " + " | ".join(grid[r].get(c, "") for c in range(1, width + 1)))
        if len(rows) > RENDER_ROWS:
            out.append(f"[{len(rows) - RENDER_ROWS} more rows: read them with python3 and openpyxl]")
    return "\n".join(out)


def render_docx(data: bytes) -> str:
    """Paragraphs and tables in document order (tables as | separated rows)."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        body = z.read("word/document.xml").decode("utf-8", "replace")
    out = []
    for block in re.finditer(r"<w:tbl\b.*?</w:tbl>|<w:p\b.*?</w:p>", body, re.S):
        xml = block.group(0)
        if xml.startswith("<w:tbl"):
            for row in re.findall(r"<w:tr\b.*?</w:tr>", xml, re.S):
                cells = [" ".join(pg._xml_text(p) for p in re.findall(r"<w:p\b.*?</w:p>", cell, re.S)).strip()
                         for cell in re.findall(r"<w:tc\b.*?</w:tc>", row, re.S)]
                out.append("| " + " | ".join(_cell_text(c) for c in cells) + " |")
        else:
            text = pg._xml_text(xml).strip()
            if text:
                out.append(text)
    return f"Word document, {len(out)} paragraph(s) and table row(s):\n" + "\n".join(out)


def render_pdf(data: bytes) -> str:
    text = pg.read_pdf_text(data)
    if not text.strip():
        return ("PDF with no extractable text (scanned, image-only or an unsupported encoding): try "
                "pdftotext -layout FILE - through bash")
    return "PDF text (extracted, layout not kept):\n" + text


def dxf_summary(data: bytes) -> dict[str, Any]:
    """Layers (declared and used), entity counts by type and layer, text strings, the first shapes with their
    coordinates, units and extents."""
    lines = data.decode("utf-8", "replace").splitlines()
    pairs = [(c.strip(), v.strip()) for c, v in zip(lines[0::2], lines[1::2])]
    section, table, entity = "", "", ""
    declared: list[str] = []
    types: dict[str, int] = {}
    by_layer: dict[str, int] = {}
    texts: list[str] = []
    shapes: list[dict[str, Any]] = []
    header: dict[str, list[str]] = {}
    var = ""
    x = ""
    expect_section = False
    for code, value in pairs:
        if code == "0" and value == "SECTION":
            expect_section = True
            continue
        if expect_section and code == "2":
            section, expect_section = value, False
            continue
        if code == "0" and value == "ENDSEC":
            section = entity = ""
            continue
        if section == "HEADER":
            if code == "9":
                var = value
            elif var in ("$INSUNITS", "$EXTMIN", "$EXTMAX") and code in ("10", "20", "70"):
                header.setdefault(var, []).append(value)
        elif section == "TABLES":
            if code == "0":
                table = value
            elif table == "LAYER" and code == "2" and value not in declared:
                declared.append(value)
        elif section == "ENTITIES":
            if code == "0":
                entity = value
                types[value] = types.get(value, 0) + 1
                if value not in ("TEXT", "MTEXT", "ATTRIB", "SEQEND", "VERTEX") and len(shapes) < RENDER_SHAPES:
                    shapes.append({"type": value, "layer": "", "points": []})
            elif code == "8" and entity:
                by_layer[value] = by_layer.get(value, 0) + 1
                if shapes and shapes[-1]["type"] == entity and not shapes[-1]["layer"]:
                    shapes[-1]["layer"] = value
            elif code in ("1", "3") and entity in ("TEXT", "MTEXT", "ATTRIB") and len(texts) < RENDER_TEXTS:
                texts.append(re.sub(r"\\[A-Za-z][^;]*;|[{}]", "", value))
            elif code in ("10", "11"):
                x = value
            elif code in ("20", "21") and x and shapes and shapes[-1]["type"] == entity:
                shapes[-1]["points"].append((x, value))
                x = ""
    return {"declared_layers": declared, "entity_types": types, "entities_by_layer": by_layer, "texts": texts,
            "shapes": shapes, "header": header}


def _num(value: str) -> str:
    try:
        return f"{float(value):g}"
    except ValueError:
        return value


INSUNITS = {"0": "unitless", "1": "inches", "2": "feet", "4": "millimeters", "5": "centimeters", "6": "meters"}


def render_dxf(data: bytes) -> str:
    s = dxf_summary(data)
    total = sum(s["entity_types"].values())
    units = INSUNITS.get((s["header"].get("$INSUNITS") or [""])[0], "not set")
    corners = [s["header"][k][:2] for k in ("$EXTMIN", "$EXTMAX") if len(s["header"].get(k, [])) >= 2]
    unset = any(abs(float(v)) >= 1e19 for c in corners for v in c if re.fullmatch(r"[-+0-9.eE]+", v))
    extents = "" if unset or len(corners) < 2 else " to ".join(f"({_num(c[0])}, {_num(c[1])})" for c in corners)
    out = [f"DXF drawing: {total} entities, units {units}" + (f", extents {extents}" if extents else "")]
    out.append("layers declared: " + (", ".join(s["declared_layers"]) or "none"))
    if s["entity_types"]:
        out.append("entities by type: " + ", ".join(f"{k} {v}" for k, v in sorted(s["entity_types"].items())))
        out.append("entities by layer: " + ", ".join(f"{k} {v}" for k, v in sorted(s["entities_by_layer"].items())))
    if s["texts"]:
        out.append("text entities: " + " | ".join(_cell_text(t) for t in s["texts"]))
    for shape in s["shapes"]:
        pts = " ".join(f"({_num(px)}, {_num(py)})" for px, py in shape["points"][:8])
        more = f" +{len(shape['points']) - 8} points" if len(shape["points"]) > 8 else ""
        out.append(f"{shape['type']} on {shape['layer'] or '?'}: {pts}{more}")
    out.append("(summary; the raw group codes are plain text: head -n 200 FILE through bash, or ezdxf in python3)")
    return "\n".join(out)


RENDERERS: dict[str, Callable[[bytes], str]] = {".xlsx": render_xlsx, ".xlsm": render_xlsx, ".docx": render_docx,
                                                ".pdf": render_pdf, ".dxf": render_dxf}


def render_document(path: str, data: bytes) -> str | None:
    """Readable text for a workbook, Word file, PDF or DXF; None for other files or ones that do not parse."""
    renderer = RENDERERS.get(posixpath.splitext(path)[1].lower())
    if renderer is None:
        return None
    try:
        return f"{path} ({len(data)} bytes), rendered as text:\n{renderer(data)}"
    except (zipfile.BadZipFile, KeyError, ValueError, UnicodeDecodeError):
        return None


# Images for vision models (opt-in, HARNESS_VISION): image files read with read_file go to the model as image parts.
IMAGE_MAGIC = ((b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"), (b"GIF87a", "image/gif"),
               (b"GIF89a", "image/gif"))
IMAGE_MESSAGE = ("Images you opened with read_file: {paths}. Read dimensions, labels, tags and counts from them; state "
                 "what you could not read rather than guessing.")
PLAN_CARRY_CHARS = 6000  # survey plan kept through compaction
SELF_CHECK_CARRY_CHARS = 1500
IMAGE_DROPPED = " [images removed from the context to save space; read_file the file again to see it]"


def image_mime(data: bytes) -> str | None:
    """MIME type of a PNG, JPEG, GIF or WebP file from its first bytes; None for anything else."""
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return next((mime for magic, mime in IMAGE_MAGIC if data.startswith(magic)), None)


# Zips: a clean packer the model can call through bash, also used at wrap-up, and a corrupt-zip cleaner.
ZIP_TOOL = f"{v1.TOOLS_DIR}/ple_zip.py"
PACK_DIRS = ("output", "outputs", "deliverables")
CHECK_MAIN = 'print("PLE_CHECK " + json.dumps([check(p) for p in json.loads(sys.argv[1])]))'
if CHECK_MAIN not in v1.CHECK_SCRIPT:  # pragma: no cover - guards the shared format checks below
    raise RuntimeError("harness_v1.CHECK_SCRIPT changed: update CHECK_MAIN")
CHECKS_SRC = v1.CHECK_SCRIPT.replace(CHECK_MAIN, "").strip()
PACK_SRC = CHECKS_SRC + "\n" + r'''
import tempfile
PACK_DIRS = ''' + repr(PACK_DIRS) + r'''
TOOLS_DIR = ''' + repr(v1.TOOLS_DIR) + r'''

def _gates():
    """ple_gates from this script's folder or the tools folder; None when it is not installed."""
    here = os.path.dirname(os.path.abspath(sys.argv[0])) if sys.argv[0] not in ("-", "-c", "") else None
    for folder in (here, TOOLS_DIR):
        if folder and os.path.isfile(os.path.join(folder, "ple_gates.py")):
            sys.path.insert(0, folder)
            try:
                import ple_gates
            except Exception as exc:  # noqa: BLE001 - a broken checker must not stop packing
                print("ple_gates not loaded: %s" % exc, file=sys.stderr)
                return None
            return ple_gates
    return None

def content_tickets(included, folder):
    """FAIL tickets of the content gate for the files to pack (empty sheets, stubs); None when unavailable."""
    g = _gates()
    if g is None:
        return None
    arts = []
    for arc, p in included:
        if p.lower().endswith(g.DOC_EXT):
            with open(p, "rb") as fh:
                arts.append(g.Artifact(arc, fh.read()))
    report = g.Report()
    g.check_content(arts, report, g.load_artifacts(g.find_templates([folder])))
    return [f.ticket() for f in report.findings if f.severity == g.FAIL]

def pack(target, files, force=False):
    """Zip the format-valid files (given, or the target's output folder) into target, written atomically.
    Files that open but hold no content (empty schedule sheets, stubs) block the zip unless force is set."""
    target = os.path.abspath(target)
    folder = os.path.dirname(target)
    picked = {}
    if files:
        for p in files:
            picked.setdefault(os.path.basename(p), os.path.abspath(p))
    elif os.path.basename(folder) in PACK_DIRS:
        for root, dirs, names in os.walk(folder):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(names):
                p = os.path.join(root, name)
                if not name.startswith(".") and not name.endswith((".zip", ".part")) and os.path.abspath(p) != target:
                    picked[os.path.relpath(p, folder)] = p
    else:
        return {"zip": target, "error": "the zip is not in an output folder: pass the files to include after it"}
    included, skipped = [], []
    for arc, p in sorted(picked.items()):
        r = check(p)
        if r["ok"]:
            included.append((arc, p))
        else:
            skipped.append({"file": arc, "detail": r["detail"]})
    if not included:
        return {"zip": target, "error": "no format-valid file to include", "skipped": skipped}
    tickets = content_tickets(included, folder)
    if tickets and not force:
        return {"zip": target, "error": "content gate: %d problem(s), the zip was not written" % len(tickets),
                "content": tickets[:20], "skipped": skipped,
                "hint": "fill these files and run this again; --force packs them anyway (empty parts score 0)"}
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=".part")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for arc, p in included:
                z.write(p, arc)
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    result = {"zip": target, "included": [a for a, _ in included], "skipped": skipped, "check": check(target)["detail"]}
    if tickets:
        result["content_warnings"] = tickets[:20]
    return result

FORCE = "--force" in sys.argv[1:]
ARGS = [a for a in sys.argv[1:] if not a.startswith("-")]  # unknown options such as --zip are ignored
if not ARGS:
    print("usage: python3 ple_zip.py ZIP [FILE ...] [--force]  (no FILE: the format-valid files in the zip's "
          "output folder; empty or stub files block the zip unless --force)")
    sys.exit(2)
result = pack(ARGS[0], ARGS[1:], FORCE)
print("PLE_ZIP " + json.dumps(result))
sys.exit(1 if result.get("error") else 0)
'''
CLEAN_ZIPS_SRC = CHECKS_SRC + "\n" + r'''

removed = []
for p in json.loads(sys.argv[1]):
    r = check(p)
    gone = not r["ok"] and os.path.isfile(p)
    if gone:
        os.remove(p)
    removed.append(gone)
print("PLE_CLEAN " + json.dumps(removed))
'''
ZIP_COMMAND_RE = re.compile(r"(?:^|[\s;&|(`])zip\s|zipfile|make_archive")
ZIP_CLEARED = ("[harness] removed {paths} before your command: it was not a valid zip (a placeholder or a broken "
               "earlier attempt). Build it with `python3 {tool} <zip path>`.")
ZIP_HINT = ("\n[harness] The zip step failed. `python3 {tool} <zip path>` builds the zip from the format-valid files "
            "in its output folder (or from the files listed after the zip path) and reports what it skipped.")
MAX_ZIP_HINTS = 2

# Shell-overwrite guard: before a command that may touch deliverables, the installed ple_gates.py backs up the
# populated ones; afterwards it puts back any the command emptied or broke (the same shrink a second time is kept).
GUARD_DIR = f"{STATE_DIR}/guard"
GUARD_SRC = "import sys\nsys.path.insert(0, sys.argv[1])\nimport ple_gates\nsys.exit(ple_gates.main(sys.argv[2:]))"
SCRIPT_RUN_RE = re.compile(r"\bpython3?\s+(?!-c\b|-m\b|-\s)\S+\.py\b")
SHELL_RESTORED = ("[harness] restored {file}: this command replaced its {before} with {after}. The populated version "
                  "is back. Edit it in place (for a workbook: openpyxl.load_workbook, change or add rows, save) instead "
                  "of recreating it. If the smaller file is really intended, run the same command again and it stays.")
SHELL_KEPT = "[harness] kept the new {file} ({after}, was {before}): the same shrink came twice."
MAX_NOTE_CHUNKS = 5
NOTE_CHUNK_CHARS = 1900  # under v0's 2000-character log line


def note_chunks(notes: Sequence[str]) -> list[str]:
    """Notes deduplicated (with counts) and joined into a few log-sized chunks."""
    counts: dict[str, int] = {}
    for n in notes:
        counts[n] = counts.get(n, 0) + 1
    items = [n if k == 1 else f"{n} (x{k})" for n, k in counts.items()]
    chunks: list[str] = []
    for item in items:
        if chunks and len(chunks[-1]) + 3 + len(item) <= NOTE_CHUNK_CHARS:
            chunks[-1] += " | " + item
        else:
            chunks.append(item[:NOTE_CHUNK_CHARS])
    return chunks[:MAX_NOTE_CHUNKS]


# Templates and inputs: a one-time reminder when the model writes deliverables before opening any of them.
TEMPLATE_DIRS = ("templates", "template", "inputs", "input")
MAX_TEMPLATES = 8
TEMPLATE_REMINDER = ("\n[harness] You are writing deliverables but have not opened any of the task's template or "
                     "input files yet:\n{paths}\nInspect them first (read_file for text; python3 with openpyxl through "
                     "bash for workbooks) and build each deliverable from its template's sheets and columns instead "
                     "of inventing a layout.")


def template_files(files: Sequence[str], base_dir: str, exclude: Sequence[str] = ()) -> list[str]:
    """Workspace files under a templates/ or inputs/ folder at the project root, at most MAX_TEMPLATES."""
    base = base_dir.rstrip("/") + "/"
    found = []
    for f in (x.replace("\\", "/") for x in files):
        parts = f[len(base):].split("/") if f.startswith(base) else []
        if len(parts) > 1 and parts[0].lower() in TEMPLATE_DIRS and f not in exclude and f not in found:
            found.append(f)
            if len(found) >= MAX_TEMPLATES:
                break
    return found


def scaled_reserves(config: HarnessV2Config, total_sec: float | None) -> HarnessV2Config:
    """Copy of `config` whose time reserves are capped at a share of the task time (unchanged when untimed)."""
    if not total_sec:
        return config
    return dataclasses.replace(
        config,
        wrap_up_sec=min(config.wrap_up_sec, max(config.min_reserve_sec, config.wrap_up_share * total_sec)),
        gate_cutoff_sec=min(config.gate_cutoff_sec, config.gate_cutoff_share * total_sec),
        final_reserve_sec=min(config.final_reserve_sec,
                              max(config.min_reserve_sec / 2, config.final_reserve_share * total_sec)),
    )


class HarnessV2(v1.HarnessV1):
    tool_schemas = TOOLS

    def __init__(self, session: Any, complete: Callable[[dict[str, Any]], Awaitable[ModelReply]],
                 config: HarnessV2Config, **kwargs: Any):
        total = (session.task.get("limits") or {}).get("agent_timeout_sec")
        config = scaled_reserves(config, float(total) if total else None)
        super().__init__(session, complete, config, **kwargs)
        self.config: HarnessV2Config = config
        self.ledger = pc.Ledger()
        self.manifest: dict[str, Any] = {"files": [], "mcp": []}
        self.swept = False  # the phase-0 sweep wrote a manifest
        self.obligations: list[dict[str, Any]] = []
        self.coverage_checked = False  # the share checkpoint has run its audit
        self.coverage_hold = False
        self.coverage_done = False  # passed, or released by the round limit or the deadline
        self.coverage_passed = False
        self.coverage_rounds_used = 0
        self.last_gate: pg.Report | None = None
        self.gate_fps: list[str] = []
        self.thrash_tripped = False
        self.once_ticketed: set[str] = set()
        self.read_hashes: dict[tuple[str, int, int], str] = {}
        self.compactions = 0
        self.mcp_servers: dict[str, dict[str, Any]] = {}  # name -> url, headers, next_id, tools
        self.critic_tickets: list[list[dict[str, Any]]] = []
        self.last_finish_args: dict[str, Any] = {}
        self.baseline: dict[str, str] = {}  # required path -> sha256[:16] of the task's starting copy
        self.work_calls = 0
        self.guard_fired = 0
        self.deliverables_done = False  # every required file opens and differs from its start (checked, then latched)
        self.pending_reasons: dict[str, str] = {}
        self.must_read: list[str] = []  # files the instruction names; the survey plan waits until they are read
        self.opened: set[str] = set()
        self.survey_holds = 0
        self.templates: list[str] = []  # template and input files; a reminder if deliverables come before them
        self.template_reminded = False
        self.overwrites_refused = 0
        self.zips_cleared = 0
        self.zip_hints = 0
        self.zips_packed: list[str] = []
        self.wrap_up_content_warnings = 0
        self.shell_restored = 0
        self.shell_kept = 0
        self.shrink_keys: set[str] = set()  # shrinks the guard put back once; the same shrink again is kept
        self.model_zip_packs = 0
        self.model_zip_blocks = 0
        self.model_checklists = 0
        self.model_checklists_red = 0
        self.telemetry_logged = False
        self.survey_plan = ""  # restated by the compaction brief
        self.pending_images: list[tuple[str, str]] = []  # (path, data URL) for the next attachment message
        self.images_sent = 0
        self.ledger_calls = 0
        self.ledger_paused = 0
        self.ledger_noops = 0
        base, rescue = tranches(config.price, config.base_usd, config.rescue_usd, config.max_usd)
        self.tracker = TrancheTracker(config.price, config.max_calls, config.max_tokens, base, rescue,
                                      lambda: bool(self.last_gate and self.last_gate.red))
        if config.price is None and config.base_usd is not None:
            self.notes.append("budget tranches inactive: no price (set HARNESS_PRICE_IN, HARNESS_PRICE_OUT, "
                              "HARNESS_PRICE_CACHED)")

    # -- model calls -----------------------------------------------------------

    def _request(self, messages: list[dict[str, Any]], tools: tuple[str, ...], phase: str) -> dict[str, Any]:
        request: dict[str, Any] = {
            "model": self.config.model,
            "messages": v0.mark_cache(self.config.model, messages),
            "reasoning_effort": self._effort,
            "max_completion_tokens": self.config.max_output_tokens,
        }
        if self.config.reasoning_effort == "off":
            del request["reasoning_effort"]
        if tools:
            request["tools"] = [TOOLS[name] for name in tools]
            request["tool_choice"] = "none" if phase == "wrap_up" else "auto"
        clean, notes = v0.sanitize_request(self.config.model, request)
        self.notes.extend(notes)
        if self.config.reasoning_effort == "none":  # an explicit operator setting, after the per-model mapping
            clean["reasoning_effort"] = "none"
        return clean

    async def _ask(self, messages: list[dict[str, Any]], tools: tuple[str, ...], phase: str) -> ModelReply:
        """v0's call without in-place trimming, so the cached prompt prefix survives; compaction instead."""
        if v0.context_chars(messages) > self.config.max_context_chars:
            await self.compact(messages)
        if phase == "work":
            self.work_calls += 1
        reply = await v0.call_with_retries(self.complete, self._request(messages, tools, phase), self.deadline,
                                           self.sleep, on_overflow=v0.trim_tool_results, rng=self.rng,
                                           log=self.notes.append)
        self.tracker.record(reply.usage)
        await self.session.usage(self.config.model, reply.usage.input_tokens, reply.usage.output_tokens,
                                 reply.usage.cache_read_tokens)
        return reply

    # -- state brief and compaction ---------------------------------------------

    def state_brief(self, last_step: str = "", carry_plan: bool = False) -> str:
        """Deterministic summary that stands in for a long history (phase boundary or compaction).

        `carry_plan` (compaction): the survey plan, required files, templates and last self-check only lived in
        the history being replaced, so they are restated; the phase-boundary brief sits next to the plan already.
        """
        current = self.ledger.current()
        by_status: dict[str, int] = {}
        for row in current:
            by_status[row["status"]] = by_status.get(row["status"], 0) + 1
        statuses = ", ".join(f"{k} {v}" for k, v in sorted(by_status.items())) or "none yet"
        lines = ["# STATE_BRIEF", "",
                 f"Workspace: {len(self.manifest.get('files', []))} files, {len(self.obligations)} ranked obligations, "
                 f"{len(self.ledger.obligation_map)} mapped or dismissed.",
                 f"Ledger ({STATE_DIR}/constraints.json): {len(current)} constraints ({statuses}).",
                 f"Files written: {', '.join(self.written) or 'none'}."]
        if self.has_summary:
            lines.append(f"Latest summary: {self.summary[:1500]}")
        if self.last_gate is not None:
            lines.append(f"Last gate report: {'red' if self.last_gate.red else 'green'}")
            lines += [f"- {f.ticket()}" for f in self.last_gate.findings[:15]]
        if carry_plan:
            if self.contract.required_paths:
                lines.append(f"Required deliverables: {', '.join(self.contract.required_paths)}.")
            if self.templates:
                lines.append(f"Template and input files: {', '.join(self.templates)}.")
            if self.survey_plan:
                lines += ["", f"Your survey and plan (from before compaction):\n{self.survey_plan[:PLAN_CARRY_CHARS]}"]
            if self.last_self_check:
                lines += ["", f"Last self-check:\n{self.last_self_check[:SELF_CHECK_CARRY_CHARS]}"]
        if last_step:
            lines += ["", last_step]
        return "\n".join(lines)

    @staticmethod
    def _last_step(messages: list[dict[str, Any]]) -> str:
        parts: list[str] = []
        for m in reversed(messages):
            if m.get("role") == "assistant":
                calls = ", ".join(c["function"]["name"] for c in m.get("tool_calls") or [])
                parts.append(f"Your last message: {str(m.get('content') or '')[:1200]}"
                             + (f" [tools called: {calls}]" if calls else ""))
                break
        for m in reversed(messages):
            if m.get("role") == "tool":
                parts.append(f"Its last tool result: {str(m.get('content') or '')[:1500]}")
                break
        return "\n".join(parts)

    async def write_brief(self, brief: str) -> None:
        try:
            await self.session.write_file(f"{STATE_DIR}/STATE_BRIEF.md", brief.encode("utf-8"))
        except self.task_errors as exc:
            self.notes.append(f"brief not saved: {exc}")

    async def compact(self, messages: list[dict[str, Any]]) -> None:
        """Replace the history with [system, task + STATE_BRIEF (+ the pending user message)]."""
        pending = messages[-1].get("content") if messages[-1].get("role") == "user" and len(messages) > 2 else None
        brief = self.state_brief(self._last_step(messages), carry_plan=True)
        self.compactions += 1
        self.read_hashes.clear()  # earlier reads are no longer in the context
        await self.write_brief(brief)
        text = self._task_message(f"The conversation was compacted to save context. Current state:\n{brief}")
        if isinstance(pending, str) and pending:
            text += f"\n\n{pending}"
        messages[:] = [messages[0], {"role": "user", "content": text}]

    # -- phase 0 ---------------------------------------------------------------

    async def install_tools(self) -> None:
        await super().install_tools()
        for path, source in ((GATES_TOOL, GATES_SRC), (SWEEP_TOOL, SWEEP_SRC), (ZIP_TOOL, PACK_SRC + "\n")):
            try:
                await self.session.write_file(path, source.encode("utf-8"))
            except self.task_errors as exc:
                self.notes.append(f"tool install failed: {exc}")

    async def phase0(self) -> None:
        """Workspace sweep in the container (zero tokens), then the MCP tool catalog."""
        roots = sorted({self.contract.base_dir, self.workdir})
        try:
            result = await self._exec(v1.build_python_command(SWEEP_SRC, [STATE_DIR, *roots]),
                                      self.config.sweep_timeout_sec)
            if any(ln.startswith("PLE_SWEEP ") for ln in result.get("output", "").splitlines()):
                manifest = await self.session.read_file(f"{STATE_DIR}/WORKSPACE_MANIFEST.json")
                self.manifest = json.loads(manifest.decode("utf-8"))
                self.swept = True
                obligations = await self.session.read_file(f"{STATE_DIR}/obligations.json")
                self.obligations = json.loads(obligations.decode("utf-8"))
            else:
                self.notes.append("phase 0 sweep printed no summary: " + result.get("output", "")[-300:])
        except (*self.task_errors, ValueError) as exc:
            self.notes.append(f"phase 0 sweep failed: {exc}")
        files = self.manifest.get("files", [])
        anchored = anchor_contract(self.contract, [str(f.get("path", "")) for f in files])
        if anchored != self.contract:
            self.notes.append(f"deliverables re-anchored: {', '.join(anchored.required_paths)}")
            self.contract = anchored
        self.baseline = {str(f["path"]): str(f["sha256"]) for f in files
                         if f.get("path") in self.contract.required_paths and f.get("sha256")}
        self.must_read = named_files(self.instruction, [str(f.get("path", "")) for f in files],
                                     self.contract.base_dir, self.contract.required_paths)
        self.templates = template_files([str(f.get("path", "")) for f in files], self.contract.base_dir,
                                        self.contract.required_paths)
        try:  # lets the model run ple_gates.py with no arguments
            await self.session.write_file(pg.DELIVERABLES_FILE, json.dumps(
                {"required": list(self.contract.required_paths), "templates": self.templates}).encode("utf-8"))
        except self.task_errors as exc:
            self.notes.append(f"deliverables list not saved: {exc}")
        self.manifest["mcp"] = await self.mcp_catalog()
        if self.manifest["mcp"]:
            try:
                await self.session.write_file(f"{STATE_DIR}/WORKSPACE_MANIFEST.json",
                                              json.dumps(self.manifest, indent=1).encode("utf-8"))
            except self.task_errors as exc:
                self.notes.append(f"manifest not updated with the MCP catalog: {exc}")

    async def mcp_catalog(self) -> list[dict[str, Any]]:
        """Tool names and descriptions of each task MCP server; best effort, never raises."""
        servers = self.session.task.get("mcp_servers") or []
        if not servers or not hasattr(self.session, "http"):
            return []
        catalog: list[dict[str, Any]] = []
        for server in servers:
            try:
                catalog += await self._mcp_tools(server)
            except (*self.task_errors, ValueError, KeyError, TypeError, AttributeError) as exc:
                self.notes.append(f"MCP catalog for {server.get('name')} failed: {type(exc).__name__}: {exc}")
        return catalog

    async def _mcp_connect(self, state: dict[str, Any]) -> None:
        """initialize + notifications/initialized; keeps the session id and protocol version in `state`."""
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        state["headers"] = headers
        init = await self.session.http(state["url"], "POST", headers, self._rpc_body(state, "initialize", {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "ple-harness", "version": "2"}}))
        answer = rpc_reply(init, state["next_id"] - 1)
        received = {k.lower(): v for k, v in (init.get("headers") or {}).items()}
        if received.get("mcp-session-id"):
            headers["Mcp-Session-Id"] = received["mcp-session-id"]
        version = (answer.get("result") or {}).get("protocolVersion")
        if version:
            headers["MCP-Protocol-Version"] = str(version)
        await self.session.http(state["url"], "POST", headers,
                                json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}).encode("utf-8"))

    @staticmethod
    def _rpc_body(state: dict[str, Any], method: str, params: dict[str, Any]) -> bytes:
        rid = state["next_id"]
        state["next_id"] = rid + 1
        return json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}).encode("utf-8")

    async def _mcp_rpc(self, state: dict[str, Any], method: str, params: dict[str, Any]) -> dict[str, Any]:
        """One JSON-RPC request on an open session; reconnects once if the server dropped the session (404)."""
        for attempt in (1, 2):
            body = self._rpc_body(state, method, params)
            response = await self.session.http(state["url"], "POST", state["headers"], body)
            if int(response.get("status") or 0) == 404 and attempt == 1:
                await self._mcp_connect(state)
                continue
            reply = rpc_reply(response, state["next_id"] - 1)
            if reply.get("error"):
                error = reply["error"]
                raise ValueError(f"MCP error {error.get('code')}: {str(error.get('message'))[:300]}")
            return reply.get("result") or {}
        raise ValueError("MCP session could not be re-established")

    async def _mcp_tools(self, server: dict[str, Any]) -> list[dict[str, Any]]:
        name = str(server.get("name") or server["url"])
        state: dict[str, Any] = {"name": name, "url": server["url"], "next_id": 1, "tools": {}}
        await self._mcp_connect(state)
        tools: list[dict[str, Any]] = []
        cursor = None
        for _ in range(20):  # tools/list pages
            result = await self._mcp_rpc(state, "tools/list", {"cursor": cursor} if cursor else {})
            for t in result.get("tools", []):
                if isinstance(t, dict) and t.get("name"):
                    state["tools"][str(t["name"])] = {"description": str(t.get("description", "")),
                                                      "inputSchema": t.get("inputSchema") or {}}
                    tools.append({"server": name, "tool": t.get("name"),
                                  "description": " ".join(str(t.get("description", "")).split())[:200]})
            cursor = result.get("nextCursor")
            if not cursor:
                break
        self.mcp_servers[name] = state
        return tools

    def _mcp_find(self, tool: str, server: str | None) -> tuple[dict[str, Any] | None, str]:
        hits = [s for s in self.mcp_servers.values() if tool in s["tools"] and (not server or s["name"] == server)]
        if len(hits) == 1:
            return hits[0], ""
        if not hits:
            return None, f"no MCP tool named {tool!r}" + (f" on server {server!r}" if server else "") + \
                "; use mcp_describe with a word from its name to find it"
        return None, f"{tool!r} exists on servers {', '.join(s['name'] for s in hits)}; pass server"

    def _mcp_describe(self, args: dict[str, Any]) -> str:
        name, server = args["name"].strip(), args.get("server")
        state, _ = self._mcp_find(name, server)
        if state is not None:
            spec = state["tools"][name]
            schema = json.dumps(spec["inputSchema"], indent=1)
            return (f"{state['name']}.{name}: {spec['description'][:1500]}\narguments schema:\n{schema[:4000]}"
                    + ("\n[schema truncated]" if len(schema) > 4000 else ""))
        word = name.lower()
        matches = [f"{s['name']}.{t}: {' '.join(d['description'].split())[:100]}"
                   for s in self.mcp_servers.values() if not server or s["name"] == server
                   for t, d in s["tools"].items() if word in t.lower() or word in d["description"].lower()]
        total = sum(len(s["tools"]) for s in self.mcp_servers.values())
        if not matches:
            return f"no MCP tool matches {name!r} ({total} tools on {', '.join(self.mcp_servers) or 'no servers'})"
        return f"{len(matches)} of {total} MCP tools match {name!r}:\n" + "\n".join(matches[:50]) + \
            ("\n..." if len(matches) > 50 else "")

    async def _mcp_tool(self, call: ToolCall, allowed: tuple[str, ...]) -> str:
        try:
            args = parse_call(call, allowed)
        except ToolCallError as exc:
            self.rejected_calls += 1
            return f"error: {exc}"
        if call.name == "mcp_describe":
            return self._mcp_describe(args)
        state, problem = self._mcp_find(args["tool"].strip(), args.get("server"))
        if state is None:
            return f"error: {problem}"
        try:
            result = await self._mcp_rpc(state, "tools/call", {"name": args["tool"].strip(),
                                                              "arguments": args["arguments"]})
        except (*self.task_errors, ValueError, KeyError, TypeError) as exc:
            return f"error: MCP call failed: {type(exc).__name__}: {exc}"
        text, is_error = mcp_result_text(result)
        head = "MCP tool reported an error:\n" if is_error else ""
        if args.get("save_to"):
            path = v1.resolve_path(args["save_to"], self.workdir)
            try:
                await self.session.write_file(path, text.encode("utf-8"))
            except self.task_errors as exc:
                return f"{head}error: result not saved to {path}: {exc}\n" + text[:1500]
            return f"{head}saved {len(text)} characters to {path}; start:\n" + text[:1500]
        return head + await self._compressed(text)

    def phase0_text(self, limit: int = 30) -> str:
        files = self.manifest.get("files", [])
        lines = [f"Phase 0 workspace sweep: {len(files)} files, {len(self.obligations)} ranked obligation "
                 f"candidates. Manifest: {STATE_DIR}/WORKSPACE_MANIFEST.json; obligations: {STATE_DIR}/obligations.json."]
        blind = [f["path"] for f in files if f.get("kind") == "pdf" and not f.get("text_chars")]
        if blind:
            lines.append(f"{len(blind)} PDF(s) gave no text to the sweep (scanned, or past its time budget), so "
                         "their obligations are not listed; read them directly: " + ", ".join(blind[:10]))
        if self.manifest.get("mcp"):
            lines.append(f"Task MCP tools ({len(self.manifest['mcp'])}; reachable from the container, catalog in the "
                         "manifest): " + ", ".join(f"{t['server']}.{t['tool']}" for t in self.manifest["mcp"][:40]))
        if self.obligations:
            lines.append("Top-ranked obligation candidates:")
        for o in self.obligations[:limit]:
            where = o["file"] + (f" p{o['page']}" if o.get("page") else "") + f" l{o['line']}"
            lines.append(f"- {o['id']} [{', '.join(o.get('families', [])[:3])}] {where}: {o['text'][:180]}")
        return "\n".join(lines)

    # -- tools -------------------------------------------------------------------

    async def _save_ledger(self) -> None:
        try:
            await self.session.write_file(f"{STATE_DIR}/constraints.json", self.ledger.to_json().encode("utf-8"))
        except self.task_errors as exc:
            self.notes.append(f"ledger not saved: {exc}")

    async def _run_tool(self, call: ToolCall, allowed: tuple[str, ...]) -> str:
        if call.name in LEDGER_TOOLS:
            return await self._ledger_tool(call, allowed)
        if call.name in MCP_TOOLS:
            return await self._mcp_tool(call, allowed)
        if call.name == "write_file":
            return await self._write(call, allowed)
        if call.name not in ("bash", "read_file"):
            return await super()._run_tool(call, allowed)
        try:
            args = parse_call(call, allowed)
        except ToolCallError as exc:
            self.rejected_calls += 1
            return f"error: {exc}"
        try:
            out = await (self._bash(args) if call.name == "bash" else self._read(args))
        except self.task_errors as exc:
            self._tool_error(call.name, exc)
            return f"error: {exc}{v1.path_hint(str(exc))}"
        self.tool_errors_in_row = 0
        return out

    def _is_deliverable(self, path: str) -> bool:
        """A required path, or a file in the folder of one (the output folder a required zip collects)."""
        required = self.contract.required_paths
        return path in required or posixpath.dirname(path) in {posixpath.dirname(p) for p in required}

    async def _write(self, call: ToolCall, allowed: tuple[str, ...]) -> str:
        """v1's write_file behind the valid-deliverable overwrite guard, plus the template reminder."""
        try:
            args = parse_call(call, allowed)
        except ToolCallError as exc:
            self.rejected_calls += 1
            return f"error: {exc}"
        path = v1.resolve_path(args["path"], self.workdir)
        deliverable = self._is_deliverable(path)
        problem = None if args.get("append") or not deliverable else \
            content_problem(path, args["content"].encode("utf-8"))
        if problem:
            try:
                existing = (await self.check_files([path]) or [{}])[0]
            except self.task_errors as exc:  # cannot tell: let the write through rather than block on a guess
                self.notes.append(f"overwrite guard skipped: {exc}")
                existing = {}
            if existing.get("ok"):
                self.overwrites_refused += 1
                return OVERWRITE_REFUSED.format(path=args["path"], existing=existing.get("detail", "opens"),
                                                problem=problem)
        out = await super()._run_tool(call, allowed)
        if deliverable and not out.startswith("error:"):
            out += self._template_reminder()
        return out

    def _template_reminder(self) -> str:
        """Once: the template and input files, when a deliverable is written before any of them was opened."""
        if self.template_reminded or not self.templates or any(t in self.opened for t in self.templates):
            return ""
        self.template_reminded = True
        return TEMPLATE_REMINDER.format(paths="\n".join(f"- {p}" for p in self.templates))

    async def _clear_corrupt_zips(self, command: str) -> str:
        """Before a zip command that names a required .zip, delete that file if it exists but is not a valid zip."""
        if not ZIP_COMMAND_RE.search(command):
            return ""
        targets = [p for p in self.contract.required_paths
                   if p.lower().endswith(".zip") and posixpath.basename(p) in command]
        if not targets:
            return ""
        try:
            result = await self._exec(v1.build_python_command(CLEAN_ZIPS_SRC, [json.dumps(targets)]), 60)
            line = next((ln for ln in result.get("output", "").splitlines() if ln.startswith("PLE_CLEAN ")), None)
            removed = json.loads(line[len("PLE_CLEAN "):]) if line else []
        except (*self.task_errors, ValueError) as exc:
            self.notes.append(f"zip cleanup skipped: {exc}")
            return ""
        gone = [p for p, flag in zip(targets, removed) if flag]
        if not gone:
            return ""
        self.zips_cleared += len(gone)
        return ZIP_CLEARED.format(paths=", ".join(gone), tool=ZIP_TOOL) + "\n"

    async def _bash(self, args: dict[str, Any]) -> str:
        command = args["command"]
        cleared = await self._clear_corrupt_zips(command)
        guarded = await self._snapshot_deliverables(command)
        result = await self.session.exec(command, self.deadline.exec_timeout(args.get("timeout_sec"), self.exec_cap))
        self._mark_opened(command=command)
        self._count_tool_lines(result.get("output", ""))
        restored = await self._restore_shrunk() if guarded else ""
        flags = (" [evaluator truncated output]" if result.get("truncated") else "") + \
                (" [timed out]" if result.get("timed_out") else "")
        out = await self._compressed(f"{cleared}exit_code={result.get('exit_code')}{flags}\n"
                                     f"{result.get('output', '')}")
        if result.get("exit_code") not in (0, None) and ZIP_COMMAND_RE.search(command) \
                and ZIP_TOOL not in command and self.zip_hints < MAX_ZIP_HINTS:
            self.zip_hints += 1
            out += ZIP_HINT.format(tool=ZIP_TOOL)
        if self._names_output_folder(command):
            out += self._template_reminder()
        return out + restored

    def _queue_image(self, path: str, data: bytes) -> str | None:
        """With vision on, queue an image file for the next message; the tool result says so. None otherwise."""
        mime = image_mime(data)
        if not self.config.vision or mime is None:
            return None
        if len(data) > self.config.vision_max_bytes:
            return (f"{path}: {mime} image, {len(data)} bytes, over the {self.config.vision_max_bytes}-byte limit for "
                    "attachment. Make a smaller copy first (for example python3 with PIL: thumbnail to 1600 px), then "
                    "read that file.")
        if self.images_sent + len(self.pending_images) >= self.config.vision_max_images:
            return f"{path}: not attached, the run's limit of {self.config.vision_max_images} images is reached."
        self.pending_images.append((path, f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"))
        return f"{path}: {mime} image, {len(data)} bytes, attached to the next message for you to look at."

    def _attach(self, messages: list[dict[str, Any]]) -> None:
        """Send queued images as one user message. Earlier image parts become a short note, so at most one
        batch of images stays in the context."""
        if not self.pending_images:
            return
        for i, m in enumerate(messages):
            if m.get("role") == "user" and isinstance(m.get("content"), list):
                note = [p for p in m["content"] if p.get("type") == "text"]
                messages[i] = {**m, "content": " ".join(p["text"] for p in note) + IMAGE_DROPPED}
        names = ", ".join(p for p, _ in self.pending_images)
        parts: list[dict[str, Any]] = [{"type": "text", "text": IMAGE_MESSAGE.format(paths=names)}]
        parts += [{"type": "image_url", "image_url": {"url": url}} for _, url in self.pending_images]
        messages.append({"role": "user", "content": parts})
        self.images_sent += len(self.pending_images)
        self.pending_images.clear()

    def _guard_targets(self) -> list[str]:
        """Required files (zips aside) and the dedicated folders of required files (not the project root)."""
        roots = {self.contract.base_dir.rstrip("/"), self.workdir.rstrip("/")}
        files = [p for p in self.contract.required_paths if not p.lower().endswith(".zip")]
        return files + sorted({posixpath.dirname(p) for p in self.contract.required_paths} - roots)

    def _may_touch_deliverables(self, command: str) -> bool:
        """The command names a deliverable or its folder, or runs a script file that may write them."""
        if self._names_output_folder(command) or SCRIPT_RUN_RE.search(command):
            return True
        names = {posixpath.basename(p) for p in self._guard_targets()}
        return any(re.search(rf"(?<![\w.-]){re.escape(n)}(?![\w-])", command) for n in names if n)

    async def _snapshot_deliverables(self, command: str) -> bool:
        """Back up the populated deliverables before a command that may touch them; True when any was."""
        if not self.contract.required_paths or not self._may_touch_deliverables(command):
            return False
        argv = [v1.TOOLS_DIR, "--snap", GUARD_DIR, json.dumps(self._guard_targets())]
        try:
            out = await self._exec(v1.build_python_command(GUARD_SRC, argv), 60)
            line = next((ln for ln in out.get("output", "").splitlines() if ln.startswith("PLE_SNAP ")), None)
            return bool(line and json.loads(line[len("PLE_SNAP "):]).get("guarded"))
        except (*self.task_errors, ValueError) as exc:
            self.notes.append(f"shell guard skipped: {exc}")
            return False

    async def _restore_shrunk(self) -> str:
        """Put back deliverables the last command emptied or broke; returns the notices for the model."""
        argv = [v1.TOOLS_DIR, "--restore-shrunk", GUARD_DIR, ",".join(sorted(self.shrink_keys)) or "-"]
        try:
            out = await self._exec(v1.build_python_command(GUARD_SRC, argv), 60)
            line = next((ln for ln in out.get("output", "").splitlines() if ln.startswith("PLE_RESTORE ")), None)
            events = json.loads(line[len("PLE_RESTORE "):]) if line else []
        except (*self.task_errors, ValueError) as exc:
            self.notes.append(f"shell guard restore skipped: {exc}")
            return ""
        notices = []
        for event in events:
            if event.get("restored"):
                self.shell_restored += 1
                self.shrink_keys.add(str(event["key"]))
                notices.append(SHELL_RESTORED.format(**event))
            elif event.get("kept"):
                self.shell_kept += 1
                notices.append(SHELL_KEPT.format(**event))
        return "".join("\n" + n for n in notices)

    def _count_tool_lines(self, output: str) -> None:
        """Telemetry from the model's own runs of ple_zip.py and the ple_gates.py checklist."""
        for line in output.splitlines():
            mark = next((m for m in ("PLE_ZIP ", "PLE_GATES ") if line.startswith(m)), None)
            if mark is None:
                continue
            try:
                info = json.loads(line[len(mark):])
            except ValueError:
                continue
            if mark == "PLE_ZIP ":
                self.model_zip_packs += bool(info.get("included"))
                self.model_zip_blocks += bool(info.get("content")) and not info.get("included")
            elif info.get("mode") == "checklist":
                self.model_checklists += 1
                self.model_checklists_red += bool(info.get("red"))

    def _names_output_folder(self, command: str) -> bool:
        """The command mentions a dedicated deliverable folder (not the project root), as a full or relative path."""
        roots = {self.contract.base_dir.rstrip("/"), self.workdir.rstrip("/")}
        folders = {posixpath.dirname(p) for p in self.contract.required_paths} - roots
        return any(f"{f}/" in command or re.search(rf"(?<![\w/.-]){re.escape(posixpath.basename(f))}/", command)
                   for f in folders)

    async def _compressed(self, text: str) -> str:
        """Collapsed text, or a trimmed view plus a pointer to the full text saved in the container."""
        short = collapse_repeats(text)
        if len(short) <= self.config.trim_limit:
            return short
        pointer: str | None = f"{STATE_DIR}/out/{hashlib.sha256(text.encode('utf-8')).hexdigest()[:12]}.txt"
        try:
            await self.session.write_file(str(pointer), ANSI.sub("", text).encode("utf-8"))
        except self.task_errors as exc:
            self.notes.append(f"full output not saved: {exc}")
            pointer = None
        return compress(text, self.config.trim_limit, pointer)

    def _mark_opened(self, path: str | None = None, command: str | None = None) -> None:
        """Note which instruction-named files a successful read or command has opened (for the survey hold)."""
        base = self.contract.base_dir.rstrip("/")
        for target in [*self.must_read, *self.templates]:
            if target in self.opened:
                continue
            if path is not None:
                # Equal, or a suffix when the manifest root carries a prefix (a mount or symlinked root).
                if any(target == r or target.endswith(r) for r in (v1.resolve_path(path, self.workdir),
                                                                   v1.resolve_path(path, base))):
                    self.opened.add(target)
            elif command is not None:
                rel = target[len(base) + 1:] if target.startswith(base + "/") else target
                names = {target, rel}
                if target in self.must_read:  # not for templates: their bare name is also the deliverable's name
                    names.add(target.rsplit("/", 1)[-1])
                if any(re.search(rf"(?<![\w.-]){re.escape(n)}(?![\w-])", command) for n in names):
                    self.opened.add(target)

    def _survey_hold(self) -> str | None:
        unread = [p for p in self.must_read if p not in self.opened]
        if not unread or self.survey_holds >= self.config.survey_read_holds:
            return None
        self.survey_holds += 1
        hold = SURVEY_READ_HOLD.format(paths="\n".join(f"- {p}" for p in unread))
        templates = [p for p in self.templates if p not in self.opened]
        if templates:
            hold += SURVEY_TEMPLATES.format(paths="\n".join(f"- {p}" for p in templates))
        return hold

    async def _read(self, args: dict[str, Any]) -> str:
        data = await self.session.read_file(args["path"])
        self._mark_opened(path=args["path"])
        offset = args.get("offset", 0)
        limit = min(args.get("max_chars", self.config.result_chars), self.config.result_chars)
        image = self._queue_image(args["path"], data)  # before the dedup: a dropped image may be read again
        if image is not None:
            return image
        key = (hashlib.sha256(data).hexdigest(), offset, limit)
        if key in self.read_hashes:
            return (f"[unchanged: same bytes (sha256 {key[0][:12]}) and range as your earlier read of "
                    f"{self.read_hashes[key]}; use that result]")
        self.read_hashes[key] = args["path"]
        rendered = render_document(args["path"], data)
        if rendered is None:
            binary = v1.describe_binary(args["path"], data)
            if binary:
                return binary
        text = rendered if rendered is not None else data.decode("utf-8", errors="replace")
        chunk = text[offset:offset + limit]
        rest = len(text) - offset - len(chunk)
        return chunk + (f"\n[{rest} more characters; read again with offset={offset + len(chunk)}]" if rest > 0 else "")

    async def _ledger_tool(self, call: ToolCall, allowed: tuple[str, ...]) -> str:
        try:
            args = parse_call(call, allowed)
        except ToolCallError as exc:
            self.rejected_calls += 1
            return f"error: {exc}"
        self.ledger_calls += 1
        if self.ledger_calls > self.config.ledger_calls_pending and self.contract.required_paths \
                and not self.deliverables_done:
            pending = await self.pending_deliverables()
            if pending:
                self.ledger_paused += 1
                return LEDGER_PAUSED.format(paths=", ".join(pending))
        if call.name == "record_constraints":
            # A row identical to its current revision is a resend, not a revision.
            held = {r["id"]: {k: v for k, v in r.items() if k != "revision"} for r in self.ledger.current()}
            rows = [r for r in args["rows"] if not (isinstance(r, dict) and held.get(r.get("id")) == r)]
            if not rows:
                self.ledger_noops += 1
                return LEDGER_NO_CHANGE
            errors = self.ledger.add(rows)
        else:
            before = (dict(self.ledger.obligation_map), dict(self.ledger.dismissed_files))
            errors = self.ledger.map_obligations(args.get("mappings", []), args.get("dismiss_files", []))
            if not errors and (self.ledger.obligation_map, self.ledger.dismissed_files) == before:
                self.ledger_noops += 1
                return LEDGER_NO_CHANGE
        await self._save_ledger()
        status = (f"ledger: {len(self.ledger.current())} constraints; {len(self.ledger.obligation_map)} obligations "
                  "mapped or dismissed")
        if self.coverage_hold:
            audit = self._audit()
            if audit.ok:
                self.coverage_hold, self.coverage_done, self.coverage_passed = False, True, True
                status += "; coverage audit passed, finish is open"
            else:
                status += (f"; coverage audit still open: {len(audit.unmapped)} ranked obligations unmapped, families "
                           f"without rows: {', '.join(audit.empty_families) or 'none'}")
        head = "recorded" if not errors else "partly recorded; fix these:\n" + "\n".join(errors[:20])
        return f"{head}\n({status})"

    # -- coverage audit ----------------------------------------------------------

    def _audit(self) -> pc.CoverageReport:
        return pc.coverage_audit(self.obligations, self.ledger, self.config.coverage_top_k)

    async def pending_deliverables(self) -> list[str] | None:
        """Required files still missing, empty, not opening as their format (a .zip that is not a zip), or
        identical to the starting copy; None when the check cannot run (callers then neither pause nor nag).
        Latches deliverables_done once none is pending. Reasons are kept in self.pending_reasons."""
        paths = list(self.contract.required_paths)
        if not paths:
            return []
        try:
            checks = {str(r["path"]): r for r in await self.check_files(paths)}
            result = await self._exec(v1.build_python_command(HASH_SCRIPT, [json.dumps(paths)]), 60)
            line = next((ln for ln in result.get("output", "").splitlines() if ln.startswith("PLE_HASHES ")), None)
            hashes = json.loads(line[len("PLE_HASHES "):]) if line else None
        except (*self.task_errors, ValueError, KeyError) as exc:
            self.notes.append(f"deliverable check failed: {exc}")
            return None
        if not isinstance(hashes, list) or len(hashes) != len(paths):
            self.notes.append("deliverable check printed no hashes")
            return None
        unchanged = set(pending_paths(paths, hashes, self.baseline))
        reasons: dict[str, str] = {}
        for path in paths:
            check = checks.get(path)
            if check is not None and not check.get("ok"):
                reasons[path] = str(check.get("detail") or "does not open")
            elif path in unchanged:
                reasons[path] = "missing or empty" if check is None else "unchanged from the starting copy"
        self.pending_reasons = reasons
        pending = [p for p in paths if p in reasons]
        if not pending:
            self.deliverables_done = True
        return pending

    async def _deliverable_guard(self, messages: list[dict[str, Any]]) -> None:
        """Request-count twin of v1's time checkpoints: a slow model can stop long before 25% of the time."""
        if self.deliverables_done or self.guard_fired >= self.config.guard_max_fires \
                or not self.contract.required_paths:
            return
        at = guard_threshold(self.config) * (self.guard_fired + 1)
        if self.work_calls < at:
            return
        pending = await self.pending_deliverables()
        if not pending:
            return
        self.guard_fired += 1
        how = " (build binary formats such as .zip, .xlsx or .ifc with a python3 script run through bash)" \
            if any(p.lower().endswith(BINARY_HINT) for p in pending) else ""
        if any(p.lower().endswith(".zip") for p in pending):
            how += f"; for a .zip run `python3 {ZIP_TOOL} <zip path>`, which packs the format-valid files of its folder"
        messages.append({"role": "user", "content": DELIVERABLE_GUARD.format(
            calls=self.work_calls, how=how,
            paths="\n".join(f"- {p} ({self.pending_reasons.get(p, 'pending')})" for p in pending))})

    async def _checkpoint(self, messages: list[dict[str, Any]]) -> None:
        await self._deliverable_guard(messages)
        await super()._checkpoint(messages)
        if self.coverage_checked or self.coverage_done or not self.obligations \
                or self.deadline.elapsed_share() < self.config.coverage_share:
            return
        self.coverage_checked = True
        audit = self._audit()
        if audit.ok:
            self.coverage_done = self.coverage_passed = True
            return
        self.coverage_hold = True
        messages.append({"role": "user", "content": audit.message() + "\nFinish is on hold until this audit passes."})

    def _coverage_verdict(self) -> str | None:
        """Refusal while the coverage audit holds finish; None once it passes or its rounds are spent."""
        if self.coverage_done or not self.obligations:
            return None
        audit = self._audit()
        if audit.ok:
            self.coverage_hold, self.coverage_done, self.coverage_passed = False, True, True
            return None
        if self.coverage_rounds_used >= self.config.coverage_rounds \
                or self.deadline.remaining() <= self.config.gate_cutoff_sec:
            self.coverage_hold, self.coverage_done = False, True
            self.notes.append("coverage hold released with the audit open (round limit or deadline)")
            return None
        self.coverage_rounds_used += 1
        self.coverage_hold = True
        return "Finish is on hold: the constraint coverage audit is open.\n" + audit.message()

    # -- the finish gate -----------------------------------------------------

    def _deliverable_paths(self, args: dict[str, Any]) -> list[str]:
        declared = {v1.resolve_path(p, self.contract.base_dir) for p in args.get("deliverables", [])}
        return sorted(declared | set(self.contract.required_paths))

    async def run_gates(self, args: dict[str, Any]) -> pg.Report | None:
        """ple_gates.py in the container; None when it could not run (the gate then does not block)."""
        spec = {"ledger": self.ledger.current(), "summary": args.get("summary", ""), "templates": self.templates}
        if self.swept:  # a failed sweep proves nothing about the workspace: the empty-ledger rule stays strict
            spec["source_files"] = len(self.manifest.get("files", []))
        geometry = v1.resolve_path(args["geometry"], self.contract.base_dir) if args.get("geometry") else ""
        try:
            await self.session.write_file(SPEC_PATH, json.dumps(spec).encode("utf-8"))
            argv = [SPEC_PATH, json.dumps(self._deliverable_paths(args))] + ([geometry] if geometry else [])
            result = await self._exec(v1.build_python_command(GATES_SRC, argv), 300)
            line = next((ln for ln in result.get("output", "").splitlines() if ln.startswith("PLE_GATES ")), None)
            if line is None:
                self.notes.append("deterministic gates printed no report: " + result.get("output", "")[-300:])
                return None
            summary = json.loads(line[len("PLE_GATES "):])
            # The full report is read as a file: exec output is capped, and a cut report must not read as green.
            data = json.loads((await self.session.read_file(REPORT_PATH)).decode("utf-8"))
            if data.get("fingerprint") != summary.get("fingerprint"):
                self.notes.append("deterministic gates: report file does not match this run")
                return None
            return pg.Report([pg.Finding(**f) for f in data["findings"]])
        except (*self.task_errors, ValueError, KeyError, TypeError) as exc:
            self.notes.append(f"deterministic gates could not run: {exc}")
            return None

    @staticmethod
    def _once_key(finding: pg.Finding) -> str:
        return f"{finding.check}:{finding.code}:{finding.ref}"

    async def gate(self, args: dict[str, Any]) -> str | None:
        # v1's one-time risk pushback reads the summary; hand it only the caveats the gates would block on,
        # so assumptions and conventions stated in passing cost no round. The full summary is still graded.
        strict = "\n".join(ln for ln in str(args.get("summary", "")).splitlines() if pg.hedge_severity(ln) == pg.FAIL)
        verdict = await super().gate({**args, "summary": strict})
        if verdict is not None or self.deadline.remaining() <= self.config.gate_cutoff_sec:
            return verdict
        report = await self.run_gates(args)
        if report is None:
            return None
        self.last_gate = report
        fails = [f for f in report.findings if f.severity == pg.FAIL]
        blocking = [f for f in fails if f.check not in ONCE_CHECKS or self._once_key(f) not in self.once_ticketed]
        if not blocking:
            if fails:
                self.notes.append(f"gate: {len(fails)} advisory finding(s) left open after their ticket")
            self.gate_fps.append("green")
            return None
        self.gate_fps.append(pg.Report(blocking).fingerprint())
        recent = self.gate_fps[-self.config.thrash_repeats:]
        if len(recent) == self.config.thrash_repeats and len(set(recent)) == 1:
            self.thrash_tripped = True
            self.notes.append(f"thrash breaker: {self.config.thrash_repeats} identical red gate reports in a row")
            return None
        # a once-only finding counts as ticketed only when it is shown, not when MAX_TICKETS cuts it
        self.once_ticketed.update(self._once_key(f) for f in blocking[:MAX_TICKETS] if f.check in ONCE_CHECKS)
        tickets = [f.ticket() for f in blocking]
        more = f"\n- ... and {len(tickets) - MAX_TICKETS} more" if len(tickets) > MAX_TICKETS else ""
        return ("Deterministic gates are red. Repair tickets:\n" + "\n".join(f"- {t}" for t in tickets[:MAX_TICKETS])
                + more + "\nFix the deliverables or the ledger, then call finish again.")

    async def _finish(self, call: ToolCall, tools: tuple[str, ...]) -> tuple[str, str | None]:
        try:
            args = parse_call(call, tools)
        except ToolCallError as exc:
            self.rejected_calls += 1
            return f"error: {exc}", None
        self.last_finish_args = args
        hold = self._coverage_verdict()
        if hold is not None:
            return hold, None
        self.gate_rounds += 1
        try:
            verdict = await self.gate(args)
        except self.task_errors as exc:
            verdict = f"The finish gate could not run its checks ({exc}). Check the deliverables, then call finish again."
        if verdict is not None and self.gate_rounds < self.config.max_gate_rounds:
            return verdict, None
        if verdict is not None:
            self.notes.append(f"gate: accepted after {self.gate_rounds} rounds with an open issue")
        self._set_summary(args["summary"])
        return "accepted", args["summary"]

    # -- critic -------------------------------------------------------------------

    def critic_material(self, extracts: dict[str, str]) -> str:
        material = {
            "manifest": [f["path"] for f in self.manifest.get("files", [])][:300],
            "mcp_tools": [f"{t['server']}.{t['tool']}" for t in self.manifest.get("mcp", [])][:100],
            "obligations": [{k: o.get(k) for k in ("id", "file", "page", "line", "text")} for o in self.obligations[:60]],
            "ledger": self.ledger.current(),
            "gate_report": self.last_gate.to_dict() if self.last_gate else None,
            "summary": self.summary,
            "deliverables": extracts,  # last, so a cut removes extracts first
        }
        text = json.dumps(material, indent=0)
        limit = self.config.critic_max_chars
        return text if len(text) <= limit else text[:limit] + "\n[material truncated]"

    async def critic(self) -> list[dict[str, Any]]:
        """One tool-less call with a clean context; returns only tickets that cite something checkable."""
        paths = self._deliverable_paths(self.last_finish_args)
        extracts: dict[str, str] = {}
        try:
            result = await self._exec(v1.build_python_command(
                GATES_SRC, ["--extract", json.dumps(paths), str(self.config.critic_extract_chars), EXTRACTS_PATH]), 120)
            if any(ln.startswith("PLE_EXTRACT ") for ln in result.get("output", "").splitlines()):
                extracts = json.loads((await self.session.read_file(EXTRACTS_PATH)).decode("utf-8"))
            else:
                self.notes.append("critic extracts printed no summary")
        except (*self.task_errors, ValueError) as exc:
            self.notes.append(f"critic extracts failed: {exc}")
        messages = [{"role": "system", "content": CRITIC_PROMPT},
                    {"role": "user", "content": f"Task:\n{self.instruction}\n\nMaterial:\n{self.critic_material(extracts)}"}]
        try:
            reply = await self._turn(messages, (), "review")
        except v1.CallDeadline as exc:
            self.notes.append(f"critic skipped: {exc}")
            return []
        tickets = parse_tickets(reply.text)
        ids = {str(r["id"]) for r in self.ledger.current()} | {str(o["id"]) for o in self.obligations}
        files = {str(f["path"]) for f in self.manifest.get("files", [])} | set(paths) | set(extracts)
        kept = [t for t in tickets if is_cited(t, ids, files)]
        if len(kept) < len(tickets):
            self.notes.append(f"critic: dropped {len(tickets) - len(kept)} uncited tickets")
        self.critic_tickets.append(kept)
        return kept

    # -- phases ------------------------------------------------------------------

    async def finalize(self) -> None:
        if not self.finalized:
            self.notes.append(f"efficiency: {self.work_calls} work requests, guard fired {self.guard_fired}, ledger "
                              f"calls {self.ledger_calls} (paused {self.ledger_paused}, no-op {self.ledger_noops}), "
                              f"text tool calls {self.text_calls}, overwrites refused {self.overwrites_refused}, "
                              f"corrupt zips cleared {self.zips_cleared}")
            if self.contract.required_paths and self.deadline.remaining() >= 20:
                try:
                    await self.pack_zips()
                except self.cancelled:
                    self.notes.append("cancelled while packing zips")
                except (*self.task_errors, ValueError) as exc:
                    self.notes.append(f"zip packing failed: {exc}")
        await super().finalize()  # v1 salvage still covers what packing could not fix
        await self.report_telemetry()

    def telemetry(self) -> dict[str, Any]:
        """Counters of every guard, gate and packing step, for the run log."""
        return {
            "work_requests": self.work_calls, "deliverable_guard_fired": self.guard_fired,
            "ledger_calls": self.ledger_calls, "ledger_paused": self.ledger_paused, "ledger_noops": self.ledger_noops,
            "text_tool_calls": self.text_calls, "rejected_calls": self.rejected_calls,
            "write_overwrites_refused": self.overwrites_refused, "shell_overwrites_restored": self.shell_restored,
            "shell_overwrites_kept": self.shell_kept, "corrupt_zips_cleared": self.zips_cleared,
            "zip_hints": self.zip_hints, "model_zip_packs": self.model_zip_packs,
            "model_zip_blocked_by_content": self.model_zip_blocks, "model_gate_checklists": self.model_checklists,
            "model_gate_checklists_red": self.model_checklists_red, "finish_gate_runs": len(self.gate_fps),
            "finish_gate_red": sum(fp != "green" for fp in self.gate_fps),
            "last_gate_red": bool(self.last_gate and self.last_gate.red), "thrash_tripped": self.thrash_tripped,
            "template_reminded": self.template_reminded, "survey_holds": self.survey_holds,
            "zips_packed_at_wrap_up": len(self.zips_packed),
            "wrap_up_content_warnings": self.wrap_up_content_warnings, "compactions": self.compactions,
            "critic_rounds": len(self.critic_tickets), "notes": len(self.notes),
        }

    async def report_telemetry(self) -> None:
        """Once per run: one PLE_TELEMETRY JSON line and the notes, into the evaluator's run log."""
        if self.telemetry_logged:
            return
        self.telemetry_logged = True
        await self._safe_log("PLE_TELEMETRY " + json.dumps(self.telemetry(), sort_keys=True))
        for chunk in note_chunks(self.notes):
            await self._safe_log("PLE_NOTES " + chunk)

    async def pack_zips(self) -> list[str]:
        """Rebuild each required .zip that does not open as a valid zip from the format-valid files of its output
        folder (or, outside one, the files the model wrote). A valid zip the model built is left alone."""
        zips = [p for p in self.contract.required_paths if p.lower().endswith(".zip")]
        if not zips:
            return []
        roots = {self.contract.base_dir, self.workdir}
        for result in await self.check_files(zips):
            if result.get("ok"):
                continue
            path = str(result["path"])
            folder = posixpath.dirname(path)
            walk = posixpath.basename(folder) in PACK_DIRS and folder not in roots
            files = [] if walk else [p for p in self.written if p != path and not p.lower().endswith(".zip")]
            if not walk and not files:
                continue
            # --force: at wrap-up a zip with thin parts beats no zip; the content warnings go to the notes.
            out = await self._exec(v1.build_python_command(PACK_SRC, ["--force", path, *files]), 60)
            line = next((ln for ln in out.get("output", "").splitlines() if ln.startswith("PLE_ZIP ")), "")
            packed = json.loads(line[len("PLE_ZIP "):]) if line else {}
            if packed.get("included"):
                self.zips_packed.append(path)
                skipped = ", ".join(s["file"] for s in packed.get("skipped", []))
                warnings = packed.get("content_warnings") or []
                self.wrap_up_content_warnings += len(warnings)
                self.notes.append(f"packed {path} from {len(packed['included'])} valid files"
                                  + (f" (skipped invalid: {skipped})" if skipped else "")
                                  + (f" (content warnings: {'; '.join(warnings)[:300]})" if warnings else ""))
            else:
                self.notes.append(f"zip not packed: {packed.get('error') or out.get('output', '')[-200:]}")
        return self.zips_packed

    async def _phases(self) -> None:
        await self.install_tools()
        await self.phase0()
        await self._save_ledger()
        # MCP tools are offered only when a task server answered; the lists stay fixed for the run (cache-stable).
        mcp = MCP_TOOLS if self.mcp_servers else ()
        mcp_rules = "\n\n" + MCP_RULES if self.mcp_servers else ""
        survey_tools, work_tools = SURVEY_TOOLS + mcp, WORK_TOOLS + mcp
        survey = [{"role": "system", "content": v1.SURVEY_PROMPT + "\n\n" + LEDGER_RULES + mcp_rules},
                  {"role": "user", "content": self._task_message(self.phase0_text())}]
        plan = await self._loop(survey, survey_tools, "survey", self.deadline.at(self.config.survey_share))
        self.survey_plan = plan
        brief = self.state_brief()
        await self.write_brief(brief)
        self.read_hashes.clear()  # a new conversation has seen none of the survey's reads
        work = [{"role": "system", "content": v1.WORK_PROMPT + "\n\n" + LEDGER_RULES + "\n\n" + GEOMETRY_RULES
                 + mcp_rules},
                {"role": "user", "content": self._task_message(f"{brief}\n\nYour survey and plan:\n{plan}")}]
        work_end = self.deadline.at(self.config.work_share)
        self._set_summary(await self._loop(work, work_tools, "work", work_end))
        for _ in range(self.config.critic_cycles):
            if self.deadline.should_wrap_up(work_end) or self.tracker.over_budget() or self.thrash_tripped:
                return
            tickets = await self.critic()
            if not tickets:
                return
            self.gate_rounds = 0
            lines = "\n".join(f"- {t['issue']} (cites {', '.join(map(str, t.get('cites') or []))})" for t in tickets)
            work.append({"role": "user", "content": CRITIC_TICKETS.format(tickets=lines)})
            self._set_summary(await self._loop(work, work_tools, "work", work_end))


async def solve(session: Any, complete: Callable[[dict[str, Any]], Awaitable[ModelReply]],
                config: HarnessV2Config, **kwargs: Any) -> str:
    return await HarnessV2(session, complete, config, **kwargs).run()


def config_from_env(env: dict[str, str] | None = None) -> HarnessV2Config:
    """v0's settings plus the tranche sizes. The kit gives the serve container the model variables and
    submission.yaml's `env:` block only (not the --env-file), so HARNESS_* must be set under `env:`."""
    import os

    env = dict(os.environ if env is None else env)
    base = v0.HarnessConfig.from_env(env)
    config = HarnessV2Config(**{f: getattr(base, f) for f in base.__dataclass_fields__})
    if env.get("HARNESS_BASE_USD"):
        config.base_usd = float(env["HARNESS_BASE_USD"])
    if env.get("HARNESS_RESCUE_USD"):
        config.rescue_usd = float(env["HARNESS_RESCUE_USD"])
    if env.get("HARNESS_GUARD_CALLS"):
        config.guard_calls = int(env["HARNESS_GUARD_CALLS"])
    if env.get("HARNESS_LEDGER_CALLS_PENDING"):
        config.ledger_calls_pending = int(env["HARNESS_LEDGER_CALLS_PENDING"])
    if env.get("HARNESS_VISION"):
        config.vision = env["HARNESS_VISION"].strip().lower() in ("1", "true", "yes", "on")
    return config


def main() -> None:  # pragma: no cover - needs the kit's taskbridge.py and the evaluator proxy
    import taskbridge  # copied from data/kit/sample_submissions into the submission repo

    config = config_from_env()
    client = v0.OpenAIChatClient()

    async def handler(session: Any) -> str:
        return await solve(session, client.complete, config, sleep=asyncio.sleep, clock=time.monotonic,
                           cancelled=(taskbridge.Cancelled,), task_errors=(taskbridge.TaskError,))

    taskbridge.run(handler)


if __name__ == "__main__":  # pragma: no cover
    main()

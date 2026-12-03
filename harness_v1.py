"""Harness v1 for PLE: verification-first and cost-aware.

Builds on harness_v0 (frame validation, HTTP 400 sanitizer, retries, deadline,
cost tracking, Claude cache marks) and adds what the reference-run audit in
FAILURE_PLAYBOOK.md says loses points. Everything here is generic: no task ids,
paths or answers. The only task knowledge used is the task's own instruction.

1. Contract. Deliverable paths, gate sentences and the scoring rule are pulled
   from the instruction text and kept in front of the model in every phase.
2. Finish gate. The model ends work by calling `finish`, never by a text-only
   turn. Before the summary is accepted, the harness itself checks that every
   deliverable exists, is non-empty and opens as its format (a checker script
   run in the task container), then runs the model's own self-check command and
   requires exit code 0. When the instruction mentions a register, the gate
   audits it once (values quoted from the cited document, requirement
   sentences not yet registered), and hedges in the summary ("if the
   grader...", "would fail") get one fix-or-prove round. The gate has a round
   limit and a deadline cutoff, so it can delay `done` but never block it.
3. Cost. exec output over 4 KB is cut to head, tail, whole tracebacks and
   numeric lines. Binary files are described instead of dumped. Reasoning
   effort follows the phase: low for the survey and the wrap-up, the model's
   top level for engineering work and review. An optional downgrade for
   pure file-inspection turns exists as an ablation, off by default.
4. Deliverable-first. At 25% and 50% of the task time the harness checks that
   the required files exist and, if not, tells the model to write them now.
5. Recovery. Every model call is bounded by the deadline (`asyncio.wait_for`,
   as in the kit's minimal sample). Any fatal model error, repeated container
   errors or the deadline leads to `finalize`: required files that are still
   missing are salvaged when that can be done honestly (a zip of files the
   agent produced, or the summary for a text deliverable), then `done` goes
   out with the summary.
"""

from __future__ import annotations

import asyncio
import json
import posixpath
import re
import shlex
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import harness_v0 as v0
from harness_v0 import (
    FatalModelError,
    ModelReply,
    OutOfTime,
    ToolCall,
    ToolCallError,
    allowed_efforts,
)

# ---------------------------------------------------------------------------
# output trimming
# ---------------------------------------------------------------------------

TRIM_LIMIT = 4096
HEAD_CHARS = 1200
TAIL_CHARS = 1200
KEY_LINE_CHARS = 1600
TRACEBACK_START = "Traceback (most recent call last)"
ERROR_LINE = re.compile(r"error|exception|fail|warn|assert|traceback|killed|timed out|not found|denied", re.I)
NUMBER = re.compile(r"\d+(?:\.\d+)?")


def _traceback_blocks(lines: list[str]) -> list[tuple[int, int]]:
    """(start, end) line spans of Python tracebacks, ending with the exception line."""
    spans = []
    i = 0
    while i < len(lines):
        if TRACEBACK_START in lines[i]:
            j = i + 1
            while j < len(lines) and (lines[j].startswith((" ", "\t")) or not lines[j].strip()):
                j += 1
            spans.append((i, min(j + 1, len(lines))))
            i = j + 1
        else:
            i += 1
    return spans


def trim_output(text: str, limit: int = TRIM_LIMIT) -> str:
    """Shorten long command output, keeping what an engineer reads first.

    Keeps the head and the tail, then from the middle: whole tracebacks (newest
    first), lines that mention errors or warnings, and lines with numbers, in
    their original order, within KEY_LINE_CHARS.
    """
    if len(text) <= limit:
        return text
    head, tail, middle = text[:HEAD_CHARS], text[-TAIL_CHARS:], text[HEAD_CHARS:-TAIL_CHARS]
    lines = middle.splitlines()
    chosen: set[int] = set()
    budget = KEY_LINE_CHARS
    for start, end in reversed(_traceback_blocks(lines)):
        if not chosen:
            # The newest traceback always survives: its first line plus as many final lines as fit.
            body = list(range(start + 1, end))
            while body and sum(len(lines[i]) + 1 for i in body) > budget:
                body.pop(0)
            picked = [start, *body]
            chosen.update(picked)
            budget -= sum(len(lines[i]) + 1 for i in picked)
            continue
        size = sum(len(ln) + 1 for ln in lines[start:end])
        if size > budget:
            break
        chosen.update(range(start, end))
        budget -= size
    for pattern in (ERROR_LINE, NUMBER):
        for idx, ln in enumerate(lines):
            if idx in chosen or not pattern.search(ln):
                continue
            cost = min(len(ln), 200) + 1
            if cost > budget:
                break
            chosen.add(idx)
            budget -= cost
    kept = "\n".join(lines[i][:200] if TRACEBACK_START not in lines[i] else lines[i] for i in sorted(chosen))
    note = (f"\n[... output trimmed: {len(text)} chars, {len(lines)} middle lines, {len(chosen)} kept below "
            "(tracebacks, error and numeric lines). For more, redirect to a file and page it with "
            "sed -n 'START,ENDp' FILE or grep ...]\n")
    return head + note + kept + "\n[... end of kept lines ...]\n" + tail


BINARY_MAGIC = (
    (b"\x89PNG", "PNG image"),
    (b"\xff\xd8\xff", "JPEG image"),
    (b"GIF8", "GIF image"),
    (b"%PDF", "PDF document"),
    (b"PK\x03\x04", "zip container (zip, xlsx, docx or pptx)"),
)


def describe_binary(path: str, data: bytes) -> str | None:
    """A one-line description for binary files, or None for text."""
    kind = next((name for magic, name in BINARY_MAGIC if data.startswith(magic)), None)
    if kind is None and b"\x00" not in data[:8192]:
        return None
    kind = kind or "binary file"
    return (f"{path}: {kind}, {len(data)} bytes, not shown as text. Extract it with bash instead "
            "(pdftotext -layout FILE -, unzip -l FILE, or python3 with openpyxl, docx or zipfile).")


# ---------------------------------------------------------------------------
# the contract the instruction states
# ---------------------------------------------------------------------------

DELIVERABLE_EXT = r"zip|py|ifc|xlsx|xlsm|docx|pptx|csv|json|md|txt|pdf|dxf|xml|html|yaml|yml"
PATH_RE = re.compile(rf"`([^`\s]+\.(?:{DELIVERABLE_EXT}))`")
WORKING_IN_RE = re.compile(r"working in `([^`]+)`", re.I)
RULE_RE = re.compile(
    r"\b(must|shall|required|fails?|zero|scored|score|graded|gate|hard|at most|at least|no more than|"
    r"not exceed|limit)\b",
    re.I,
)
MAX_RULES = 25
MAX_RULE_CHARS = 300


@dataclass(frozen=True)
class Contract:
    base_dir: str
    required_paths: tuple[str, ...]
    rules: tuple[str, ...]

    def text(self) -> str:
        parts = []
        if self.required_paths:
            parts.append("Deliverables named in the instruction (the finish gate checks each one exists and opens):\n"
                         + "\n".join(f"- {p}" for p in self.required_paths))
        if self.rules:
            parts.append("Rules quoted from the instruction (requirements, gates, limits, scoring):\n"
                         + "\n".join(f"- {r}" for r in self.rules))
        return "\n\n".join(parts) or "The instruction names no deliverable paths; list yours when you call finish."


def resolve_path(path: str, base_dir: str) -> str:
    return posixpath.normpath(path if path.startswith("/") else posixpath.join(base_dir, path))


def extract_contract(instruction: str, workdir: str) -> Contract:
    """Deliverable paths and rule sentences from the instruction text (generic, no task knowledge)."""
    found = WORKING_IN_RE.search(instruction)
    base = (found.group(1) if found else workdir).rstrip("/") or "/"
    paths: list[str] = []
    for raw in PATH_RE.findall(instruction):
        if raw.startswith("/") or raw.startswith("output/") or "/output/" in raw:
            full = resolve_path(raw, base)
            if full not in paths:
                paths.append(full)
    rules: list[str] = []
    for chunk in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z*`(])", instruction):
        sentence = " ".join(chunk.split()).strip("-* ")
        if len(sentence) < 12 or not RULE_RE.search(sentence):
            continue
        sentence = sentence[:MAX_RULE_CHARS]
        if sentence not in rules:
            rules.append(sentence)
        if len(rules) >= MAX_RULES:
            break
    return Contract(base, tuple(sorted(paths)), tuple(rules))


# ---------------------------------------------------------------------------
# scripts that run inside the task container
# ---------------------------------------------------------------------------

PY_EOF = "PLE_PY_EOF"
CHECK_MARK = "PLE_CHECK "

CHECK_SCRIPT = r'''
import csv, json, os, sys, zipfile

def _zip(p):
    with zipfile.ZipFile(p) as z:
        files = [i for i in z.infolist() if not i.is_dir()]
        if not files:
            raise ValueError("zip has no files")
        bad = z.testzip()
        if bad:
            raise ValueError("corrupt member " + bad)
        empty = [i.filename for i in files if i.file_size == 0]
        if empty:
            raise ValueError("empty members: " + ", ".join(empty[:5]))
        return "zip with %d files" % len(files)

def _ooxml(part):
    def check(p):
        with zipfile.ZipFile(p) as z:
            if part not in z.namelist():
                raise ValueError("not a valid Office file (no %s)" % part)
        return "office file"
    return check

def _text(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        body = f.read()
    if not body.strip():
        raise ValueError("only whitespace")
    return body

def _json(p):
    json.loads(_text(p))
    return "json"

def _csv(p):
    rows = list(csv.reader(_text(p).splitlines()))
    if not rows:
        raise ValueError("no rows")
    return "csv with %d rows" % len(rows)

def _starts(prefix, label):
    def check(p):
        with open(p, "rb") as f:
            if not f.read(len(prefix)) == prefix:
                raise ValueError("does not start like a %s file" % label)
        return label
    return check

def _contains(needles, label):
    def check(p):
        body = _text(p)
        missing = [n for n in needles if n not in body]
        if missing:
            raise ValueError("%s file without %s" % (label, ", ".join(missing)))
        return label
    return check

def _py(p):
    compile(_text(p), p, "exec")
    return "python compiles"

FORMATS = {
    ".zip": _zip, ".xlsx": _ooxml("xl/workbook.xml"), ".xlsm": _ooxml("xl/workbook.xml"),
    ".docx": _ooxml("word/document.xml"), ".pptx": _ooxml("ppt/presentation.xml"),
    ".json": _json, ".csv": _csv, ".pdf": _starts(b"%PDF", "pdf"), ".py": _py,
    ".ifc": _contains(["ISO-10303-21", "FILE_SCHEMA"], "IFC"), ".dxf": _contains(["SECTION", "EOF"], "DXF"),
    ".md": lambda p: _text(p) and "text", ".txt": lambda p: _text(p) and "text",
}

def check(path):
    if os.path.isdir(path):
        n = sum(len(fs) for _, _, fs in os.walk(path))
        return {"path": path, "ok": n > 0, "detail": "directory with %d files" % n}
    if not os.path.isfile(path):
        return {"path": path, "ok": False, "detail": "missing"}
    size = os.path.getsize(path)
    if size == 0:
        return {"path": path, "ok": False, "detail": "empty file"}
    fmt = FORMATS.get(os.path.splitext(path)[1].lower())
    try:
        detail = fmt(path) if fmt else "exists"
    except Exception as exc:
        return {"path": path, "ok": False, "detail": ("%s: %s" % (type(exc).__name__, exc))[:300]}
    return {"path": path, "ok": True, "detail": "%s, %d bytes" % (detail, size)}

print("PLE_CHECK " + json.dumps([check(p) for p in json.loads(sys.argv[1])]))
'''

SALVAGE_ZIP_SCRIPT = r'''
import json, os, sys, zipfile
target, extra, walk = sys.argv[1], json.loads(sys.argv[2]), sys.argv[3] == "walk"
folder = os.path.dirname(target)
picked = {}
for root, _, files in (os.walk(folder) if walk else []):
    for name in files:
        p = os.path.join(root, name)
        if os.path.abspath(p) != os.path.abspath(target) and os.path.getsize(p) > 0:
            picked[os.path.relpath(p, folder)] = p
for p in extra:
    if os.path.isfile(p) and os.path.abspath(p) != os.path.abspath(target) and os.path.getsize(p) > 0:
        picked.setdefault(os.path.basename(p), p)
if picked:
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for arc, p in sorted(picked.items()):
            z.write(p, arc)
print("PLE_SALVAGE " + json.dumps(sorted(picked)))
'''


REGISTER_AUDIT_SCRIPT = r'''
import csv, json, os, re, subprocess, sys, zipfile
register, sources = sys.argv[1], sys.argv[2]
NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
MODAL = re.compile(r"\b(shall|must|required|minimum|maximum|not exceed|not to exceed|not less than|at least|"
                   r"at most|no more than|limit|cap|allowable|permitted|ratio)\b", re.I)
PER_DOC = 4
TEXT_EXT = (".txt", ".md", ".csv", ".json", ".html", ".xml", ".yaml", ".yml")
DOC_EXT = (".pdf", ".docx", ".xlsx", ".xlsm", ".pptx") + TEXT_EXT

def nums(text):
    out = set()
    for m in NUM.findall(text or ""):
        try:
            out.add(float(m.replace(",", "")))
        except ValueError:
            pass
    return out

def tokens(name):
    return [t for t in re.findall(r"[a-z0-9]+", name.lower()) if len(t) > 1]

def pdf_text(path):
    try:
        text = subprocess.run(["pdftotext", "-layout", path, "-"], capture_output=True, text=True, timeout=60).stdout
        if text.strip():
            return text
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import fitz
        with fitz.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    except Exception:
        pass
    try:
        import pdfplumber
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception:
        return ""

def text_of(path):
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext == ".pdf":
            return pdf_text(path)
        if ext in (".docx", ".xlsx", ".xlsm", ".pptx"):
            with zipfile.ZipFile(path) as z:
                names = [n for n in z.namelist() if n.endswith(".xml") and n.startswith(
                    ("word/", "xl/sharedStrings", "xl/worksheets", "ppt/slides"))]
                return " ".join(re.sub(r"<[^>]+>", " ", z.read(n).decode("utf-8", "replace")) for n in names)
        if ext in TEXT_EXT:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read()
    except Exception:
        pass
    return ""

def column(ref):
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1

def xlsx_tables(path):
    with zipfile.ZipFile(path) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            body = z.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            shared = [re.sub(r"<[^>]+>", "", si) for si in re.findall(r"<si>(.*?)</si>", body, re.S)]
        for name in sorted(n for n in z.namelist() if re.match(r"xl/worksheets/sheet\d+\.xml$", n)):
            table = []
            for row in re.findall(r"<row\b[^>]*>(.*?)</row>", z.read(name).decode("utf-8", "replace"), re.S):
                cells = {}
                for attrs, inner in re.findall(r"<c\b([^>]*?)(?:/>|>(.*?)</c>)", row, re.S):
                    ref = re.search(r'r="([A-Z]+)\d+"', attrs)
                    kind = re.search(r't="(\w+)"', attrs)
                    value = re.search(r"<v>(.*?)</v>", inner or "", re.S)
                    if kind and kind.group(1) == "s" and value:
                        text = shared[int(value.group(1))]
                    elif kind and kind.group(1) == "inlineStr":
                        text = re.sub(r"<[^>]+>", "", inner or "")
                    else:
                        text = value.group(1) if value else ""
                    cells[column(ref.group(1)) if ref else len(cells)] = text
                table.append([cells.get(i, "") for i in range(max(cells) + 1)] if cells else [])
            yield table

def tables(path):
    if path.lower().endswith(".csv"):
        with open(path, encoding="utf-8", errors="replace", newline="") as f:
            yield list(csv.reader(f))
    elif path.lower().endswith((".xlsx", ".xlsm")):
        yield from xlsx_tables(path)

def header(rows):
    for i, row in enumerate(rows[:10]):
        low = [str(c).strip().lower() for c in row]
        doc = next((j for j, c in enumerate(low) if re.search(r"doc|source|reference|standard", c)), None)
        val = next((j for j, c in enumerate(low) if re.search(r"value|limit|quantity", c)), None)
        if doc is not None and val is not None:
            return i, doc, val
    return None

out = {"rows": 0, "checked": 0, "unquoted": [], "unresolved_documents": [], "uncovered": [], "error": None}
found = next(((rows, h) for rows in tables(register) for h in [header(rows)] if h), None)
if not found:
    out["error"] = "no sheet with a document/source column and a value/limit column"
    print("PLE_AUDIT " + json.dumps(out))
    sys.exit(0)
rows, (top, dcol, vcol) = found
docs = []
for root, _, files in os.walk(sources):
    for name in files:
        p = os.path.join(root, name)
        if (name.lower().endswith(DOC_EXT) and os.path.abspath(p) != os.path.abspath(register)
                and os.path.getsize(p) < 30_000_000 and "/output/" not in p.replace(os.sep, "/") + "/"):
            docs.append(p)

def doc_for(cell):
    want = tokens(cell)
    if not want:
        return None
    best, score = None, 0.0
    for p in docs:
        have = "".join(tokens(os.path.basename(p)))
        s = sum(1 for t in want if t in have) / len(want)
        if s > score or (s == score and best and len(p) < len(best)):
            best, score = p, s
    return best if score >= 0.6 else None

cache = {}
def text(p):
    if p not in cache:
        cache[p] = text_of(p)
    return cache[p]

registered = {}
for number, row in enumerate(rows[top + 1:], start=top + 2):
    if len(row) <= max(dcol, vcol) or not str(row[dcol]).strip():
        continue
    out["rows"] += 1
    values = nums(str(row[vcol]))
    path = doc_for(str(row[dcol]))
    if path is None:
        out["unresolved_documents"].append(str(row[dcol])[:80])
        continue
    registered.setdefault(path, set()).update(values)
    if values:
        out["checked"] += 1
        if not values & nums(text(path)):
            out["unquoted"].append({"row": number, "document": str(row[dcol])[:80], "value": str(row[vcol])[:80]})
def requirement_sentences(path):
    for sentence in re.split(r"(?<=[.;])\s+|\n\s*\n", text(path)):
        s = " ".join(sentence.split())
        if 20 < len(s) < 400 and "....." not in s and MODAL.search(s) and nums(s):
            yield s

# Short project documents (criteria, RFIs, memos) first and long reference codes last, a few sentences
# each: the requirements registers miss are mostly project-specific ones.
for path in sorted(docs, key=lambda p: (len(text(p)), p)):
    values = registered.get(path, set())
    fresh = [s for s in requirement_sentences(path) if not nums(s) & values]
    for s in fresh[:PER_DOC]:
        out["uncovered"].append({"document": os.path.basename(path), "text": s[:200], "cited": path in registered})
out["unresolved_documents"] = sorted(set(out["unresolved_documents"]))[:20]
out["uncovered"] = out["uncovered"][:40]
print("PLE_AUDIT " + json.dumps(out))
'''

AUDIT_MARK = "PLE_AUDIT "
TOOLS_DIR = "/tmp/ple_tools"
AUDIT_TOOL = f"{TOOLS_DIR}/register_audit.py"


def parse_audit_output(output: str) -> dict[str, Any] | None:
    for line in output.splitlines():
        if line.startswith(AUDIT_MARK):
            try:
                return json.loads(line[len(AUDIT_MARK):])
            except json.JSONDecodeError:
                return None
    return None


def format_audit(audit: dict[str, Any], limit: int = 15) -> str:
    lines = [f"Register audit: {audit.get('rows', 0)} rows, {audit.get('checked', 0)} with numbers checked "
             "against the cited document."]
    if audit.get("unquoted"):
        lines.append("Rows whose value does not appear in the cited document (quote the value the source states, "
                     "or cite the right document):")
        lines += [f"- row {u['row']}: {u['document']} | {u['value']}" for u in audit["unquoted"][:limit]]
    if audit.get("uncovered"):
        lines.append("Requirement sentences in documents you cite that no register row carries (heuristic: "
                     "register each one your design applies, skip any that do not govern):")
        lines += [f"- {u['document']}: {u['text']}" for u in audit["uncovered"][:limit]]
    if audit.get("unresolved_documents"):
        lines.append("Cited documents not found in the project files: " + "; ".join(audit["unresolved_documents"][:8]))
    return "\n".join(lines)


RISK_PHRASE = re.compile(
    r"\bif the (grader|checker|check|checks|reviewer|metric|intended|stricter)\b|\b(would|could|might|may) (still )?fail\b|"
    r"\b(check|gate|test) fails\b|"
    r"\bnot sure\b|\bunsure\b|\buncertain\b|\bI (guessed|assumed|could not confirm|couldn't confirm)\b|"
    r"\b(a|my|the) guess\b|\bguesses\b|\bdepends on how\b|\bthe risk (is|that)\b",
    re.I,
)
REGISTER_WORD = re.compile(r"\bregister\b", re.I)


def admitted_risks(text: str, limit: int = 8) -> list[str]:
    """Sentences in which the model hedges about a requirement or the grader (generic wording only)."""
    found = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        s = " ".join(sentence.split()).strip("-* ")
        if s and RISK_PHRASE.search(s) and s not in found:
            found.append(s[:240])
        if len(found) >= limit:
            break
    return found


def build_python_command(script: str, args: Sequence[str]) -> str:
    """`python3 - ARGS` with the script on stdin as a quoted heredoc (no shell expansion inside)."""
    return f"python3 - {' '.join(shlex.quote(a) for a in args)} <<'{PY_EOF}'\n{script.strip()}\n{PY_EOF}"


def shell_check_command(paths: Sequence[str]) -> str:
    """Fallback when python3 is missing: existence and non-empty only."""
    quoted = " ".join(shlex.quote(p) for p in paths)
    return f'for p in {quoted}; do if [ -s "$p" ] || [ -d "$p" ]; then echo "OK $p"; else echo "MISSING $p"; fi; done'


def parse_check_output(output: str) -> list[dict[str, Any]] | None:
    for line in output.splitlines():
        if line.startswith(CHECK_MARK):
            try:
                return json.loads(line[len(CHECK_MARK):])
            except json.JSONDecodeError:
                return None
    return None


def parse_shell_check(output: str) -> list[dict[str, Any]]:
    results = []
    for line in output.splitlines():
        status, _, path = line.partition(" ")
        if status in ("OK", "MISSING") and path:
            results.append({"path": path, "ok": status == "OK", "detail": "exists" if status == "OK" else "missing"})
    return results


# ---------------------------------------------------------------------------
# tools and effort
# ---------------------------------------------------------------------------

FINISH_TOOL = {
    "type": "function",
    "function": {
        "name": "finish",
        "description": ("End the task. The harness first checks every deliverable exists and opens, then runs "
                        "self_check_command and requires exit code 0. If a check fails you get the reason back "
                        "and keep working."),
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Final message for the grader: each deliverable "
                            "path, what it contains, key results, assumptions."},
                "deliverables": {"type": "array", "items": {"type": "string"},
                                 "description": "Every file or folder you produced for grading."},
                "self_check_command": {"type": "string", "description": "Shell command that re-checks the "
                                       "deliverables against the task's requirements and exits non-zero if any "
                                       "check fails."},
                "open_risks": {"type": "array", "items": {"type": "string"},
                               "description": "Requirements you could not confirm are met. Empty if none."},
                "register": {"type": "string", "description": "Path of the requirements or constraint register "
                             "(.csv or .xlsx) when the task asks for one; the gate audits it."},
            },
            "required": ["summary", "deliverables", "self_check_command"],
            "additionalProperties": False,
        },
    },
}
TOOLS: dict[str, dict[str, Any]] = {**v0.TOOLS, "finish": FINISH_TOOL}
WORK_TOOLS = ("bash", "read_file", "write_file", "finish")
READ_ONLY_TOOLS = ("bash", "read_file")
_JSON_TYPES = {"string": str, "integer": int, "boolean": bool, "array": list}

INSPECTION_COMMAND = re.compile(
    r"^\s*(cd\s+\S+\s*&&\s*)?(cat|head|tail|ls|find|grep|rg|wc|pdftotext|pdfinfo|file|stat|tree|du|less|unzip\s+-l|sed\s+-n)\b"
)


def parse_call(call: ToolCall, allowed: Sequence[str]) -> dict[str, Any]:
    """Schema check for v1 tools (adds string arrays to the v0 rules)."""
    if call.name != "finish":
        return v0.parse_tool_call(call, tuple(n for n in allowed if n != "finish"))
    if "finish" not in allowed:
        raise ToolCallError(f"unknown tool 'finish'; available: {', '.join(allowed)}")
    try:
        args = json.loads(call.arguments) if call.arguments.strip() else {}
    except json.JSONDecodeError as exc:
        raise ToolCallError(f"arguments are not valid JSON ({exc.msg} at char {exc.pos})") from exc
    if not isinstance(args, dict):
        raise ToolCallError("arguments must be a JSON object")
    params = FINISH_TOOL["function"]["parameters"]
    unknown = set(args) - set(params["properties"])
    if unknown:
        raise ToolCallError(f"unknown argument(s) {sorted(unknown)}; allowed: {sorted(params['properties'])}")
    for key in params["required"]:
        if key not in args:
            raise ToolCallError(f"missing required argument {key!r}")
    for key, value in args.items():
        spec = params["properties"][key]
        if not isinstance(value, _JSON_TYPES[spec["type"]]):
            raise ToolCallError(f"argument {key!r} must be a {spec['type']}")
        if spec["type"] == "array" and not all(isinstance(x, str) and x.strip() for x in value):
            raise ToolCallError(f"argument {key!r} must be a list of non-empty strings")
    return args


def is_inspection(call: ToolCall) -> bool:
    """True for a read-only look at files (no computation, no redirect, no pipeline into a program)."""
    if call.name == "read_file":
        return True
    if call.name != "bash":
        return False
    try:
        command = json.loads(call.arguments).get("command", "")
    except (json.JSONDecodeError, AttributeError):
        return False
    return bool(INSPECTION_COMMAND.match(command)) and ">" not in command and "python" not in command


@dataclass(frozen=True)
class EffortPolicy:
    """Reasoning effort per phase; "top" means the model's highest accepted level."""

    survey: str = "low"
    work: str = "top"
    review: str = "top"
    wrap_up: str = "low"
    downgrade_inspection: bool = False  # ablation: medium effort right after pure file-inspection turns
    inspection_level: str = "medium"

    def level(self, model: str, phase: str, last_calls: Sequence[ToolCall] = ()) -> str:
        wanted = getattr(self, phase, "top")
        if (self.downgrade_inspection and phase == "work" and last_calls
                and all(is_inspection(c) for c in last_calls)):
            wanted = self.inspection_level
        levels = allowed_efforts(model)
        if wanted == "top" or wanted not in levels:
            return levels[-1]
        return wanted


# ---------------------------------------------------------------------------
# prompts
# ---------------------------------------------------------------------------

SURVEY_PROMPT = """You are a licensed professional engineer starting a task in a Linux container with no \
internet. Survey before you solve: list the project files, read the task brief and the documents that govern \
the deliverables, and note units, governing clauses and any superseded documents. Keep tool output short \
(head, grep, pdftotext piped to grep). Then reply, without tool calls, with a plan: each deliverable (exact \
path and format), every hard requirement and gate you must meet, the scoring rule if the task states one, the \
method, and the checks you will script."""

WORK_PROMPT = """You are a licensed professional engineer. Rules that decide the score:
1. Deliverable first. Write a complete, valid first version of every required file early, then improve it in \
place. A file that exists is graded; an unwritten one scores zero.
2. Hard requirements before cost. Meet every hard, safety and capacity requirement and every gate. Never accept \
a known violation to save cost or time: cost or efficiency only pays once the requirements hold. When a rule is \
ambiguous, satisfy the strictest plausible reading and say which reading you took. Implement each stated gate \
literally: assume no exemption the instruction does not grant (for example, overlaps inside one network, or a \
tolerance it never states). If you catch yourself writing "if the grader...", change the design so it passes \
either way.
3. Compute, do not guess. Do the engineering math in python3 scripts with explicit units and cite the document \
and clause behind every design value. Every number you report (tables, workbooks, drawings, register, summary) \
must equal what your design re-derives: graders recompute them, and a padded or rounded value fails as a \
mismatch even when it is conservative.
4. Registers. If the task asks for a requirements or constraint register, file a row for every requirement your \
design applies, citing the exact document and clause and quoting the value as the source states it. A \
requirement you applied but did not register counts as unmet. Audit it with `python3 /tmp/ple_tools/register_audit.py \
REGISTER SOURCES_DIR` (rows whose value is not in the cited document, and requirement sentences you have not \
registered), and pass the register path to finish.
5. Keep output small. Redirect long command output to files and print summaries; the harness cuts output over \
4 KB.
6. Verify before finishing. Write a self-check script that re-reads your deliverable files, recomputes the \
governing checks independently, prints each check, and exits non-zero if any fails. Then call finish with the \
summary, every deliverable path, the self-check command, the register path if there is one, and any requirement \
you could not confirm in open_risks. Do not end with a plain message: only finish ends the task."""

REVIEW_PROMPT = """You are the checking engineer. With read-only tools, compare the deliverables against the \
task's requirements and gates. Look hardest for: a required file or field that is missing or in the wrong \
format; a hard requirement checked under a lenient reading or not checked at all; a known violation accepted \
to save cost; reported numbers that differ from what the design re-derives; requirements the calculations apply \
but the register omits; register values that were computed or rounded instead of quoted; hedges such as "if the \
grader..." that mark an unresolved gate; units. Reply with PASS on the first line if nothing material is wrong; otherwise reply with a numbered list of \
concrete fixes."""

DELIVERABLE_NOW = ("Checkpoint: these required deliverables do not exist or do not open yet: {missing}. Write a "
                   "complete first version of each now, before any further analysis or optimization, then improve "
                   "it in place.")
CALL_FINISH = ("Continue the task with tools. When the deliverables are complete and your self-check passes, call "
               "finish; a plain message does not end the task.")
RISK_PUSHBACK = ("These open risks remain (listed by you, or hedged in your summary):\n{risks}\nFor each one, either "
                 "fix the design or show with a script that the strictest reading of the requirement is met. Do not "
                 "keep a known violation to save cost. Then call finish again.")
REGISTER_ASK = ("The instruction mentions a register. If the task asks for one, pass its path as `register` in finish "
                "so the gate can audit it; if it does not, call finish again unchanged.")
TEXT_CALL_RAN = ("Your message wrote a {name} call as text instead of calling the tool. The harness ran it once; "
                 "result:\n{result}\nFrom now on call tools through the tool interface.")
TOOL_FORMAT_NUDGE = ("Your message put a tool call in the text, which runs nothing (it was not a valid call: {why}). "
                     "Call the tool through the tool interface, with arguments as a JSON object.")
MAX_FORMAT_NUDGES = 4  # schema nudges per conversation; they do not count toward v0.MAX_NUDGES
FILE_ERROR_FACTOR = 4  # read/write failures in a row allowed per exec failure before ContainerTrouble
FILE_AS_FOLDER_RE = re.compile(r"Not a directory|cannot create directory", re.I)


def path_hint(message: str) -> str:
    """Extra guidance for the one path error small models repeat: writing into a file as if it were a folder."""
    if FILE_AS_FOLDER_RE.search(message):
        return (" (part of this path is a file, not a folder. An archive such as .zip is a single file: write its "
                "members elsewhere, then pack them with python3 zipfile through bash)")
    return ""


# ---------------------------------------------------------------------------
# tool calls written as text (small local models do this)
# ---------------------------------------------------------------------------

FENCED_RE = re.compile(r"```[A-Za-z0-9_-]*\s*\n(.*?)```", re.S)
CALL_HINT_RE = re.compile(r'"(?:name|tool|function|arguments|parameters)"\s*:')


def _json_objects(text: str) -> list[Any]:
    """Strict-JSON values from fenced blocks, else from the whole reply when it is one JSON value."""
    blocks = FENCED_RE.findall(text) or [text]
    found = []
    for block in blocks:
        try:
            found.append(json.loads(block.strip()))
        except json.JSONDecodeError:
            continue
    return found


def _as_call(obj: Any, schemas: dict[str, dict[str, Any]], allowed: Sequence[str]) -> tuple[str, dict[str, Any]] | None:
    """(tool name, arguments) when `obj` is one call to an allowed tool in a common text shape."""
    if not isinstance(obj, dict):
        return None
    inner: dict[str, Any] = obj["function"] if isinstance(obj.get("function"), dict) else obj
    name = inner.get("name", inner.get("tool"))
    args = inner.get("arguments", inner.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return None
    if isinstance(name, str) and name in allowed and isinstance(args, dict):
        return name, args
    if name is not None:
        return None
    # A bare argument object: it must match exactly one allowed tool's required and known keys.
    matches = []
    for tool in allowed:
        params = schemas.get(tool, {}).get("function", {}).get("parameters", {})
        required, known = set(params.get("required", [])), set(params.get("properties", {}))
        if required and required <= set(obj) <= known:
            matches.append(tool)
    return (matches[0], obj) if len(matches) == 1 else None


def text_tool_call(text: str, schemas: dict[str, dict[str, Any]], allowed: Sequence[str]) -> ToolCall | str | None:
    """A ToolCall written into a reply's text; a reason string when the text looks like a call that does not
    parse; None for ordinary prose."""
    if not text or not allowed:
        return None
    for obj in _json_objects(text):
        found = _as_call(obj, schemas, allowed)
        if found is not None:
            return ToolCall("text-call", found[0], json.dumps(found[1]))
    if CALL_HINT_RE.search(text) and ("```" in text or text.lstrip().startswith("{")):
        return "not strict JSON naming one of the offered tools"
    return None


# ---------------------------------------------------------------------------
# configuration and harness
# ---------------------------------------------------------------------------


@dataclass
class HarnessV1Config(v0.HarnessConfig):
    survey_share: float = 0.10  # the survey ends at this share of the task time
    work_share: float = 0.85  # the work phase (including finish gates) ends here
    deliverable_checkpoints: tuple[float, ...] = (0.25, 0.50)
    gate_cutoff_sec: float = 900.0  # closer than this to the deadline the gate only checks files
    max_gate_rounds: int = 3
    max_review_rounds: int = 1
    self_check_timeout_sec: int = 300
    trim_limit: int = TRIM_LIMIT
    max_consecutive_tool_errors: int = 3
    final_reserve_sec: float = 60.0  # the wrap-up model call must end this long before the deadline
    effort: EffortPolicy = field(default_factory=EffortPolicy)


class ContainerTrouble(Exception):
    """Several tool calls in a row failed inside the task container."""


class CallDeadline(Exception):
    """A model call was stopped (or not started) to keep time for wrap-up and finalize."""


class HarnessV1(v0.Harness):
    def __init__(self, session: Any, complete: Callable[[dict[str, Any]], Awaitable[ModelReply]],
                 config: HarnessV1Config, **kwargs: Any):
        super().__init__(session, complete, config, **kwargs)
        self.config: HarnessV1Config = config
        self.contract = extract_contract(self.instruction, self.workdir)
        self._effort = "low"
        self.tool_errors_in_row = 0
        self.gate_rounds = 0
        self.risk_pushback_done = False
        self.register_asked = False
        self.register_pushback_done = False
        self.last_self_check = ""
        self.finalized = False
        self.fired_checkpoints: set[float] = set()
        self.text_calls = 0  # tool calls recovered from reply text

    tool_schemas: dict[str, dict[str, Any]] = TOOLS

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

    async def _turn(self, messages: list[dict[str, Any]], tools: tuple[str, ...], phase: str,
                    last_calls: Sequence[ToolCall] = ()) -> ModelReply:
        """One model call, cut off so that wrap-up (or, for the wrap-up call, finalize) still has time.

        A silent max-effort call can outlast the task; without this bound the evaluator's cancel would
        arrive first and finalize would never run (the kit's minimal sample bounds calls the same way).
        """
        self._effort = self.config.effort.level(self.config.model, phase, last_calls)
        left = self.deadline.remaining()
        if left == float("inf"):
            return await self._ask(messages, tools, phase)
        reserve = self.config.final_reserve_sec if phase == "wrap_up" else self.config.wrap_up_sec
        budget = left - reserve
        if budget <= 0:
            raise CallDeadline(f"no time left for a {phase} model call")
        try:
            return await asyncio.wait_for(self._ask(messages, tools, phase), timeout=budget)
        except asyncio.TimeoutError as exc:
            raise CallDeadline(f"{phase} model call stopped after {budget:.0f}s to keep time for the finish") from exc

    # -- container helpers -------------------------------------------------------

    async def _exec(self, command: str, timeout: int) -> dict[str, Any]:
        return await self.session.exec(command, self.deadline.exec_timeout(timeout, self.exec_cap))

    async def check_files(self, paths: Sequence[str]) -> list[dict[str, Any]]:
        if not paths:
            return []
        result = await self._exec(build_python_command(CHECK_SCRIPT, [json.dumps(list(paths))]), 60)
        parsed = parse_check_output(result.get("output", ""))
        if parsed is not None:
            return parsed
        fallback = await self._exec(shell_check_command(paths), 30)
        return parse_shell_check(fallback.get("output", ""))

    async def _missing(self, paths: Sequence[str]) -> list[dict[str, Any]]:
        return [r for r in await self.check_files(paths) if not r.get("ok")]

    # -- tools -------------------------------------------------------------------

    async def _run_tool(self, call: ToolCall, allowed: tuple[str, ...]) -> str:
        try:
            args = parse_call(call, allowed)
        except ToolCallError as exc:
            self.rejected_calls += 1
            return f"error: {exc}"
        try:
            if call.name == "bash":
                timeout = self.deadline.exec_timeout(args.get("timeout_sec"), self.exec_cap)
                result = await self.session.exec(args["command"], timeout)
                flags = (" [evaluator truncated output]" if result.get("truncated") else "") + \
                        (" [timed out]" if result.get("timed_out") else "")
                text = f"exit_code={result.get('exit_code')}{flags}\n{result.get('output', '')}"
                out = trim_output(text, self.config.trim_limit)
            elif call.name == "read_file":
                data = await self.session.read_file(args["path"])
                binary = describe_binary(args["path"], data)
                if binary:
                    out = binary
                else:
                    text = data.decode("utf-8", errors="replace")
                    offset = args.get("offset", 0)
                    limit = min(args.get("max_chars", self.config.result_chars), self.config.result_chars)
                    chunk = text[offset:offset + limit]
                    rest = len(text) - offset - len(chunk)
                    out = chunk + (f"\n[{rest} more characters; read again with offset={offset + len(chunk)}]"
                                   if rest > 0 else "")
            else:
                await self.session.write_file(args["path"], args["content"].encode("utf-8"),
                                              append=args.get("append", False))
                self.writes += 1
                self._note_write(resolve_path(args["path"], self.workdir))
                out = f"wrote {args['path']}"
        except self.task_errors as exc:
            self._tool_error(call.name, exc)
            return f"error: {exc}{path_hint(str(exc))}"
        self.tool_errors_in_row = 0
        return out

    def _survey_hold(self) -> str | None:
        """A reason to refuse the survey's plan and keep surveying; None accepts it (v1 never holds)."""
        return None

    def _tool_error(self, name: str, exc: BaseException) -> None:
        """Count a failed tool call; raise ContainerTrouble when failures in a row look like a broken container.

        A failed exec means the container could not run a command. A failed read or write is usually the
        model's path (a file used as a folder, a missing file), so those get FILE_ERROR_FACTOR times the room.
        """
        self.tool_errors_in_row += 1
        limit = self.config.max_consecutive_tool_errors * (1 if name == "bash" else FILE_ERROR_FACTOR)
        if self.tool_errors_in_row >= limit:
            raise ContainerTrouble(f"{self.tool_errors_in_row} tool calls failed in a row; last: {exc}") from exc

    # -- the finish gate ------------------------------------------------------

    async def gate(self, args: dict[str, Any]) -> str | None:
        """None when the finish may be accepted, else the reason to send back to the model."""
        declared = [resolve_path(p, self.contract.base_dir) for p in args.get("deliverables", [])]
        paths = sorted(set(self.contract.required_paths) | set(declared))
        if not paths:
            return "List every file or folder you produced for grading in `deliverables`."
        missing = await self._missing(paths)
        if missing:
            lines = "\n".join(f"- {r['path']}: {r.get('detail', 'missing')}" for r in missing)
            return f"Deliverable check failed:\n{lines}\nFix these files, then call finish again."
        if self.deadline.remaining() <= self.config.gate_cutoff_sec:
            self.notes.append("gate: self-check skipped near the deadline")
            return None
        command = args.get("self_check_command", "").strip()
        if not command:
            return "Give a self_check_command that re-checks the deliverables and exits non-zero on any failure."
        result = await self._exec(command, self.config.self_check_timeout_sec)
        self.last_self_check = trim_output(f"$ {command}\nexit_code={result.get('exit_code')}\n"
                                           f"{result.get('output', '')}", self.config.trim_limit)
        if result.get("timed_out") or result.get("exit_code") != 0:
            return (f"Self-check failed (exit code {result.get('exit_code')}"
                    f"{', timed out' if result.get('timed_out') else ''}):\n{self.last_self_check}\n"
                    "Fix the deliverables or the check, then call finish again.")
        register = args.get("register", "").strip()
        if not register and REGISTER_WORD.search(self.instruction) and not self.register_asked:
            self.register_asked = True
            return REGISTER_ASK
        if register and not self.register_pushback_done:
            audit = await self.audit_register(resolve_path(register, self.contract.base_dir))
            if audit and (audit.get("unquoted") or audit.get("uncovered")):
                self.register_pushback_done = True
                return trim_output(format_audit(audit), 2 * self.config.trim_limit) + \
                    "\nFix the register (and the design if a requirement is unmet), then call finish again."
        risks = [r for r in args.get("open_risks", []) if r.strip()] + admitted_risks(args.get("summary", ""))
        if risks and not self.risk_pushback_done:
            self.risk_pushback_done = True
            return RISK_PUSHBACK.format(risks="\n".join(f"- {r}" for r in dict.fromkeys(risks)))
        return None

    async def audit_register(self, path: str) -> dict[str, Any] | None:
        """Run the register audit in the container; None when it could not run."""
        result = await self._exec(build_python_command(REGISTER_AUDIT_SCRIPT, [path, self.contract.base_dir]), 300)
        audit = parse_audit_output(result.get("output", ""))
        if audit is None or audit.get("error"):
            self.notes.append(f"register audit skipped: {(audit or {}).get('error') or 'no result'}")
            return None
        return audit

    async def install_tools(self) -> None:
        """Put the register audit where the work prompt says it is; best effort."""
        try:
            await self.session.write_file(AUDIT_TOOL, REGISTER_AUDIT_SCRIPT.strip().encode("utf-8") + b"\n")
        except self.task_errors as exc:
            self.notes.append(f"tool install failed: {exc}")

    # -- loops ------------------------------------------------------------------

    async def _checkpoint(self, messages: list[dict[str, Any]]) -> None:
        """Deliverable-first: at fixed shares of the task time, demand the required files."""
        share = self.deadline.elapsed_share()
        due = [c for c in self.config.deliverable_checkpoints if share >= c and c not in self.fired_checkpoints]
        if not due:
            return
        self.fired_checkpoints.update(due)
        if self.contract.required_paths:
            try:
                missing = [r["path"] for r in await self._missing(self.contract.required_paths)]
            except self.task_errors as exc:
                self.notes.append(f"checkpoint skipped: {exc}")
                return
        else:
            missing = [] if self.writes else ["(the deliverables this task asks for)"]
        if missing:
            messages.append({"role": "user", "content": DELIVERABLE_NOW.format(missing=", ".join(missing))})

    async def _loop(self, messages: list[dict[str, Any]], tools: tuple[str, ...], phase: str,
                    phase_end: float = float("inf")) -> str:
        """Tool turns until finish is accepted (work) or a tool-free reply (survey, review)."""
        nudges = 0
        format_nudges = 0
        last_calls: Sequence[ToolCall] = ()
        while True:
            budget = self.tracker.over_budget()
            if budget or self.deadline.should_wrap_up(phase_end):
                if budget:
                    self.notes.append(budget)
                messages.append({"role": "user", "content": v0.WRAP_UP_MESSAGE})
                reply = await self._turn(messages, tools, "wrap_up")
                messages.append({"role": "assistant", "content": reply.text})
                return reply.text
            if phase == "work":
                await self._checkpoint(messages)
            try:
                reply = await self._turn(messages, tools, phase, last_calls)
            except CallDeadline as exc:
                self.notes.append(str(exc))
                if self.deadline.remaining() > self.config.final_reserve_sec:
                    phase_end = min(phase_end, self.deadline.clock())  # go straight to the wrap-up call
                    continue
                raise
            messages.append(v0.assistant_message(reply))
            if not reply.tool_calls and phase == "work":
                # Only in the work phase: a plain reply legitimately ends the survey and the review.
                found = text_tool_call(reply.text, self.tool_schemas, tools)
                if isinstance(found, ToolCall):
                    self.text_calls += 1
                    if found.name == "finish":
                        result, accepted_text = await self._finish(found, tools)
                    else:
                        result, accepted_text = await self._run_tool(found, tools), None
                    # Fed back as a user message: a tool_calls entry the model never sent would need a
                    # provider signature on some APIs.
                    messages.append({"role": "user", "content": TEXT_CALL_RAN.format(name=found.name, result=result)})
                    if accepted_text is not None:
                        return accepted_text
                    nudges = 0
                    continue
                if found is not None and format_nudges < MAX_FORMAT_NUDGES:
                    format_nudges += 1
                    messages.append({"role": "user", "content": TOOL_FORMAT_NUDGE.format(why=found)})
                    continue
            if not reply.tool_calls:
                if phase != "work" and reply.text.strip():
                    hold = self._survey_hold() if phase == "survey" else None
                    if hold:
                        messages.append({"role": "user", "content": hold})
                        continue
                    return reply.text
                nudges += 1
                if nudges > v0.MAX_NUDGES:
                    return reply.text
                nudge = CALL_FINISH if phase == "work" else v0.NUDGE_CONTINUE
                if not reply.text:
                    nudge = f"Your last reply was empty. {nudge}" if phase == "work" else v0.NUDGE_EMPTY
                messages.append({"role": "user", "content": nudge})
                continue
            nudges = 0
            accepted: str | None = None
            for call in reply.tool_calls:
                if call.name == "finish" and "finish" in tools:
                    result, accepted = await self._finish(call, tools)
                else:
                    result = await self._run_tool(call, tools)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
            self._attach(messages)
            if accepted is not None:
                return accepted
            last_calls = reply.tool_calls

    def _attach(self, messages: list[dict[str, Any]]) -> None:
        """Hook after a turn's tool results: add any follow-up message (v1 adds none)."""
        return None

    async def _finish(self, call: ToolCall, tools: tuple[str, ...]) -> tuple[str, str | None]:
        """Tool result for a finish call and the accepted summary (None while the gate refuses)."""
        try:
            args = parse_call(call, tools)
        except ToolCallError as exc:
            self.rejected_calls += 1
            return f"error: {exc}", None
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

    def _task_message(self, extra: str = "") -> str:
        return (f"Working directory: {self.workdir}\n\nTask:\n{self.instruction}\n\n{self.contract.text()}"
                + (f"\n\n{extra}" if extra else ""))

    async def _phases(self) -> None:
        survey = [{"role": "system", "content": SURVEY_PROMPT}, {"role": "user", "content": self._task_message()}]
        plan = await self._loop(survey, READ_ONLY_TOOLS, "survey", self.deadline.at(self.config.survey_share))
        await self.install_tools()
        work = [{"role": "system", "content": WORK_PROMPT},
                {"role": "user", "content": self._task_message(f"Your survey and plan:\n{plan}")}]
        work_end = self.deadline.at(self.config.work_share)
        self._set_summary(await self._loop(work, WORK_TOOLS, "work", work_end))
        for _ in range(self.config.max_review_rounds):
            if self.deadline.should_wrap_up(work_end) or self.tracker.over_budget():
                return
            review = [{"role": "system", "content": REVIEW_PROMPT},
                      {"role": "user", "content": self._task_message(
                          f"The engineer's summary:\n{self.summary}\n\nTheir last self-check:\n"
                          f"{self.last_self_check or '(none run)'}")}]
            verdict = await self._loop(review, READ_ONLY_TOOLS, "review", work_end)
            if not verdict.strip() or verdict.strip().upper().startswith("PASS"):
                return
            self.gate_rounds = 0
            work.append({"role": "user", "content": f"The checking engineer found:\n{verdict}\n\nFix these, re-run "
                                                    "your self-check, then call finish again."})
            self._set_summary(await self._loop(work, WORK_TOOLS, "work", work_end))

    # -- the end ------------------------------------------------------------------

    async def salvage(self) -> list[str]:
        """Write missing required deliverables when that is honest; returns the paths written."""
        written = []
        for result in await self._missing(self.contract.required_paths):
            path = result["path"]
            if path.endswith(".zip"):
                extra = [p for p in self.written if p != path]
                # Sweep the zip's folder only when it is a dedicated output folder; a project root holds inputs.
                folder = posixpath.dirname(path)
                walk = posixpath.basename(folder) == "output" and folder not in (self.contract.base_dir, self.workdir)
                args = [path, json.dumps(extra), "walk" if walk else "written-only"]
                out = await self._exec(build_python_command(SALVAGE_ZIP_SCRIPT, args), 60)
                line = next((ln for ln in out.get("output", "").splitlines() if ln.startswith("PLE_SALVAGE ")), "")
                if line and json.loads(line[len("PLE_SALVAGE "):]):
                    written.append(path)
            elif path.endswith((".md", ".txt")) and self.has_summary:  # only a summary the model wrote
                await self.session.write_file(path, self.summary.encode("utf-8"))
                written.append(path)
        if written:
            self.notes.append(f"salvaged: {', '.join(written)}")
            await self._safe_log(f"salvaged missing deliverables: {', '.join(written)}")
        return written

    async def finalize(self) -> None:
        """Last container work before done: salvage missing required files while requests are still served."""
        if self.finalized:
            return
        self.finalized = True
        if not self.contract.required_paths or self.deadline.remaining() < 20:
            return
        try:
            await self.salvage()
        except self.cancelled:
            self.notes.append("cancelled during finalize")
        except Exception as exc:  # noqa: BLE001 - finalize must never stop done from going out
            self.notes.append(f"finalize failed: {type(exc).__name__}: {exc}")

    async def run(self) -> str:
        """Survey, work behind the finish gate, review, finalize; always returns a summary."""
        try:
            await self._phases()
        except self.cancelled:
            self.notes.append("cancelled by the evaluator")
            return self.summary
        except (FatalModelError, OutOfTime, ContainerTrouble, CallDeadline) as exc:
            self.notes.append(f"model loop stopped: {exc}")
            await self._safe_log(f"model loop stopped: {exc}")
        except Exception as exc:  # noqa: BLE001 - the task must still end with done
            self.notes.append(f"harness error: {type(exc).__name__}: {exc}")
            await self._safe_log(f"harness error: {type(exc).__name__}: {exc}")
        await self.finalize()
        return self.summary


async def solve(session: Any, complete: Callable[[dict[str, Any]], Awaitable[ModelReply]],
                config: HarnessV1Config, **kwargs: Any) -> str:
    return await HarnessV1(session, complete, config, **kwargs).run()


def main() -> None:  # pragma: no cover - needs the kit's taskbridge.py and the evaluator proxy
    import taskbridge  # copied from data/kit/sample_submissions into the submission repo

    base = v0.HarnessConfig.from_env()
    config = HarnessV1Config(**{f: getattr(base, f) for f in base.__dataclass_fields__})
    client = v0.OpenAIChatClient()

    async def handler(session: Any) -> str:
        return await solve(session, client.complete, config, sleep=asyncio.sleep, clock=time.monotonic,
                           cancelled=(taskbridge.Cancelled,), task_errors=(taskbridge.TaskError,))

    taskbridge.run(handler)


if __name__ == "__main__":  # pragma: no cover
    main()

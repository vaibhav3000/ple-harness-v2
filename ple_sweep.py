"""Phase-0 workspace sweep: file inventory plus a regex obligation sweep. Standard library only.

Runs inside the task container before the first model turn and writes two files to OUT_DIR:

    WORKSPACE_MANIFEST.json  every file: path, size, kind, sha256, pages or sheets, text length
    obligations.json         candidate obligations: id, file, page, line, text, families, rank

    python3 ple_sweep.py OUT_DIR ROOT [ROOT ...]     prints one 'PLE_SWEEP {summary}' line

Nothing here knows any task: families come from a generic engineering lexicon, and ranking puts
short project documents ahead of long reference codes (whose tables of contents and boilerplate
"must" sentences would otherwise swamp the list).
"""

from __future__ import annotations

import email
import email.policy
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

MAX_FILE_BYTES = 60_000_000
MAX_OBLIGATIONS = 400
MAX_PDF_PAGES = 300  # long reference codes rank last anyway; this bounds extraction time
SWEEP_BUDGET_SEC = 200.0  # past this, files are inventoried without text extraction
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "site-packages", ".cache"}
TEXT_EXT = (".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".html", ".xml")
OBLIGATION = re.compile(
    r"\b(shall|must|required|requires|minimum|maximum|min\.|max\.|not exceed|not to exceed|not less than|"
    r"at least|at most|no more than|no less than|tolerance|per code|in accordance with|limited to|"
    r"shall not|prohibited|permitted)\b|<=|>=|\u2264|\u2265",  # re reads \uXXXX; the file stays ASCII
    re.I,
)
NUMBER = re.compile(r"\d")
# Generic engineering families: a keyword lexicon, not any task's grader families.
FAMILIES: dict[str, tuple[str, ...]] = {
    "clearance_geometry": ("clearance", "headroom", "setback", "buffer", "separation", "offset", "distance",
                           "clear width", "envelope", "elevation"),
    "capacity_strength": ("capacity", "strength", "stress", "shear", "moment", "bearing", "utilization",
                          "utilisation", "demand", "resistance", "buckling", "anchorage"),
    "loads": ("load", "wind", "seismic", "snow", "dead load", "live load", "pressure", "surcharge", "impact"),
    "serviceability": ("deflection", "drift", "vibration", "settlement", "displacement", "crack"),
    "spacing_count": ("spacing", "pitch", "on center", "on centre", "number of", "quantity", "count", "per panel"),
    "cost_budget": ("cost", "price", "budget", "cap", "rate", "$", "estimate", "allowance"),
    "schedule": ("days", "weeks", "schedule", "lead time", "deadline", "duration", "milestone"),
    "electrical": ("voltage", "current", "ampacity", "kva", "short-circuit", "short circuit", "breaker",
                   "feeder", "conductor", "grounding", "earthing", "transformer", "panel"),
    "thermal_fluid": ("flow", "velocity", "pressure drop", "temperature", "cooling", "gpm", "head loss",
                      "insulation", "airflow", "cfm"),
    "fire_life_safety": ("sprinkler", "fire", "egress", "rating", "smoke", "nfpa"),
    "format_deliverable": ("format", "sheet", "column", "file", "deliverable", "template", "layer", "schema",
                           "submit", "submission", "register"),
    "code_reference": ("code", "standard", "clause", "section", "specification", "astm", "asce", "ibc"),
}


def classify(text: str) -> list[str]:
    low = text.lower()
    return [fam for fam, words in FAMILIES.items() if any(w in low for w in words)]


def _pdf_pages(path: Path) -> list[str]:
    """Page texts via pdftotext (form feeds), then pymupdf, then pdfplumber; [] when none is available."""
    if shutil.which("pdftotext"):
        try:
            out = subprocess.run(["pdftotext", "-layout", "-l", str(MAX_PDF_PAGES), str(path), "-"],
                                 capture_output=True, timeout=60, check=False).stdout.decode("utf-8", "replace")
            if out.strip():
                return out.split("\f")
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        import fitz  # type: ignore

        with fitz.open(path) as doc:
            return [doc[i].get_text() for i in range(min(len(doc), MAX_PDF_PAGES))]
    except Exception:  # noqa: BLE001 - optional extractor
        pass
    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(path) as pdf:
            return [page.extract_text() or "" for page in pdf.pages[:MAX_PDF_PAGES]]
    except Exception:  # noqa: BLE001 - optional extractor
        return []


def _xml(fragment: str) -> str:
    return re.sub(r"<[^>]+>", " ", fragment).replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")


def _office_text(path: Path) -> tuple[list[str], dict[str, Any]]:
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if "word/document.xml" in names:
            body = z.read("word/document.xml").decode("utf-8", "replace")
            return ["\n".join(_xml(p) for p in re.findall(r"<w:p\b.*?</w:p>", body, re.S))], {}
        if "xl/workbook.xml" in names:
            wb = z.read("xl/workbook.xml").decode("utf-8", "replace")
            sheets = re.findall(r'<sheet\b[^>]*name="([^"]*)"', wb)
            shared = []
            if "xl/sharedStrings.xml" in names:
                shared = [_xml(s) for s in re.findall(r"<si>(.*?)</si>",
                                                       z.read("xl/sharedStrings.xml").decode("utf-8", "replace"), re.S)]
            inline = [_xml(t) for n in sorted(names) if re.match(r"xl/worksheets/sheet\d+\.xml$", n)
                      for t in re.findall(r"<is>(.*?)</is>", z.read(n).decode("utf-8", "replace"), re.S)]
            return ["\n".join(shared + inline)], {"sheets": sheets}
        if "ppt/presentation.xml" in names:
            slides = sorted(n for n in names if re.match(r"ppt/slides/slide\d+\.xml$", n))
            return [_xml(z.read(s).decode("utf-8", "replace")) for s in slides], {"slides": len(slides)}
    return [], {}


def _text_pages(path: Path) -> tuple[list[str], dict[str, Any]]:
    ext = path.suffix.lower()
    try:
        if ext == ".pdf":
            pages = _pdf_pages(path)
            return pages, {"pages": len(pages)}
        if ext in (".docx", ".xlsx", ".xlsm", ".pptx"):
            return _office_text(path)
        if ext == ".dxf":
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            texts = [v for c, v in zip(lines[0::2], lines[1::2]) if c.strip() in ("1", "3")]
            layers = sorted({v.strip() for c, v in zip(lines[0::2], lines[1::2]) if c.strip() == "8"})
            return ["\n".join(texts)], {"layers": layers[:50]}
        if ext == ".ifc":
            head = path.open("rb").read(4096).decode("utf-8", "replace")
            schema = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']+)'", head)
            return [], {"schema": schema.group(1) if schema else None}
        if ext == ".eml":
            msg = email.message_from_bytes(path.read_bytes(), policy=email.policy.default)
            body = msg.get_body(preferencelist=("plain", "html"))
            text = f"Subject: {msg['subject']}\nFrom: {msg['from']}\n" + (body.get_content() if body else "")
            return [text], {"subject": str(msg["subject"] or "")[:200]}
        if ext in (".html", ".htm", ".xml"):
            return [_xml(path.read_text(encoding="utf-8", errors="replace"))], {}
        if ext in TEXT_EXT or ext in (".py", ".sh", ".toml", ".ini", ".cfg"):
            return [path.read_text(encoding="utf-8", errors="replace")], {}
    except (OSError, zipfile.BadZipFile, ValueError, KeyError) as exc:
        return [], {"error": f"{type(exc).__name__}: {exc}"[:200]}
    return [], {}


def sweep(roots: list[str], budget_sec: float = SWEEP_BUDGET_SEC) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    files, obligations = [], []
    seen: set[str] = set()
    start = time.monotonic()
    for root in roots:
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
            for name in sorted(filenames):
                path = Path(dirpath) / name
                real = os.path.realpath(path)
                if real in seen or not path.is_file():
                    continue
                seen.add(real)
                size = path.stat().st_size
                entry: dict[str, Any] = {"path": str(path), "size": size, "kind": path.suffix.lower().lstrip(".")}
                if time.monotonic() - start > budget_sec:
                    entry["skipped"] = "sweep time budget spent"
                elif size <= MAX_FILE_BYTES:
                    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
                    pages, meta = _text_pages(path)
                    entry.update(meta)
                    entry["text_chars"] = sum(len(p) for p in pages)
                    for page_no, page in enumerate(pages, start=1):
                        for line_no, line in enumerate(page.splitlines(), start=1):
                            text = " ".join(line.split())
                            if 15 <= len(text) <= 400 and OBLIGATION.search(text) and "....." not in text:
                                obligations.append({"file": str(path), "page": page_no if len(pages) > 1 else None,
                                                    "line": line_no, "text": text, "families": classify(text),
                                                    "has_number": bool(NUMBER.search(text)),
                                                    "doc_chars": entry["text_chars"]})
                files.append(entry)
    # Short project documents first, numeric obligations before prose, then document order.
    obligations.sort(key=lambda o: (o["doc_chars"], not o["has_number"], o["file"], o["page"] or 0, o["line"]))
    for k, o in enumerate(obligations[:MAX_OBLIGATIONS], start=1):
        o["id"] = f"O-{k:04d}"
        o["rank"] = k
    manifest = {"files": files, "roots": roots, "file_count": len(files),
                "obligation_count": len(obligations), "mcp": []}
    return manifest, obligations[:MAX_OBLIGATIONS]


def main(argv: list[str]) -> int:
    out_dir, roots = Path(argv[0]), argv[1:]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, obligations = sweep(roots)
    (out_dir / "WORKSPACE_MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (out_dir / "obligations.json").write_text(json.dumps(obligations, indent=1), encoding="utf-8")
    fams: dict[str, int] = {}
    for o in obligations:
        for f in o["families"]:
            fams[f] = fams.get(f, 0) + 1
    print("PLE_SWEEP " + json.dumps({"files": manifest["file_count"], "obligations": len(obligations),
                                     "found": manifest["obligation_count"], "families": fams}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

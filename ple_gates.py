"""Deterministic pre-finish checkers for PLE deliverables. Standard library only.

The same file runs harness-side (imported) and inside any task image (shipped to
/tmp/ple_tools/ple_gates.py). The harness runs it as `python3 ple_gates.py SPEC.json`;
the model can run it with no arguments (or with deliverable paths) for a PASS/FAIL
checklist. Every check is fail-closed: a claim with no evidence is a failure, not a pass.

    register  every ledger constraint maps to a deliverable row or cell with a verdict
    units     numeric predicates carry compatible units on both sides; verdicts match numbers
    formulas  workbook cells hold no #REF!/#DIV/0!-style errors and no uncalculated formulas
    content   deliverables hold real content: schedule sheets have data rows (beyond their
              template), registers are not empty, documents, PDFs and drawings are not stubs
    reconcile one labelled quantity has one value across artifacts and the closing summary
    geometry  no solid overlaps another beyond tolerance (same service included), clearances,
              one connected network per service
    text      graded outputs hold no placeholders (TBD, TODO, None, NaN) or hedges

Geometry input is a neutral JSON (axis-aligned boxes per element; see `check_geometry`).
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import os
import re
import sys
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FAIL, WARN = "fail", "warn"
TEXT_EXT = (".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".html", ".xml", ".py")
DOC_EXT = (".docx", ".xlsx", ".xlsm", ".dxf", ".pdf") + TEXT_EXT
DRIFT_TOL = 0.005
VERDICT = re.compile(r"\b(PASS|FAIL|OK|NG|COMPLIES|COMPLIANT|SATISFIED|NOT SATISFIED|EXCEEDS)\b", re.I)
PLACEHOLDER = re.compile(r"\b(TBD|TBC|TODO|FIXME|XXX|lorem ipsum|placeholder|to be determined|to be confirmed)\b|\?\?\?",
                         re.I)
NULL_CELL = re.compile(r"^\s*(None|null|NaN|nan|#N/A|undefined|[-+]?(?:inf|Inf|INF|infinity|Infinity))\s*$")
HEDGE = re.compile(
    r"\bif the (grader|checker|check|checks|reviewer|metric|intended|stricter)\b|\b(would|could|might|may) (still )?fail\b|"
    r"\b(check|gate|test) fails\b|\bnot sure\b|\bunsure\b|\bI (guessed|assumed|could not confirm|couldn't confirm)\b|"
    r"\b(a|my|the) guess\b|\bdepends on how\b|\bthe risk (is|that)\b",
    re.I,
)
# HEDGE finds any caveat. Only some caveats block finish:
# - always FAIL: an admitted violation, or work that was not done or not verified;
# - FAIL unless the same line says the design still passes: an admitted conditional failure.
# Every other caveat (assumptions, conventions, credit or cost trade-offs, list headers) is a WARN.
_IN_SENTENCE = r"(?:[^.;]|\.(?=\d))"  # any character short of a sentence break; a decimal point is not one
HEDGE_UNVERIFIED = re.compile(
    rf"\b(over|above|exceeds?|exceeding|beyond) the {_IN_SENTENCE}{{0,40}}\b(limit|maximum|allowable)\b|"
    r"\bnot (been )?(checked|verified|modell?ed|tested|confirmed|analy[sz]ed)\b|\bunverified\b|\bunchecked\b|"
    r"\b(could not|couldn't|did not|didn't|cannot|can't) (confirm|verify|check|test)\b|\bskipped\b|"
    r"\bwithout (checking|verifying|confirming)\b|"
    rf"\bassum\w*\b{_IN_SENTENCE}{{0,80}}\b(does not|doesn't|do not|don't|not) apply\b|\bis exempt\b|\bdepends on how\b",
    re.I,
)
HEDGE_CONDITIONAL = re.compile(
    r"\b(would|could|might|may|will) (still )?fail\b|\b(check|gate|test|rule|requirement)s? fails?\b|"
    rf"\bif the (grader|checker|reviewer|intended|stricter|metric)\b{_IN_SENTENCE}{{0,160}}"
    r"\b(should be|is wrong|are wrong|would be wrong|is not met|are not met|violat\w*)\b",
    re.I,
)
PASSES_EITHER_WAY = re.compile(r"\bstill pass(es)?\b|\bpass(es)? (either|both) ways?\b|\bpass(es)? under (both|either|any) reading", re.I)
OPTIONAL_SCOPE = re.compile(r"\boptional\b|\bnot required\b|\bout of scope\b|\boutside (the|this) scope\b", re.I)
SELF_CHECK_WORDING = re.compile(r"\b(if|when|whenever|unless|until) (any|a|one|each) (check|gate|test|assertion)s? fails?\b", re.I)
XLSX_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!", "#SPILL!", "#CALC!")


def hedge_severity(line: str, deliverable: bool = False) -> str | None:
    """FAIL for a caveat that admits unverified work or a possible failure, WARN for a benign caveat, else None.

    `deliverable` marks a row of a delivered file. Deliverables are often specifications or registers full
    of requirement language ("shall not exceed the maximum"), so a row counts only when the plain caveat
    detector (first-person or conditional wording) fires as well; summary lines are the agent's own voice.
    """
    text = SELF_CHECK_WORDING.sub(" ", line)  # "exits 1 if any check fails" describes a self-check, not a risk
    if deliverable and not HEDGE.search(text):
        return None
    header = text.strip().rstrip("*").rstrip().endswith(":")  # a list header; its items carry the content
    if HEDGE_UNVERIFIED.search(text) and not OPTIONAL_SCOPE.search(text):
        return FAIL
    if HEDGE_CONDITIONAL.search(text) and not PASSES_EITHER_WAY.search(text) and not header:
        return FAIL
    if HEDGE.search(text) or HEDGE_CONDITIONAL.search(text) or HEDGE_UNVERIFIED.search(text):
        return WARN
    return None


@dataclass
class Finding:
    check: str
    code: str
    severity: str
    message: str
    ref: str = ""

    def ticket(self) -> str:
        return f"[{self.check}:{self.code}] {self.message}" + (f" ({self.ref})" if self.ref else "")


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)

    def add(self, check: str, code: str, severity: str, message: str, ref: str = "") -> None:
        self.findings.append(Finding(check, code, severity, message[:400], ref[:200]))

    @property
    def red(self) -> bool:
        return any(f.severity == FAIL for f in self.findings)

    def failing_ids(self) -> list[str]:
        return sorted({f"{f.check}:{f.code}:{f.ref}" for f in self.findings if f.severity == FAIL})

    def fingerprint(self) -> str:
        return hashlib.sha256("\n".join(self.failing_ids()).encode()).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {"red": self.red, "fingerprint": self.fingerprint(), "findings": [asdict(f) for f in self.findings]}


# ---------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------


@dataclass
class Cell:
    ref: str
    value: str | None  # cached value as text (shared strings resolved)
    formula: str | None = None
    kind: str = "n"  # n, s, str, inlineStr, b, e


def _col_row(ref: str) -> tuple[int, int]:
    m = re.match(r"([A-Z]+)(\d+)", ref)
    col = 0
    for ch in m.group(1):
        col = col * 26 + ord(ch) - 64
    return col, int(m.group(2))


def _xml_text(fragment: str) -> str:
    return re.sub(r"<[^>]+>", "", fragment).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")


def read_xlsx(data: bytes) -> dict[str, list[Cell]]:
    """{sheet name: cells} from xlsx bytes, keeping formulas, cached values and error types."""
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = z.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            body = z.read("xl/sharedStrings.xml").decode("utf-8", "replace")
            shared = [_xml_text(si) for si in re.findall(r"<si>(.*?)</si>", body, re.S)]
        targets = {}
        if "xl/_rels/workbook.xml.rels" in names:
            rels = z.read("xl/_rels/workbook.xml.rels").decode("utf-8", "replace")
            for attrs in re.findall(r"<Relationship\b([^>]*)>", rels):  # attribute order varies (openpyxl: Target first)
                rid, target = re.search(r'\bId="([^"]+)"', attrs), re.search(r'\bTarget="([^"]+)"', attrs)
                if rid and target:
                    targets[rid.group(1)] = "xl/" + target.group(1).lstrip("/").removeprefix("xl/")
        order = []
        if "xl/workbook.xml" in names:
            wb = z.read("xl/workbook.xml").decode("utf-8", "replace")
            for attrs in re.findall(r"<sheet\b([^>]*)/?>", wb):
                name = re.search(r'name="([^"]*)"', attrs)
                rid = re.search(r'r:id="([^"]*)"', attrs)
                if name and rid and rid.group(1) in targets:
                    order.append((name.group(1), targets[rid.group(1)]))
        if not order:
            order = [(n.split("/")[-1][:-4], n) for n in sorted(names) if re.match(r"xl/worksheets/sheet\d+\.xml$", n)]
        sheets = {}
        for name, path in order:
            if path not in names:
                continue
            body = z.read(path).decode("utf-8", "replace")
            cells = []
            for attrs, inner in re.findall(r"<c\b([^>]*?)(?:/>|>(.*?)</c>)", body, re.S):
                ref = re.search(r'r="([A-Z]+\d+)"', attrs)
                if not ref:
                    continue
                kind_m = re.search(r't="(\w+)"', attrs)
                kind = kind_m.group(1) if kind_m else "n"
                v = re.search(r"<v>(.*?)</v>", inner or "", re.S)
                f = re.search(r"<f[^>]*>(.*?)</f>", inner or "", re.S)
                value = _xml_text(v.group(1)) if v else None
                if kind == "s" and value is not None:
                    value = shared[int(value)] if value.isdigit() and int(value) < len(shared) else value
                elif kind == "inlineStr":
                    value = _xml_text(inner or "")
                cells.append(Cell(ref.group(1), value, _xml_text(f.group(1)) if f else None, kind))
            sheets[name] = cells
        return sheets


def read_docx(data: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        body = z.read("word/document.xml").decode("utf-8", "replace") if "word/document.xml" in z.namelist() else ""
    return "\n".join(_xml_text(p) for p in re.findall(r"<w:p\b.*?</w:p>", body, re.S))


def read_dxf_text(data: bytes) -> str:
    """TEXT, MTEXT and ATTRIB strings of an ASCII DXF (group codes 1 and 3)."""
    lines = data.decode("utf-8", "replace").splitlines()
    out, in_text = [], False
    for code, value in zip(lines[0::2], lines[1::2]):
        code = code.strip()
        if code == "0":
            in_text = value.strip() in ("TEXT", "MTEXT", "ATTRIB", "ATTDEF")
        elif in_text and code in ("1", "3"):
            out.append(re.sub(r"\\[A-Za-z][^;]*;|[{}]", "", value))
    return "\n".join(out)


def dxf_entities(data: bytes) -> tuple[int, int]:
    """(entities, text entities) in the ENTITIES section of an ASCII DXF."""
    lines = data.decode("utf-8", "replace").splitlines()
    count = texts = 0
    in_entities = section_name_next = False
    for code, value in zip(lines[0::2], lines[1::2]):
        code, value = code.strip(), value.strip()
        if code == "0" and value == "SECTION":
            section_name_next = True
        elif section_name_next and code == "2":
            in_entities, section_name_next = value == "ENTITIES", False
        elif code == "0" and value == "ENDSEC":
            in_entities = False
        elif in_entities and code == "0":
            count += 1
            texts += value in ("TEXT", "MTEXT", "ATTRIB")
    return count, texts


_PDF_STREAM = re.compile(rb"(?<!end)stream\r?\n")
_PDF_TEXT_BLOCK = re.compile(rb"\bBT\b(.*?)\bET\b", re.S)
_PDF_STRING = re.compile(rb"\(((?:\\.|[^\\()])*)\)|<([0-9A-Fa-f\s]+)>", re.S)
_PDF_ESCAPES = {b"n": b"\n", b"r": b"\r", b"t": b"\t", b"b": b"", b"f": b"", b"\n": b"", b"\r": b""}


def _pdf_unescape(literal: bytes) -> bytes:
    def one(m: re.Match[bytes]) -> bytes:
        seq = m.group(1)
        return bytes([int(seq, 8) & 255]) if seq[:1].isdigit() else _PDF_ESCAPES.get(seq, seq)

    return re.sub(rb"\\([0-7]{1,3}|.)", one, literal, flags=re.S)


_PDF_FILTER = re.compile(rb"/Filter\s*(\[[^\]]*\]|/\w+)")


def _pdf_decode(header: bytes, body: bytes) -> bytes | None:
    """The stream body after its filters (Flate, ASCII85, ASCIIHex, in order); None for any other filter."""
    m = _PDF_FILTER.search(header)
    for name in re.findall(rb"/(\w+)", m.group(1)) if m else []:
        if name in (b"FlateDecode", b"Fl"):
            body = zlib.decompressobj().decompress(body)
        elif name in (b"ASCII85Decode", b"A85"):
            body = base64.a85decode(body.strip().removeprefix(b"<~").split(b"~>")[0], ignorechars=b" \t\r\n\x0b\x0c")
        elif name in (b"ASCIIHexDecode", b"AHx"):
            digits = re.sub(rb"[^0-9A-Fa-f]", b"", body.split(b">")[0])
            body = bytes.fromhex((digits + b"0" * (len(digits) % 2)).decode())
        else:
            return None  # images and other encodings hold no text we can read
    return body


def read_pdf_text(data: bytes) -> str:
    """Approximate text of a PDF's page streams (plain, Flate, ASCII85): enough to tell a stub from a report.

    Glyph-coded (CID) strings come out as stand-in characters, so the length is right and the words are not.
    """
    blocks = []
    for m in _PDF_STREAM.finditer(data):
        end = data.find(b"endstream", m.end())
        if end < 0:
            break
        header = data[max(data.rfind(b"obj", 0, m.start()), 0):m.start()]
        try:
            body = _pdf_decode(header, data[m.end():end])
        except (zlib.error, ValueError):  # binascii.Error is a ValueError
            continue
        if body is None:
            continue
        for block in _PDF_TEXT_BLOCK.findall(body):
            parts = []
            for literal, hexa in _PDF_STRING.findall(block):
                if hexa:
                    digits = re.sub(rb"\s", b"", hexa)
                    parts.append("." * (len(digits) // (4 if len(digits) % 4 == 0 else 2)))
                else:
                    parts.append(_pdf_unescape(literal).decode("latin-1"))
            blocks.append("".join(parts))
    return "\n".join(b for b in blocks if b.strip())


@dataclass
class Artifact:
    name: str
    data: bytes

    @property
    def ext(self) -> str:
        return Path(self.name.split("::")[-1]).suffix.lower()

    def text(self) -> str:
        if self.ext in (".xlsx", ".xlsm"):
            return "\n".join(f"{s}!{c.ref}: {c.value}" for s, cells in read_xlsx(self.data).items()
                             for c in cells if c.value not in (None, ""))
        if self.ext == ".docx":
            return read_docx(self.data)
        if self.ext == ".dxf":
            return read_dxf_text(self.data)
        if self.ext == ".pdf":
            return read_pdf_text(self.data)
        return self.data.decode("utf-8", "replace")

    def rows(self) -> list[tuple[str, list[str]]]:
        """(locator, cell texts) per table row; text files give one row per line."""
        if self.ext in (".xlsx", ".xlsm"):
            out = []
            for sheet, cells in read_xlsx(self.data).items():
                grid: dict[int, dict[int, str]] = {}
                for c in cells:
                    col, row = _col_row(c.ref)
                    grid.setdefault(row, {})[col] = "" if c.value is None else c.value
                for row in sorted(grid):
                    cols = grid[row]
                    out.append((f"{sheet}!{row}", [cols.get(i, "") for i in range(1, max(cols) + 1)]))
            return out
        if self.ext == ".csv":
            return [(f"line {i}", r) for i, r in enumerate(csv.reader(io.StringIO(self.text())), start=1)]
        return [(f"line {i}", [line]) for i, line in enumerate(self.text().splitlines(), start=1)]


def load_artifacts(paths: list[str]) -> list[Artifact]:
    """Readable deliverables; zip archives are expanded into their members."""
    out = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            out += load_artifacts([str(q) for q in sorted(path.rglob("*")) if q.is_file()])
            continue
        if not path.is_file():
            continue
        data = path.read_bytes()
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for info in z.infolist():
                    if not info.is_dir() and Path(info.filename).suffix.lower() in DOC_EXT:
                        out.append(Artifact(f"{p}::{info.filename}", z.read(info)))
        elif path.suffix.lower() in DOC_EXT:
            out.append(Artifact(str(p), data))
    return out


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------

# dimension vector: (length, mass, time, current, money)
_L, _M, _T, _I, _D = (1, 0, 0, 0, 0), (0, 1, 0, 0, 0), (0, 0, 1, 0, 0), (0, 0, 0, 1, 0), (0, 0, 0, 0, 1)
_NONE = (0, 0, 0, 0, 0)


def _dim(*parts: tuple[tuple[int, ...], int]) -> tuple[int, ...]:
    return tuple(sum(d[i] * p for d, p in parts) for i in range(5))


_FORCE = _dim((_M, 1), (_L, 1), (_T, -2))
_PRESSURE = _dim((_FORCE, 1), (_L, -2))
_POWER = _dim((_FORCE, 1), (_L, 1), (_T, -1))
_LBF, _FT, _IN = 4.4482216152605, 0.3048, 0.0254
UNITS: dict[str, tuple[float, tuple[int, ...]]] = {
    "mm": (1e-3, _L), "cm": (1e-2, _L), "m": (1.0, _L), "km": (1e3, _L), "in": (_IN, _L), "inch": (_IN, _L),
    "inches": (_IN, _L), "ft": (_FT, _L), "feet": (_FT, _L), "yd": (0.9144, _L), "mi": (1609.344, _L),
    "mm2": (1e-6, _dim((_L, 2))), "m2": (1.0, _dim((_L, 2))), "in2": (_IN ** 2, _dim((_L, 2))),
    "ft2": (_FT ** 2, _dim((_L, 2))), "sf": (_FT ** 2, _dim((_L, 2))), "sqft": (_FT ** 2, _dim((_L, 2))),
    "m3": (1.0, _dim((_L, 3))), "ft3": (_FT ** 3, _dim((_L, 3))), "l": (1e-3, _dim((_L, 3))),
    "gal": (3.785411784e-3, _dim((_L, 3))), "kg": (1.0, _M), "g": (1e-3, _M), "lbm": (0.45359237, _M),
    "s": (1.0, _T), "sec": (1.0, _T), "min": (60.0, _T), "h": (3600.0, _T), "hr": (3600.0, _T),
    "day": (86400.0, _T), "days": (86400.0, _T), "yr": (3.15576e7, _T), "years": (3.15576e7, _T),
    "n": (1.0, _FORCE), "kn": (1e3, _FORCE), "mn": (1e6, _FORCE), "lb": (_LBF, _FORCE), "lbf": (_LBF, _FORCE),
    "lbs": (_LBF, _FORCE), "kip": (1e3 * _LBF, _FORCE), "kips": (1e3 * _LBF, _FORCE),
    "pa": (1.0, _PRESSURE), "kpa": (1e3, _PRESSURE), "mpa": (1e6, _PRESSURE), "gpa": (1e9, _PRESSURE),
    "psi": (_LBF / _IN ** 2, _PRESSURE), "ksi": (1e3 * _LBF / _IN ** 2, _PRESSURE),
    "psf": (_LBF / _FT ** 2, _PRESSURE), "ksf": (1e3 * _LBF / _FT ** 2, _PRESSURE), "bar": (1e5, _PRESSURE),
    "plf": (_LBF / _FT, _dim((_FORCE, 1), (_L, -1))), "klf": (1e3 * _LBF / _FT, _dim((_FORCE, 1), (_L, -1))),
    "kn/m": (1e3, _dim((_FORCE, 1), (_L, -1))), "n/mm": (1e3, _dim((_FORCE, 1), (_L, -1))),
    "n-m": (1.0, _dim((_FORCE, 1), (_L, 1))), "kn-m": (1e3, _dim((_FORCE, 1), (_L, 1))),
    "kip-ft": (1e3 * _LBF * _FT, _dim((_FORCE, 1), (_L, 1))), "lb-ft": (_LBF * _FT, _dim((_FORCE, 1), (_L, 1))),
    "kip-in": (1e3 * _LBF * _IN, _dim((_FORCE, 1), (_L, 1))),
    "w": (1.0, _POWER), "kw": (1e3, _POWER), "mw": (1e6, _POWER), "hp": (745.69987, _POWER),
    "va": (1.0, _POWER), "kva": (1e3, _POWER), "mva": (1e6, _POWER),
    "a": (1.0, _I), "ka": (1e3, _I), "v": (1.0, _dim((_POWER, 1), (_I, -1))), "kv": (1e3, _dim((_POWER, 1), (_I, -1))),
    "$": (1.0, _D), "usd": (1.0, _D), "%": (0.01, _NONE), "percent": (0.01, _NONE), "deg": (1.0, _NONE),
    "1": (1.0, _NONE), "ratio": (1.0, _NONE),
}
MONEY_SCALE = {"": 1.0, "usd": 1.0, "k": 1e3, "m": 1e6, "mm": 1e6, "mil": 1e6, "million": 1e6, "b": 1e9,
               "bn": 1e9, "billion": 1e9}
_NUM = r"[-+]?\d[\d,]*\.?\d*(?:[eE][-+]?\d+)?|[-+]?\.\d+"
QUANTITY = re.compile(rf"^\s*(\$)?\s*({_NUM})\s*([A-Za-z$%/\-^0-9.\u00b2\u00b3\u00b0\u00b7]*)\s*$")


def _unit_key(unit: str) -> str:
    u = unit.strip().lower().replace("\u00b7", "-").replace("*", "-").replace("^", "").replace(" ", "")
    u = u.replace("\u00b2", "2").replace("\u00b3", "3").replace("\u00b0", "deg")
    return {"k": "kip", "sq.ft": "sqft", "sq-ft": "sqft", "lbs/ft": "plf", "lb/ft": "plf", "kn.m": "kn-m",
            "knm": "kn-m", "ft-kip": "kip-ft", "ft-lb": "lb-ft", "nm": "n-m"}.get(u, u)


_INLINE_QUANTITY = re.compile(rf"\$\s*(?:{_NUM})\s*[A-Za-z]*|(?:{_NUM})\s*[A-Za-z%/\-^][A-Za-z0-9%/\-^.]*")


def has_quantity(text: str) -> bool:
    """True when the text holds a number with a known unit ('600 mm', '$2.0M'); bare clause numbers do not count."""
    return any(parse_quantity(m.group(0).strip().rstrip(".,;:")) for m in _INLINE_QUANTITY.finditer(text))


def parse_quantity(text: str) -> tuple[float, tuple[int, ...]] | None:
    """SI value and dimension of '12.5 kN/m', '$1,200', '3.5%'; None when the unit is unknown or missing."""
    m = QUANTITY.match(str(text))
    if not m:
        return None
    dollar, number, unit = m.groups()
    value = float(number.replace(",", ""))
    if dollar:  # '$2.0M' is two million dollars, not 2.0 metres
        scale = MONEY_SCALE.get(unit.strip().lower())
        return None if scale is None else (value * scale, _D)
    key = _unit_key(unit)
    if key not in UNITS:
        return None
    factor, dim = UNITS[key]
    return value * factor, dim


# ---------------------------------------------------------------------------
# checkers
# ---------------------------------------------------------------------------

LEDGER_FIELDS = ("id", "family", "binding", "source_span", "predicate", "unit", "deliverable_target",
                 "verifier_type", "status", "evidence")
PREDICATES = {"<=": lambda a, b: a <= b, "<": lambda a, b: a < b, ">=": lambda a, b: a >= b,
              ">": lambda a, b: a > b, "==": lambda a, b: math.isclose(a, b, rel_tol=1e-6)}


def _resolve_target(target: str, artifacts: list[Artifact]) -> tuple[Artifact | None, str]:
    """'<file or zip::member>#<locator>' -> (artifact, locator); file matched by suffix."""
    path, _, locator = target.partition("#")
    path = path.strip().replace("\\", "/")
    hits = [a for a in artifacts if a.name.replace("\\", "/").endswith(path)] if path else []
    return (min(hits, key=lambda a: len(a.name)) if hits else None), locator.strip()


def _row_for(artifact: Artifact, locator: str, req_id: str) -> tuple[str, list[str]] | None:
    rows = artifact.rows()
    if locator.startswith("row:"):
        needle = locator[4:].strip()
        return next(((loc, r) for loc, r in rows if any(needle == c.strip() for c in r)), None)
    if "!" in locator and re.match(r".+![A-Z]+\d+$", locator):
        sheet, ref = locator.rsplit("!", 1)
        _, row_no = _col_row(ref)
        return next(((loc, r) for loc, r in rows if loc == f"{sheet}!{row_no}"), None)
    if locator.startswith("text:"):
        needle = locator[5:].strip().lower()
        return next(((loc, r) for loc, r in rows if needle in " ".join(r).lower()), None)
    return next(((loc, r) for loc, r in rows if any(req_id == c.strip() for c in r)), None)


def check_register(ledger: list[dict[str, Any]], artifacts: list[Artifact], report: Report,
                   source_files: int | None = None) -> None:
    """Every constraint: complete ledger fields, a decided status, and a deliverable row with a verdict.

    An empty ledger fails closed, except when the workspace sweep found no source files (source_files == 0):
    with no documents there is nothing to derive constraints from, so it only warns."""
    if not ledger and source_files == 0:
        report.add("register", "empty_ledger", WARN, "the constraint ledger has no rows; the workspace has no "
                   "source files to take constraints from")
    elif not ledger:
        report.add("register", "empty_ledger", FAIL, "the constraint ledger has no rows")
    for row in ledger:
        rid = str(row.get("id", "?"))
        missing = [f for f in LEDGER_FIELDS if row.get(f) in (None, "", [], {})]
        if missing:
            report.add("register", "missing_fields", FAIL, f"{rid} lacks {', '.join(missing)}", rid)
        if row.get("status") not in ("pass", "fail", "waived"):
            report.add("register", "undecided", FAIL, f"{rid} status is {row.get('status')!r}, not pass, fail or waived", rid)
        if row.get("binding") == "hard" and row.get("status") == "fail":
            report.add("register", "hard_violation", FAIL, f"{rid} is a hard constraint recorded as failing", rid)
        target = str(row.get("deliverable_target") or "")
        artifact, locator = _resolve_target(target, artifacts)
        if artifact is None:
            report.add("register", "target_missing", FAIL, f"{rid} points at {target!r}, which no deliverable holds", rid)
            continue
        found = _row_for(artifact, locator, rid)
        if found is None:
            report.add("register", "row_missing", FAIL, f"{rid} has no row in {artifact.name} ({locator or 'by id'})", rid)
            continue
        loc, cells = found
        text = " ".join(cells)
        if not VERDICT.search(text) and not has_quantity(text):
            report.add("register", "no_verdict", FAIL, f"{rid} row {loc} in {artifact.name} has no verdict or margin", rid)
        if any(NULL_CELL.match(c) for c in cells) or PLACEHOLDER.search(text):
            report.add("register", "placeholder_in_row", FAIL, f"{rid} row {loc} in {artifact.name} holds a placeholder", rid)


def check_units(ledger: list[dict[str, Any]], report: Report) -> None:
    """Numeric predicates need units on both sides, matching dimensions, and a status that matches the numbers."""
    for row in ledger:
        rid = str(row.get("id", "?"))
        op = str(row.get("predicate", "")).strip()
        if op not in PREDICATES or row.get("status") == "waived":
            continue  # qualitative or waived constraints are covered by the register check
        evidence = row.get("evidence") or {}
        value, limit = evidence.get("value"), evidence.get("limit")
        if value is None or limit is None:
            report.add("units", "no_evidence", FAIL, f"{rid} predicate {op} has no value/limit evidence", rid)
            continue
        a, b = parse_quantity(str(value)), parse_quantity(str(limit))
        if a is None or b is None:
            bad = value if a is None else limit
            report.add("units", "unitless", FAIL, f"{rid} compares {value!r} {op} {limit!r}; {bad!r} has no known unit", rid)
            continue
        if a[1] != b[1]:
            report.add("units", "dimension_mismatch", FAIL, f"{rid} compares {value!r} with {limit!r} (different dimensions)", rid)
            continue
        holds = PREDICATES[op](a[0], b[0])
        if (row.get("status") == "pass") != holds:
            report.add("units", "status_contradicts", FAIL,
                       f"{rid} status {row.get('status')!r} but {value} {op} {limit} is {holds}", rid)


def check_formulas(artifacts: list[Artifact], report: Report) -> None:
    for art in artifacts:
        if art.ext not in (".xlsx", ".xlsm"):
            continue
        try:
            sheets = read_xlsx(art.data)
        except (zipfile.BadZipFile, KeyError, ValueError) as exc:
            report.add("formulas", "unreadable", FAIL, f"{art.name} cannot be read: {exc}", art.name)
            continue
        for sheet, cells in sheets.items():
            for c in cells:
                where = f"{art.name}::{sheet}!{c.ref}"
                if c.kind == "e" or (c.value or "").strip() in XLSX_ERRORS:
                    report.add("formulas", "error_value", FAIL, f"{where} holds {c.value}", where)
                elif c.formula and "#REF!" in c.formula:
                    report.add("formulas", "broken_reference", FAIL, f"{where} formula ={c.formula}", where)
                elif c.formula and c.value in (None, ""):
                    report.add("formulas", "stale_formula", FAIL, f"{where} formula ={c.formula} has no cached value "
                                                                   "(recalculate and save before finishing)", where)


_LABEL_LINE = re.compile(rf"(?P<label>[A-Za-z][A-Za-z0-9 _/()\-.,']{{2,60}}?)\s*(?:[:=]|\bis\b)\s*(?P<q>\$?\s*(?:{_NUM})\s*[A-Za-z$%/\-^0-9.]*)")
_SENTENCE_BREAK = re.compile(r"(?<=[.;!?])\s+(?=[A-Z])")
_STOP = {"the", "a", "an", "of", "for", "to", "in", "at", "on", "and", "total", "value", "is"}


def _label_key(label: str) -> str:
    tokens = [t for t in re.findall(r"[a-z0-9]+", label.lower()) if t not in _STOP]
    return " ".join(tokens[-6:])


def labelled_quantities(art_name: str, text: str, rows: list[tuple[str, list[str]]] | None = None) -> list[tuple[str, float, tuple, str]]:
    """(label key, SI value, dimension, where) for 'label: number unit' text and label | number | unit rows."""
    out = []
    for i, line in enumerate(text.splitlines(), start=1):
        for fragment in _SENTENCE_BREAK.split(line):  # a label never spans two sentences
            for m in _LABEL_LINE.finditer(fragment):
                q = parse_quantity(m.group("q").strip().rstrip(".,;"))
                key = _label_key(m.group("label"))
                if q and key:
                    out.append((key, q[0], q[1], f"{art_name} line {i}"))
    for loc, cells in rows or []:
        labels = [c for c in cells if re.search(r"[A-Za-z]{3}", c) and not parse_quantity(c)]
        for j, c in enumerate(cells):
            q = parse_quantity(c)
            if q is None and re.fullmatch(_NUM, c.strip() or "x") and j + 1 < len(cells):
                q = parse_quantity(f"{c} {cells[j + 1]}")
            if q and labels:
                out.append((_label_key(labels[0]), q[0], q[1], f"{art_name} {loc}"))
    return out


def _rel(a: float, b: float) -> float:
    return 0.0 if a == b else abs(a - b) / max(abs(a), abs(b))


def check_reconcile(artifacts: list[Artifact], summary: str, report: Report, tol: float = DRIFT_TOL) -> None:
    """One labelled quantity, one value: two sources that share no value within `tol` fail.

    A source may hold several values under one label (a register row with its value and its limit),
    so sources are compared as sets: they agree when any pair of their values matches.
    """
    seen: dict[tuple[str, tuple], dict[str, list[tuple[float, str]]]] = {}
    for art in artifacts:
        if art.ext == ".pdf":
            continue  # extracted PDF text splits labels from numbers too often to compare values
        rows = art.rows() if art.ext in (".xlsx", ".xlsm", ".csv") else None
        text = "" if art.ext in (".xlsx", ".xlsm", ".csv") else art.text()
        for key, value, dim, where in labelled_quantities(art.name, text, rows):
            seen.setdefault((key, dim), {}).setdefault(art.name, []).append((value, where))
    for key, value, dim, where in labelled_quantities("closing summary", summary or ""):
        seen.setdefault((key, dim), {}).setdefault("closing summary", []).append((value, where))
    for (key, _dim), sources in seen.items():
        names = sorted(sources)
        pairs = [min(((_rel(va, vb), (va, wa), (vb, wb)) for va, wa in sources[a] for vb, wb in sources[b]),
                     key=lambda t: t[0]) for i, a in enumerate(names) for b in names[i + 1:]]
        worst = max(pairs, key=lambda t: t[0], default=None)
        if worst is not None and worst[0] > tol:
            (va, wa), (vb, wb) = worst[1], worst[2]
            report.add("reconcile", "drift", FAIL, f"'{key}' is {va:.6g} at {wa} but {vb:.6g} at {wb} "
                                                   f"(SI units, drift {worst[0]:.2%})", key)


def check_text(artifacts: list[Artifact], summary: str, report: Report) -> None:
    for art in artifacts:
        for loc, cells in art.rows():
            text = " ".join(cells)
            if PLACEHOLDER.search(text):
                report.add("text", "placeholder", FAIL, f"{art.name} {loc}: {text.strip()[:120]}", f"{art.name} {loc}")
            elif art.ext in (".xlsx", ".xlsm", ".csv") and any(NULL_CELL.match(c) for c in cells):
                report.add("text", "null_cell", FAIL, f"{art.name} {loc} holds a null, NaN or infinite cell", f"{art.name} {loc}")
            _add_hedge(report, text, f"{art.name} {loc}", deliverable=True)
    for line in (summary or "").splitlines():
        _add_hedge(report, line, "closing summary")


def _add_hedge(report: Report, text: str, where: str, deliverable: bool = False) -> None:
    severity = hedge_severity(text, deliverable)
    if severity == FAIL:
        report.add("text", "hedge", FAIL, f"{where}: {text.strip()[:160]}", where)
    elif severity == WARN:
        report.add("text", "caveat", WARN, f"{where}: {text.strip()[:160]}", where)


# ---------------------------------------------------------------------------
# content: real content, not empty templates or stubs
# ---------------------------------------------------------------------------

MIN_TEXT_CHARS = 40  # non-whitespace characters: a shorter .md/.txt/.docx deliverable is a stub
MIN_PDF_TEXT_CHARS = 200  # readable text in a PDF; less is a stub unless the PDF is large (drawings, scans)
LARGE_PDF_BYTES = 20_000
MIN_DXF_ENTITIES = 3
TABLE_EXT = (".xlsx", ".xlsm", ".csv")
DEFAULT_SHEET = re.compile(r"^Sheet\d*$", re.I)
TEMPLATE_DIRS = ("templates", "template", "inputs", "input")
TEMPLATE_AFFIX = re.compile(r"(?:^|[_\- ])template(?:[_\- ]|$)", re.I)
Grid = dict[tuple[int, int], str]  # (row, column) -> non-empty cell text


def _non_blank(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def table_grids(art: Artifact) -> dict[str, Grid]:
    """{sheet: non-empty cells}; a CSV is one sheet named ''. Formula cells count even without a cached value."""
    if art.ext == ".csv":
        grid: Grid = {}
        for r, row in enumerate(csv.reader(io.StringIO(art.text())), start=1):
            grid.update({(r, c): v.strip() for c, v in enumerate(row, start=1) if v.strip()})
        return {"": grid}
    out: dict[str, Grid] = {}
    for sheet, cells in read_xlsx(art.data).items():
        grid = {}
        for cell in cells:
            value = (cell.value or "").strip() or (f"={cell.formula}" if cell.formula else "")
            if value:
                col, row = _col_row(cell.ref)
                grid[(row, col)] = value
        out[sheet] = grid
    return out


def _table_key(name: str) -> str:
    """'out.zip::lateral_schedule.xlsx' and 'templates/lateral_schedule_template.xlsx' share one key."""
    path = Path(name.split("::")[-1].replace("\\", "/"))
    return TEMPLATE_AFFIX.sub("_", path.stem).strip("_- ").lower() + path.suffix.lower()


def _is_table(grid: Grid) -> bool:
    """A sheet laid out as a table (some row has two or more cells), not a page of notes."""
    rows: dict[int, int] = {}
    for r, _c in grid:
        rows[r] = rows.get(r, 0) + 1
    return any(n >= 2 for n in rows.values())


def _sheet_label(art: Artifact, sheet: str) -> str:
    return art.name if sheet == "" else f"{art.name} sheet {sheet!r}"


def _register_hint(art: Artifact) -> str:
    return " (a register needs one row per constraint)" if "register" in art.name.lower() else ""


def _check_table_content(art: Artifact, template: Artifact | None, report: Report) -> None:
    sheets = table_grids(art)
    if not sheets:
        report.add("content", "no_sheets", FAIL, f"{art.name} has no worksheets", art.name)
        return
    covered: set[str] = set()
    if template is not None:
        by_name = {s.lower(): s for s in sheets}
        for t_sheet, t_grid in table_grids(template).items():
            covered.add(t_sheet.lower())
            if not _is_table(t_grid):
                continue  # instructions or notes: nothing to fill
            sheet = by_name.get(t_sheet.lower())
            where = _sheet_label(art, t_sheet)
            if sheet is None:
                report.add("content", "missing_sheet", FAIL, f"{art.name} has no sheet {t_sheet!r}, which the "
                           f"template {template.name.split('::')[-1]} has: keep the template's sheets", where)
                continue
            filled = sum(1 for k, v in sheets[sheet].items() if t_grid.get(k) != v)
            if not filled:
                report.add("content", "template_unfilled", FAIL, f"{where} holds nothing beyond the template: fill "
                           f"its rows with computed values{_register_hint(art)}", where)
    for sheet, grid in sheets.items():
        if sheet.lower() in covered:
            continue
        where = _sheet_label(art, sheet)
        rows = sorted({r for r, _c in grid})
        if not rows:
            if DEFAULT_SHEET.match(sheet) and len(sheets) > 1:
                report.add("content", "unused_sheet", WARN, f"{where} is an empty default sheet: delete it", where)
            else:
                report.add("content", "empty_sheet", FAIL, f"{where} is empty: 0 data rows{_register_hint(art)}", where)
        elif len(rows) == 1:
            if sum(1 for r, _c in grid if r == rows[0]) >= 2:
                report.add("content", "header_only", FAIL, f"{where} has a header row and 0 data rows: add the "
                           f"computed rows{_register_hint(art)}", where)
            else:
                report.add("content", "note_only", WARN, f"{where} holds a single cell", where)


def check_content(artifacts: list[Artifact], report: Report, templates: list[Artifact] | None = None) -> None:
    """Deliverables hold real content: tables have data rows (beyond their template's), text, PDFs and
    drawings are more than stubs. A table's template is the template file with the same name less 'template'."""
    by_key = {_table_key(t.name): t for t in templates or [] if t.ext in TABLE_EXT}
    for art in artifacts:
        try:
            if art.ext in TABLE_EXT:
                _check_table_content(art, by_key.get(_table_key(art.name)), report)
            elif art.ext in (".md", ".txt", ".docx"):
                n = _non_blank(art.text())
                if n < MIN_TEXT_CHARS:
                    report.add("content", "stub", FAIL, f"{art.name} holds only {n} characters of text: write the "
                               "actual content", art.name)
            elif art.ext == ".pdf":
                n = _non_blank(read_pdf_text(art.data))
                if n < MIN_PDF_TEXT_CHARS:
                    big = len(art.data) >= LARGE_PDF_BYTES
                    report.add("content", "little_text" if big else "stub", WARN if big else FAIL,
                               f"{art.name} holds {n} characters of readable text ({len(art.data)} bytes): "
                               "write the calculations or report into it", art.name)
            elif art.ext == ".dxf":
                entities, texts = dxf_entities(art.data)
                if entities < MIN_DXF_ENTITIES:
                    report.add("content", "stub", FAIL, f"{art.name} has {entities} drawing entities: draw the "
                               "layout (lines, polylines, labels)", art.name)
                elif not texts:
                    report.add("content", "no_labels", WARN, f"{art.name} has no text labels", art.name)
        except (zipfile.BadZipFile, KeyError, ValueError) as exc:
            report.add("content", "unreadable", FAIL, f"{art.name} cannot be read: {exc}", art.name)


def _overlap_depth(a: dict[str, Any], b: dict[str, Any]) -> float:
    return min(min(a["max"][k], b["max"][k]) - max(a["min"][k], b["min"][k]) for k in range(3))


def _gap(a: dict[str, Any], b: dict[str, Any]) -> float:
    d = [max(0.0, max(a["min"][k], b["min"][k]) - min(a["max"][k], b["max"][k])) for k in range(3)]
    return math.sqrt(sum(x * x for x in d))


def check_geometry(geometry: dict[str, Any], report: Report) -> None:
    """Clashes for every pair (connected ones included), clearances, and one network per service.

    geometry = {"tolerance": 2.0, "joint_tolerance": 250.0,
                "elements": [{"id", "service" (null for obstacles), "kind", "min": [x, y, z], "max": [x, y, z]}],
                "connections": [[id_a, id_b], ...], "entries": {service: [x, y, z]},
                "clearances": [{"a": kind or service, "b": kind or service, "min": distance}]}
    Declared connections only shape topology: a connected joint that overlaps beyond the tolerance is
    still a clash, because that is how a solid-overlap rule reads.
    """
    tol = float(geometry.get("tolerance", 2.0))
    joint = float(geometry.get("joint_tolerance", 250.0))
    els = geometry.get("elements") or []
    if not els:
        report.add("geometry", "no_elements", FAIL, "the geometry export has no elements")
        return
    order = sorted(range(len(els)), key=lambda i: els[i]["min"][0])
    clashes = 0
    for pos, i in enumerate(order):
        a = els[i]
        for j in order[pos + 1:]:
            b = els[j]
            if b["min"][0] > a["max"][0] + max(tol, 0.0):
                break
            depth = _overlap_depth(a, b)
            if depth > tol:
                clashes += 1
                same = a.get("service") and a.get("service") == b.get("service")
                if clashes <= 200:
                    report.add("geometry", "same_service_clash" if same else "clash", FAIL,
                               f"{a['id']} x {b['id']} overlap {depth:.1f} > {tol}"
                               + (" (same service; a shared joint still counts)" if same else ""), f"{a['id']}|{b['id']}")
    for rule in geometry.get("clearances") or []:
        sel = lambda e, s: s in (e.get("kind"), e.get("service"))  # noqa: E731
        group_a = [e for e in els if sel(e, rule["a"])]
        group_b = [e for e in els if sel(e, rule["b"])]
        for a in group_a:
            for b in group_b:
                if a is not b and _overlap_depth(a, b) <= tol and _gap(a, b) < float(rule["min"]):
                    report.add("geometry", "clearance", FAIL,
                               f"{a['id']} to {b['id']} gap {_gap(a, b):.1f} < {rule['min']} ({rule['a']} vs {rule['b']})",
                               f"{a['id']}|{b['id']}")
    by_id = {e["id"]: e for e in els}
    services: dict[str, list[str]] = {}
    for e in els:
        if e.get("service"):
            services.setdefault(e["service"], []).append(e["id"])
    declared = {(a, b) for a, b in geometry.get("connections") or []} | {(b, a) for a, b in geometry.get("connections") or []}
    for service, ids in services.items():
        parent = {i: i for i in ids}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for p, i in enumerate(ids):
            for k in ids[p + 1:]:
                if (i, k) in declared or _gap(by_id[i], by_id[k]) <= joint:
                    parent[find(i)] = find(k)
        comps: dict[str, list[str]] = {}
        for i in ids:
            comps.setdefault(find(i), []).append(i)
        if len(comps) > 1:
            small = sorted(comps.values(), key=len)[:-1]
            report.add("geometry", "disconnected", FAIL, f"service {service} splits into {len(comps)} networks; "
                                                         f"orphans: {', '.join(c[0] for c in small[:5])}", service)
        entry = (geometry.get("entries") or {}).get(service)
        if entry is not None:
            point = {"min": entry, "max": entry}
            if not any(_gap(by_id[i], point) <= joint for i in ids):
                report.add("geometry", "entry_unreached", FAIL, f"service {service} never reaches its entry {entry}", service)


# ---------------------------------------------------------------------------
# register form: a requirements register row is read as one document, one clause and one value
# ---------------------------------------------------------------------------

FORM_DOC_HEADS = ("document", "source")
FORM_CLAUSE_HEADS = ("clause", "section")
FORM_VALUE_HEADS = ("value", "limit")
FORM_HEADER_ROWS = 5
FORM_EXAMPLES = 3
FORM_ROW_BUDGET = 150  # splitting must not grow a register without bound: a reader may stop at its first rows
FORM_SPLITS = ("multi_document", "multi_clause", "multi_quantity")
FORM_MAX_NUMBERS = 8
DOC_SPLIT = re.compile(r"\s+/\s+|\s*;\s*|\s+\+\s+|\s+and\s+")
SECTION_IN_DOC = re.compile(r"\s*,?\s*\b(?:Section|Sections|Sec\.|Clause|Para\.?|\u00a7)\s*([\w.\-()]+(?:\s*\([^)]*\))?)\s*$",
                            re.I)
STANDARD = re.compile(
    r"\b(?:ASCE(?:/SEI)?|ACI|AISC|AISI|SDI|NFPA|NEC|IEEE|UL|IBC|IEC|ASHRAE|ANSI|ASTM|AWS|ICC|TIA|NEMA|ANSI/TIA)"
    r"(?:[ /-]*[A-Z]{2,})?[ /-]*\d[\w.\-]*", re.I)
STANDARD_BODY = re.compile(r"^[A-Za-z]+")
CLAUSE_SPLIT = re.compile(r"\s*;\s*|\s*,\s*")
FEET_INCHES = re.compile(r"(\d+)\s*(?:'|ft)\s*-?\s*(\d+(?:\.\d+)?)\s*(?:\"|in\b)")
ROW_ADDRESS = re.compile(r"^\s*(?:[A-Za-z][\w ]*?\s*[!,]?\s+)?row\s+\d+\s*$", re.I)
CELL_NUMBER = re.compile(r"(?<![A-Za-z0-9.])[-+]?\d*\.?\d+")
IDENTIFIER_DASH = re.compile(r"(?<=[A-Za-z])-(?=\d)")
DATE_OR_YEAR = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b(?:19|20)\d{2}\b")
FORM_ADVICE = {
    "multi_document": "cite one document per row: split the row per document and move a section named in the "
                      "document cell into that row's clause",
    "standard_designation": "a clause of a published standard carries the standard's designation and edition",
    "multi_clause": "cite one clause per row: split the row, and pair each value with its own clause, not every "
                    "clause with every value",
    "multi_quantity": "file one row per quantity, each with its own clause, never every clause with every value; "
                      "similar numbers sharing a cell read as contradictions",
    "feet_inches": "write lengths as decimal numbers with units, not feet-inches",
    "address_only": "a clause that cites a spreadsheet row by address also names the row's label text, as printed "
                    "in that sheet",
}


def _form_columns(grid: Grid) -> tuple[int, dict[str, int]] | None:
    """(header row, {doc, clause, value: column}) of a register table, or None."""
    for r in range(1, FORM_HEADER_ROWS + 1):
        cols: dict[str, int] = {}
        for (row, c), cell in sorted(grid.items(), key=lambda kv: kv[0][1]):
            if row != r:
                continue
            text = cell.strip().lower()
            if "doc" not in cols and any(h in text for h in FORM_DOC_HEADS):
                cols["doc"] = c
            elif "clause" not in cols and any(h in text for h in FORM_CLAUSE_HEADS):
                cols["clause"] = c
            elif "value" not in cols and any(text == h or text.startswith(h) for h in FORM_VALUE_HEADS):
                cols["value"] = c
        if len(cols) == 3:
            return r, cols
    return None


def _documents(doc: str) -> list[str]:
    parts = [p.strip() for p in DOC_SPLIT.split(doc) if p and p.strip()]
    return parts if len(parts) > 1 and all(re.search(r"\d", p) and len(p) >= 3 for p in parts) else [doc]


def _cell_numbers(value: str) -> list[float]:
    """Numbers as a register grader reads them: identifiers (SBF-16), dates and years are not quantities."""
    text = DATE_OR_YEAR.sub(" ", IDENTIFIER_DASH.sub("", value.replace(",", "")))
    out = []
    for m in CELL_NUMBER.finditer(text):
        try:
            out.append(float(m.group(0)))
        except ValueError:
            continue
    return out


def _crowded(value: str) -> bool:
    """More than FORM_MAX_NUMBERS numbers, or two different numbers within a factor of 2 of each other."""
    nums = _cell_numbers(value)
    if len(nums) > FORM_MAX_NUMBERS:
        return True
    sizes = sorted({abs(n) for n in nums if n})
    return any(b <= 2 * a for a, b in zip(sizes, sizes[1:]))


def _form_issues(doc: str, clause: str, value: str) -> dict[str, str]:
    """{code: example fix} for one register row."""
    issues: dict[str, str] = {}
    if len(_documents(doc)) > 1:
        issues["multi_document"] = f"{doc!r}"
    std = STANDARD.search(doc)
    body = STANDARD_BODY.match(std.group(0).strip()) if std else None
    if std and clause.strip() and body and body.group(0).lower() not in clause.lower():
        issues["standard_designation"] = f"write {std.group(0).strip() + ' ' + clause.strip()!r}"
    if len([p for p in CLAUSE_SPLIT.split(clause) if p.strip()]) > 1:
        issues["multi_clause"] = f"{clause!r}"
    if _crowded(value):
        issues["multi_quantity"] = f"{value[:80]!r}"
    m = FEET_INCHES.search(value)
    if m:
        issues["feet_inches"] = f"write {int(m.group(1)) + float(m.group(2)) / 12:g} ft for {m.group(0)!r}"
    if ROW_ADDRESS.match(clause):
        issues["address_only"] = f"{clause!r}"
    return issues


def check_form(artifacts: list[Artifact], report: Report) -> None:
    """Register rows a reader can match: one document, one clause and one quantity per row, standards cited with
    designation and edition, decimal lengths, row addresses with their labels. One finding per sheet and rule."""
    for art in artifacts:
        if art.ext not in TABLE_EXT:
            continue
        try:
            sheets = table_grids(art)
        except (zipfile.BadZipFile, KeyError, ValueError):
            continue  # the content check reports unreadable tables
        for sheet, grid in sheets.items():
            found = _form_columns(grid)
            if found is None:
                continue
            header, cols = found
            hits: dict[str, list[tuple[int, str]]] = {}
            for r in sorted({row for row, _c in grid if row > header}):
                doc, clause, value = (grid.get((r, cols[k]), "") for k in ("doc", "clause", "value"))
                for code, example in _form_issues(doc, clause, value).items():
                    hits.setdefault(code, []).append((r, example))
            where = _sheet_label(art, sheet)
            n_rows = len({row for row, _c in grid if row > header})
            budget = (f". Keep the register within {FORM_ROW_BUDGET} rows (it has {n_rows}): split only where the "
                      "parts are separate requirements")
            for code, rows in hits.items():
                n = len(rows)
                listed = ", ".join(str(r) for r, _e in rows[:FORM_EXAMPLES]) + (", ..." if n > FORM_EXAMPLES else "")
                count = f"{n} row{'s' if n > 1 else ''} (row{'s' if n > 1 else ''} {listed})"
                advice = FORM_ADVICE[code] + (budget if code in FORM_SPLITS else "")
                report.add("form", code, FAIL, f"{where}: {count}: {advice}; e.g. row {rows[0][0]}: {rows[0][1]}", where)


CHECKS = ("register", "units", "formulas", "content", "reconcile", "text", "geometry", "form")


def run(spec: dict[str, Any], artifacts: list[Artifact] | None = None, only: tuple[str, ...] = CHECKS) -> Report:
    """Run the checkers in `only`; spec keys: ledger, artifacts (paths), summary, geometry (path or dict),
    drift_tol, templates (paths of the task's template tables, for the content check), source_files (files the
    workspace sweep found; 0 relaxes the empty-ledger rule, absent keeps it strict).

    `artifacts` may be passed in memory instead of the spec's paths.
    """
    report = Report()
    artifacts = load_artifacts(spec.get("artifacts") or []) if artifacts is None else artifacts
    ledger = spec.get("ledger") or []
    if "register" in only:
        if not artifacts:
            report.add("register", "no_artifacts", FAIL, "no readable deliverable was found")
        check_register(ledger, artifacts, report, spec.get("source_files"))
    if "units" in only:
        check_units(ledger, report)
    if "formulas" in only:
        check_formulas(artifacts, report)
    if "content" in only:
        check_content(artifacts, report, load_artifacts(spec.get("templates") or []))
    if "reconcile" in only:
        check_reconcile(artifacts, spec.get("summary", ""), report, float(spec.get("drift_tol", DRIFT_TOL)))
    if "text" in only:
        check_text(artifacts, spec.get("summary", ""), report)
    if "form" in only:
        check_form(artifacts, report)
    if "geometry" not in only:
        return report
    geometry = spec.get("geometry")
    unreadable = False
    if isinstance(geometry, str) and geometry:
        try:
            geometry = json.loads(Path(geometry).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            report.add("geometry", "unreadable", FAIL, f"geometry export cannot be read: {exc}")
            geometry, unreadable = None, True
    if geometry:
        check_geometry(geometry, report)
    elif not unreadable and any(r.get("verifier_type") == "geometry" for r in ledger):
        report.add("geometry", "missing_export", FAIL, "geometry constraints exist but no geometry export was given")
    return report


def extract(paths: list[str], max_chars: int) -> dict[str, str]:
    """Plain-text extracts of the deliverables, capped per file, for a reviewer."""
    return {a.name: a.text()[:max_chars] for a in load_artifacts(paths)}


MAX_PRINTED_TICKETS = 50


def summary_line(mark: str, report: Report, path: str, **extra: Any) -> str:
    """One short stdout line; the full report lives in a file, because exec output is capped (100 KB)."""
    return mark + " " + json.dumps({"red": report.red, "fingerprint": report.fingerprint(),
                                    "count": len(report.findings), "report": path, **extra})


# ---------------------------------------------------------------------------
# checklist mode: no spec needed, deliverables are found on disk
# ---------------------------------------------------------------------------

STATE_DIR = "/tmp/ple_state"
DELIVERABLES_FILE = f"{STATE_DIR}/deliverables.json"  # the harness writes {"required": [...], "templates": [...]}
LEDGER_FILE = f"{STATE_DIR}/constraints.json"
PACK_DIRS = ("output", "outputs", "deliverables")
SEARCH_ROOTS = ("/filesystem", "/app", "/workspace")
SKIP_DIRS = {"node_modules", "__pycache__", "site-packages", "proc", "sys", "dev", ".git"}
SPEC_KEYS = {"ledger", "summary", "artifacts", "geometry", "templates"}
TOOLS_HINT = "/tmp/ple_tools"
USAGE = """usage:
  python3 ple_gates.py                     check the deliverables found on disk; PASS/FAIL checklist (exit 1 on FAIL)
  python3 ple_gates.py PATH [PATH ...]     the same for given files, folders or zips
  python3 ple_gates.py SPEC.json [ARTIFACTS_JSON] [GEOMETRY]   the harness's full gate (writes gates_report.json)
  python3 ple_gates.py --geometry GEOMETRY.json                clash and topology self-check
  python3 ple_gates.py --extract ARTIFACTS_JSON MAX_CHARS [OUT]"""


def _load_spec(arg: str) -> dict[str, Any] | None:
    """A harness gate spec (a JSON object with spec keys); None for anything else, such as a deliverable."""
    if not arg.lower().endswith(".json"):
        return None
    try:
        data = json.loads(Path(arg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and SPEC_KEYS & data.keys() else None


def _read_json(path: str) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def find_output_dirs(roots: list[str], max_depth: int = 3) -> list[str]:
    """Folders named output/outputs/deliverables (holding files) under the roots, at most max_depth down."""
    found: list[str] = []
    for root in roots:
        if not os.path.isdir(root):
            continue
        base = os.path.abspath(root).rstrip(os.sep).count(os.sep)
        for cur, dirs, files in os.walk(root):
            depth = os.path.abspath(cur).count(os.sep) - base
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP_DIRS)
            if os.path.basename(cur).lower() in PACK_DIRS and files:
                found.append(os.path.abspath(cur))
                dirs[:] = []
            elif depth >= max_depth:
                dirs[:] = []
    return list(dict.fromkeys(found))


def find_templates(paths: list[str], max_up: int = 3) -> list[str]:
    """Template and input tables near the deliverables: <ancestor>/templates|inputs/**.xlsx|csv."""
    found: list[str] = []
    for p in paths:
        for ancestor in list(Path(os.path.abspath(p)).parents)[:max_up]:
            try:
                folders = [d for d in ancestor.iterdir() if d.is_dir() and d.name.lower() in TEMPLATE_DIRS]
            except OSError:
                continue
            for folder in folders:
                found += [str(f) for f in sorted(folder.rglob("*")) if f.is_file() and f.suffix.lower() in TABLE_EXT]
    return list(dict.fromkeys(found))[:50]


def discover(paths: list[str]) -> tuple[list[str], list[str], str]:
    """(deliverable targets, template paths, where they came from)."""
    if paths:
        return paths, find_templates(paths), "the given paths"
    declared = _read_json(DELIVERABLES_FILE)
    if isinstance(declared, dict) and declared.get("required"):
        targets = []
        for p in declared["required"]:
            if os.path.exists(p):
                targets.append(p)
            elif p.lower().endswith(".zip") and os.path.isdir(os.path.dirname(p)):
                targets.append(os.path.dirname(p))  # not zipped yet: check the files that will go in
        return list(dict.fromkeys(targets)), list(declared.get("templates") or []), "the task's required paths"
    roots = [os.getcwd(), *SEARCH_ROOTS]
    targets = find_output_dirs(roots)
    return targets, find_templates(targets), "output folders under " + ", ".join(r for r in roots if os.path.isdir(r))


def _loose_files(folder: str) -> list[Path]:
    return [f for f in sorted(Path(folder).rglob("*")) if f.is_file() and not f.name.startswith(".")
            and f.suffix.lower() not in (".zip", ".part")]


def expand_targets(targets: list[str], report: Report) -> list[str]:
    """Files to load. A folder with a zip is checked as that zip (what gets graded), and loose files the zip
    lacks or holds an older copy of are flagged; a folder without one is checked file by file."""
    out: list[str] = []
    for target in targets:
        path = Path(target)
        if path.is_dir():
            zips = sorted(path.glob("*.zip"))
            out += [str(z) for z in zips] if zips else [str(f) for f in _loose_files(target)]
        elif path.is_file():
            out.append(target)
        else:
            report.add("content", "missing", FAIL, f"{target} does not exist", target)
    checked = []
    for p in dict.fromkeys(out):
        if not p.lower().endswith(".zip"):
            checked.append(p)
            continue
        try:
            with zipfile.ZipFile(p) as z:
                members = {Path(i.filename).name: i.file_size for i in z.infolist() if not i.is_dir()}
        except (zipfile.BadZipFile, OSError) as exc:
            report.add("content", "bad_zip", FAIL, f"{p} is not a valid zip ({exc}): rebuild it with "
                       f"python3 {TOOLS_HINT}/ple_zip.py {p}", p)
            continue
        checked.append(p)
        if os.path.basename(os.path.dirname(p)).lower() in PACK_DIRS:
            for f in _loose_files(os.path.dirname(p)):
                if f.name not in members:
                    report.add("content", "not_in_zip", WARN, f"{f.name} is next to {Path(p).name} but not in it: "
                               f"rebuild the zip with python3 {TOOLS_HINT}/ple_zip.py {p}", str(f))
                elif members[f.name] != f.stat().st_size:
                    report.add("content", "stale_zip", WARN, f"{Path(p).name} holds an older {f.name}: rebuild "
                               f"the zip with python3 {TOOLS_HINT}/ple_zip.py {p}", str(f))
    return checked


def checklist_text(report: Report, checks: tuple[str, ...], files: list[str], origin: str) -> str:
    fails = [f for f in report.findings if f.severity == FAIL]
    warns = [f for f in report.findings if f.severity == WARN]
    names = ", ".join(n.replace("\\", "/").rsplit("/", 1)[-1] for n in files)
    lines = [f"PLE checklist: {len(files)} deliverable file(s) from {origin}: {names[:400] or 'none'}"]
    lines += [f"FAIL {f.check}: {f.message}" for f in fails[:MAX_PRINTED_TICKETS]]
    if len(fails) > MAX_PRINTED_TICKETS:
        lines.append(f"... and {len(fails) - MAX_PRINTED_TICKETS} more FAIL lines")
    lines += [f"WARN {f.check}: {f.message}" for f in warns[:15]]
    failed = {f.check for f in fails}
    lines += [f"PASS {c}" for c in checks if c not in failed]
    if fails:
        lines.append(f"RESULT: FAIL ({len(fails)}). Fix each FAIL in the files (python3 with openpyxl, ezdxf or "
                     f"reportlab), rebuild the zip with python3 {TOOLS_HINT}/ple_zip.py <zip>, then run this again.")
    else:
        lines.append("RESULT: PASS (these checks do not judge the engineering: check your numbers against the task).")
    return "\n".join(lines)


def checklist(argv: list[str]) -> int:
    """No spec: find the deliverables, run the checks that need no closing summary, print a checklist."""
    paths = [a for a in argv if not a.startswith("-")]
    targets, templates, origin = discover(paths)
    pre = Report()
    files = expand_targets(targets, pre)
    if not files and not pre.findings:
        pre.add("content", "no_deliverables", FAIL, f"no deliverable found in {origin}: pass the files or the zip, "
                "for example python3 ple_gates.py output/submission.zip")
    ledger_doc = _read_json(LEDGER_FILE)
    ledger = ledger_doc.get("current", []) if isinstance(ledger_doc, dict) else []
    checks = ("formulas", "content", "text", "reconcile") + (("register", "units") if ledger else ())
    report = run({"ledger": ledger, "templates": templates, "summary": ""}, load_artifacts(files), only=checks)
    report.findings = pre.findings + report.findings
    print(checklist_text(report, checks, files, origin))
    print(summary_line("PLE_GATES", report, "", mode="checklist"))
    return 1 if report.red else 0


# ---------------------------------------------------------------------------
# shell-overwrite guard: snapshot deliverables before a command, restore any it emptied
# ---------------------------------------------------------------------------

GUARD_MIN = {"rows": 2, "chars": 200, "entities": 5}  # smaller files are not worth guarding
SHRINK_FACTOR = 4  # a command that leaves less than a quarter of the content emptied the file
MAX_GUARD_BYTES = 50_000_000


def data_rows(grids: dict[str, Grid]) -> int:
    """Non-empty rows below each sheet's first (header) row."""
    return sum(max(0, len({r for r, _c in g}) - 1) for g in grids.values())


def content_metrics(name: str, data: bytes) -> dict[str, Any] | None:
    """{ok, score, unit}: whether the file opens as its format and how much content it holds; None if unguarded."""
    ext = Path(name).suffix.lower()
    units = {".xlsx": "rows", ".xlsm": "rows", ".csv": "rows", ".docx": "chars", ".md": "chars", ".txt": "chars",
             ".pdf": "chars", ".dxf": "entities"}
    if ext not in units:
        return None
    art = Artifact(name, data)
    try:
        if ext in TABLE_EXT:
            score = data_rows(table_grids(art))
        elif ext == ".pdf":
            if not data.startswith(b"%PDF"):
                raise ValueError("not a pdf")
            score = _non_blank(read_pdf_text(data))
        elif ext == ".dxf":
            body = data.decode("utf-8", "replace")
            if "SECTION" not in body or "EOF" not in body:
                raise ValueError("not a dxf")
            score = dxf_entities(data)[0]
        else:
            score = _non_blank(art.text())
    except (zipfile.BadZipFile, KeyError, ValueError):
        return {"ok": False, "score": 0, "unit": units[ext]}
    return {"ok": True, "score": score, "unit": units[ext]}


def _describe(m: dict[str, Any] | None) -> str:
    return "a file that does not open" if not m or not m["ok"] else f"{m['score']} {m['unit']}"


def _guard_files(targets: list[str]) -> list[str]:
    files: list[str] = []
    for t in targets:
        if os.path.isdir(t):
            files += [str(f) for f in _loose_files(t)]
        elif os.path.isfile(t):
            files.append(t)
    return list(dict.fromkeys(files))


def snapshot(folder: str, targets: list[str]) -> list[dict[str, Any]]:
    """Back up each populated deliverable (files, or the files of folders) into `folder`; returns the entries."""
    os.makedirs(folder, exist_ok=True)
    entries = []
    for p in _guard_files(targets):
        if os.path.getsize(p) > MAX_GUARD_BYTES:
            continue
        data = Path(p).read_bytes()
        m = content_metrics(p, data)
        if not m or not m["ok"] or m["score"] < GUARD_MIN[m["unit"]]:
            continue
        backup = os.path.join(folder, f"{len(entries)}.bak")
        Path(backup).write_bytes(data)
        entries.append({"path": p, "backup": backup, **m})
    Path(folder, "snap.json").write_text(json.dumps(entries), encoding="utf-8")
    return entries


def shrink_key(path: str, after: dict[str, Any] | None) -> str:
    """Identifies 'this file shrunk to this much' across attempts. Not the bytes: openpyxl, reportlab and ezdxf
    stamp times and ids, so the same intended result never has the same bytes twice."""
    return hashlib.sha256(f"{path}|{_describe(after)}".encode("utf-8")).hexdigest()[:16]


def restore_shrunk(folder: str, keep: set[str]) -> list[dict[str, Any]]:
    """Put back every snapshotted file the last command broke or emptied, unless the same shrink (file and
    new size, see shrink_key) is in `keep`: the model insisted. Deleted files stay deleted. The snapshot is removed."""
    snap = Path(folder, "snap.json")
    entries = _read_json(str(snap)) or []
    events = []
    for e in entries:
        path = Path(e["path"])
        if path.is_file():
            data = path.read_bytes()
            after = content_metrics(e["path"], data)
            if not (after and after["ok"] and after["score"] * SHRINK_FACTOR >= e["score"]):
                key = shrink_key(e["path"], after)
                event: dict[str, Any] = {"file": path.name, "before": _describe(e), "after": _describe(after),
                                         "key": key}
                if key in keep:
                    event["kept"] = True
                else:
                    tmp = path.with_name(path.name + ".ple-restore")
                    tmp.write_bytes(Path(e["backup"]).read_bytes())
                    os.replace(tmp, path)
                    event["restored"] = True
                events.append(event)
        Path(e["backup"]).unlink(missing_ok=True)
    snap.unlink(missing_ok=True)
    return events


def main(argv: list[str]) -> int:
    """Command line. Full results go to files; stdout carries one short line (exec output is capped).

    (no arguments) or PATH ...                  checklist: the deliverables on disk (the task's required
                                                paths when the harness recorded them), PASS/FAIL lines and a
                                                PLE_GATES summary line; exit 1 when red
    SPEC.json [ARTIFACTS_JSON] [GEOMETRY]       all gates; writes gates_report.json next to SPEC.json and
                                                prints one PLE_GATES summary line (exit 0)
    --geometry GEOMETRY.json                    clash and topology kernel only, for self-checks: up to 50
                                                tickets and a PLE_GATES summary line; exit 1 when red
    --extract ARTIFACTS_JSON MAX_CHARS [OUT]    plain-text extracts; with OUT they are written there and
                                                PLE_EXTRACT names the file, else PLE_EXTRACT carries them
    --snap DIR TARGETS_JSON                     back up populated deliverables (PLE_SNAP)
    --restore-shrunk DIR [SHA,SHA]              restore files the last command emptied (PLE_RESTORE)
    """
    if argv and argv[0] in ("-h", "--help"):
        print(USAGE)
        return 0
    if argv and argv[0] == "--snap" and len(argv) >= 3:
        print("PLE_SNAP " + json.dumps({"guarded": len(snapshot(argv[1], json.loads(argv[2])))}))
        return 0
    if argv and argv[0] == "--restore-shrunk" and len(argv) >= 2:
        keep = {s for s in (argv[2] if len(argv) > 2 else "").split(",") if s and s != "-"}
        print("PLE_RESTORE " + json.dumps(restore_shrunk(argv[1], keep)))
        return 0
    if argv and argv[0] in ("--extract", "--geometry") and len(argv) < (3 if argv[0] == "--extract" else 2):
        print(f"{argv[0]} is missing its arguments\n{USAGE}")
        return 2
    if argv and argv[0] == "--extract":
        extracts = extract(json.loads(argv[1]), int(argv[2]))
        if len(argv) > 3:
            Path(argv[3]).parent.mkdir(parents=True, exist_ok=True)
            Path(argv[3]).write_text(json.dumps(extracts), encoding="utf-8")
            print("PLE_EXTRACT " + json.dumps({"files": len(extracts), "path": argv[3]}))
        else:
            print("PLE_EXTRACT " + json.dumps(extracts))
        return 0
    if argv and argv[0] == "--geometry":
        report = run({"geometry": argv[1], "ledger": [{"verifier_type": "geometry"}]}, artifacts=[], only=("geometry",))
        for f in report.findings[:MAX_PRINTED_TICKETS]:
            print(f.ticket())
        if len(report.findings) > MAX_PRINTED_TICKETS:
            print(f"... and {len(report.findings) - MAX_PRINTED_TICKETS} more")
        print(summary_line("PLE_GATES", report, ""))
        return 1 if report.red else 0
    spec = _load_spec(argv[0]) if argv else None
    if spec is None:  # no spec: deliverable paths, a folder, a zip, or nothing at all
        return checklist(argv)
    spec_path = Path(argv[0])
    if len(argv) > 1:
        spec["artifacts"] = json.loads(argv[1])
    if len(argv) > 2 and argv[2]:
        spec["geometry"] = argv[2]  # a declared export that cannot be read is a FAIL, not a skip
    report = run(spec)
    out = spec_path.with_name("gates_report.json")
    out.write_text(json.dumps(report.to_dict()), encoding="utf-8")
    print(summary_line("PLE_GATES", report, str(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

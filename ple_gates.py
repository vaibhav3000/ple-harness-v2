"""Deterministic pre-finish checkers for PLE deliverables. Standard library only.

The same file runs harness-side (imported) and inside any task image (shipped to
/tmp/ple_tools/ple_gates.py and run as `python3 ple_gates.py SPEC.json`). Every
check is fail-closed: a claim with no evidence is a failure, not a pass.

    register  every ledger constraint maps to a deliverable row or cell with a verdict
    units     numeric predicates carry compatible units on both sides; verdicts match numbers
    formulas  workbook cells hold no #REF!/#DIV/0!-style errors and no uncalculated formulas
    reconcile one labelled quantity has one value across artifacts and the closing summary
    geometry  no solid overlaps another beyond tolerance (same service included), clearances,
              one connected network per service
    text      graded outputs hold no placeholders (TBD, TODO, None, NaN) or hedges

Geometry input is a neutral JSON (axis-aligned boxes per element; see `check_geometry`).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FAIL, WARN = "fail", "warn"
TEXT_EXT = (".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".html", ".xml", ".py")
DOC_EXT = (".docx", ".xlsx", ".xlsm", ".dxf") + TEXT_EXT
DRIFT_TOL = 0.005
VERDICT = re.compile(r"\b(PASS|FAIL|OK|NG|COMPLIES|COMPLIANT|SATISFIED|NOT SATISFIED|EXCEEDS)\b", re.I)
PLACEHOLDER = re.compile(r"\b(TBD|TBC|TODO|FIXME|XXX|lorem ipsum|placeholder|to be determined|to be confirmed)\b|\?\?\?",
                         re.I)
NULL_CELL = re.compile(r"^\s*(None|null|NaN|nan|#N/A|undefined)\s*$")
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
            for rid, target in re.findall(r'<Relationship[^>]*Id="([^"]+)"[^>]*Target="([^"]+)"', rels):
                targets[rid] = "xl/" + target.lstrip("/").removeprefix("xl/")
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


def check_register(ledger: list[dict[str, Any]], artifacts: list[Artifact], report: Report) -> None:
    """Every constraint: complete ledger fields, a decided status, and a deliverable row with a verdict."""
    if not ledger:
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
                report.add("text", "null_cell", FAIL, f"{art.name} {loc} holds a null/NaN cell", f"{art.name} {loc}")
            _add_hedge(report, text, f"{art.name} {loc}", deliverable=True)
    for line in (summary or "").splitlines():
        _add_hedge(report, line, "closing summary")


def _add_hedge(report: Report, text: str, where: str, deliverable: bool = False) -> None:
    severity = hedge_severity(text, deliverable)
    if severity == FAIL:
        report.add("text", "hedge", FAIL, f"{where}: {text.strip()[:160]}", where)
    elif severity == WARN:
        report.add("text", "caveat", WARN, f"{where}: {text.strip()[:160]}", where)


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


CHECKS = ("register", "units", "formulas", "reconcile", "text", "geometry")


def run(spec: dict[str, Any], artifacts: list[Artifact] | None = None, only: tuple[str, ...] = CHECKS) -> Report:
    """Run the checkers in `only`; spec keys: ledger, artifacts (paths), summary, geometry (path or dict), drift_tol.

    `artifacts` may be passed in memory instead of the spec's paths.
    """
    report = Report()
    artifacts = load_artifacts(spec.get("artifacts") or []) if artifacts is None else artifacts
    ledger = spec.get("ledger") or []
    if "register" in only:
        if not artifacts:
            report.add("register", "no_artifacts", FAIL, "no readable deliverable was found")
        check_register(ledger, artifacts, report)
    if "units" in only:
        check_units(ledger, report)
    if "formulas" in only:
        check_formulas(artifacts, report)
    if "reconcile" in only:
        check_reconcile(artifacts, spec.get("summary", ""), report, float(spec.get("drift_tol", DRIFT_TOL)))
    if "text" in only:
        check_text(artifacts, spec.get("summary", ""), report)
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


def summary_line(mark: str, report: Report, path: str) -> str:
    """One short stdout line; the full report lives in a file, because exec output is capped (100 KB)."""
    return mark + " " + json.dumps({"red": report.red, "fingerprint": report.fingerprint(),
                                    "count": len(report.findings), "report": path})


def main(argv: list[str]) -> int:
    """Command line, three modes. Full results go to files; stdout carries one short line.

    SPEC.json [ARTIFACTS_JSON] [GEOMETRY]       all gates; writes gates_report.json next to SPEC.json and
                                                prints one PLE_GATES summary line (exit 0)
    --geometry GEOMETRY.json                    clash and topology kernel only, for self-checks: up to 50
                                                tickets and a PLE_GATES summary line; exit 1 when red
    --extract ARTIFACTS_JSON MAX_CHARS [OUT]    plain-text extracts; with OUT they are written there and
                                                PLE_EXTRACT names the file, else PLE_EXTRACT carries them
    """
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
    spec_path = Path(argv[0])
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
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

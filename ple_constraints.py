"""Append-only constraint ledger, obligation mapping and the family-coverage audit (harness side).

The ledger is the agent's contract with itself: every requirement it applies, where the requirement
comes from, how it will be checked and where the deliverable shows the result. Rows are never
edited in place: a change is a new revision with the same id, and the current view is the latest
revision of each id. `constraints.json` in the container mirrors `Ledger.to_json()`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import ple_sweep

REQUIRED = ("id", "family", "binding", "source_span", "predicate", "unit", "deliverable_target",
            "verifier_type", "status", "evidence")
BINDINGS = ("hard", "soft")
STATUSES = ("open", "pass", "fail", "waived")
VERIFIER_TYPES = ("numeric_compare", "register_row", "geometry", "formula", "cross_artifact", "file_check",
                  "qualitative")
FAMILIES = tuple(ple_sweep.FAMILIES) + ("other",)


def validate_row(row: Any) -> list[str]:
    """Reasons a ledger row is malformed (empty list when it is fine)."""
    if not isinstance(row, dict):
        return ["a row must be an object"]
    errors = [f"missing {k}" for k in REQUIRED if k not in row]
    if row.get("binding") not in BINDINGS:
        errors.append(f"binding must be one of {BINDINGS}")
    if row.get("status") not in STATUSES:
        errors.append(f"status must be one of {STATUSES}")
    if row.get("verifier_type") not in VERIFIER_TYPES:
        errors.append(f"verifier_type must be one of {VERIFIER_TYPES}")
    if row.get("family") not in FAMILIES:
        errors.append(f"family must be one of {FAMILIES}")
    span = row.get("source_span")
    if not isinstance(span, dict) or not span.get("file") or not span.get("text") \
            or not (span.get("page") or span.get("line") or span.get("cell")):
        errors.append("source_span needs file, text and a page, line or cell")
    if not isinstance(row.get("evidence"), dict):
        errors.append("evidence must be an object (value, limit, where)")
    if not str(row.get("id", "")).strip():
        errors.append("id must be non-empty")
    return errors


@dataclass
class Ledger:
    revisions: list[dict[str, Any]] = field(default_factory=list)
    obligation_map: dict[str, str] = field(default_factory=dict)  # obligation id -> constraint id or "dismissed: why"
    dismissed_files: dict[str, str] = field(default_factory=dict)  # file -> reason (covers all its obligations)

    def add(self, rows: list[Any]) -> list[str]:
        """Append valid rows (new ids or new revisions); return one error line per rejected row."""
        errors = []
        for k, row in enumerate(rows):
            problems = validate_row(row)
            if problems:
                errors.append(f"row {k} ({row.get('id', '?') if isinstance(row, dict) else '?'}): {'; '.join(problems)}")
                continue
            revision = dict(row)
            revision["revision"] = sum(1 for r in self.revisions if r["id"] == row["id"]) + 1
            self.revisions.append(revision)
        return errors

    def current(self) -> list[dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for r in self.revisions:
            latest[r["id"]] = r
        return list(latest.values())

    def map_obligations(self, mappings: list[Any], dismiss_files: list[Any]) -> list[str]:
        ids = {r["id"] for r in self.revisions}
        errors = []
        for m in mappings:
            if not isinstance(m, dict) or not m.get("obligation"):
                errors.append(f"mapping {m!r} needs obligation and constraint_id or dismiss_reason")
            elif m.get("constraint_id"):
                if m["constraint_id"] not in ids:
                    errors.append(f"{m['obligation']}: constraint {m['constraint_id']} is not in the ledger")
                else:
                    self.obligation_map[m["obligation"]] = m["constraint_id"]
            elif m.get("dismiss_reason"):
                self.obligation_map[m["obligation"]] = f"dismissed: {m['dismiss_reason']}"
            else:
                errors.append(f"{m['obligation']}: give constraint_id or dismiss_reason")
        for d in dismiss_files:
            if isinstance(d, dict) and d.get("file") and d.get("reason"):
                self.dismissed_files[d["file"]] = d["reason"]
            else:
                errors.append(f"dismissal {d!r} needs file and reason")
        return errors

    def to_json(self) -> str:
        return json.dumps({"current": self.current(), "revisions": self.revisions,
                           "obligation_map": self.obligation_map, "dismissed_files": self.dismissed_files}, indent=1)


@dataclass
class CoverageReport:
    unmapped: list[dict[str, Any]]
    empty_families: list[str]

    @property
    def ok(self) -> bool:
        return not self.unmapped and not self.empty_families

    def message(self, limit: int = 15) -> str:
        lines = ["Constraint coverage audit failed."]
        if self.unmapped:
            lines.append(f"{len(self.unmapped)} ranked obligations are neither in the ledger nor dismissed:")
            lines += [f"- {o['id']} {o['file']}"
                      + (f" p{o['page']}" if o.get("page") else "") + f" l{o['line']}: {o['text'][:160]}"
                      for o in self.unmapped[:limit]]
        if self.empty_families:
            lines.append("Families with obligations in the documents but no ledger row: " + ", ".join(self.empty_families))
        lines.append("Record the requirements you apply with record_constraints, map or dismiss each listed "
                     "obligation with map_obligations (a whole superseded or irrelevant document can be dismissed "
                     "at once), then continue.")
        return "\n".join(lines)


def coverage_audit(obligations: list[dict[str, Any]], ledger: Ledger, top_k: int = 40,
                   min_family_hits: int = 2) -> CoverageReport:
    """Top-K ranked obligations must be mapped or dismissed; every family they name needs a ledger row."""
    live = [o for o in obligations if o["file"] not in ledger.dismissed_files][:top_k]
    unmapped = [o for o in live if o["id"] not in ledger.obligation_map]
    counts: dict[str, int] = {}
    for o in live:
        if not str(ledger.obligation_map.get(o["id"], "")).startswith("dismissed"):
            for fam in o.get("families", []):
                counts[fam] = counts.get(fam, 0) + 1
    covered = {r["family"] for r in ledger.current()}
    empty = sorted(f for f, c in counts.items() if c >= min_family_hits and f not in covered
                   and f not in ("code_reference", "format_deliverable"))
    return CoverageReport(unmapped, empty)

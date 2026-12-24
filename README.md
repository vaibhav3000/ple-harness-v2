# ple-harness-v2: a gate-first agent harness for Physical-Engineering's Last Exam

Entry for the Kaggle competition "Google - Agent Harness on Physical-Engineering's Last Exam" (PLE). The harness
is one generic tool-calling loop with no task-specific branches. Its main idea: an engineering deliverable is
graded by parsers, so before the agent may finish, deterministic checks confirm that every file is complete,
consistent and written in a form the parsers read. Each failed check becomes a repair ticket for the model.

- `model_api`: `google-cloud/gemini-4-carbon` (see `submission.yaml`)
- Harness source commit: `342a76a` (recorded with per-file SHA-256 hashes in `HARNESS_MANIFEST.json`)
- License: Apache-2.0

## How it works

`serve.py` picks the harness from `PLE_HARNESS` (`v2` by default, `v1` for the earlier version) and hands the
session loop to it. Harness v2 (`harness_v2.py`) runs, in order:

1. **Phase 0, zero tokens.** `ple_sweep.py` runs inside the task container and writes a file manifest
   (`WORKSPACE_MANIFEST.json`) and ranked candidate obligations with file, page and line spans.
2. **Survey, then work.** Planning waits until the files the instruction names have been read. `read_file`
   renders office files: workbook sheets with headers and first rows, Word tables, PDF text, DXF layers and
   coordinates.
3. **Constraint ledger.** `ple_constraints.py` keeps an append-only ledger of the requirements the agent applies,
   each with its source span. A coverage audit holds `finish` until the top-ranked obligations are mapped.
4. **Finish gate.** `ple_gates.py` (standard library only) checks the deliverables: register rows with verdicts,
   units on both sides, no error or uncached formulas, one value per quantity across files, no placeholders, a
   clash and topology kernel for routing tasks, a content check (no stub files, sheets with data rows), and a
   register form check. The gate runs at most 5 rounds; a thrash breaker accepts after 3 identical red reports,
   and form tickets are shown once.
5. **Guards.** `write_file` cannot replace a valid deliverable with a stub, and a shell command that empties a
   populated deliverable is reverted once.
6. **Context and cost.** A clean-context critic, compaction that keeps the plan, budget tranches priced from
   `HARNESS_PRICE_IN`, `HARNESS_PRICE_OUT` and `HARNESS_PRICE_CACHED`, and one `PLE_TELEMETRY` line per run.

Gemini tool-call signatures are kept in the message history, so multi-turn tool use works on Gemini models.

## Files

| File | Purpose |
| --- | --- |
| `serve.py` | Entry point: selects the harness from `PLE_HARNESS` |
| `harness_v2.py` | Default harness: sweep, ledger, gates, guards, critic, compaction, telemetry |
| `harness_v1.py` | Finish gate, checkpoints, salvage and deadline-bounded calls (v2 builds on it) |
| `harness_v0.py` | Base loop: frame validation, HTTP 400 sanitizer, retries, deadline, cost tracking (v1 and v2 build on it) |
| `ple_sweep.py` | Phase 0 workspace sweep (standard library only, runs in the container) |
| `ple_constraints.py` | Constraint ledger, obligation mapping and coverage audit |
| `ple_gates.py` | Deterministic pre-finish checks (standard library only) |
| `taskbridge.py` | Serve protocol, unchanged from the kit's `minimal` sample (Copyright Google LLC, Apache-2.0) |
| `submission.yaml` | Model declaration, install and serve commands, harness settings |
| `requirements.txt` | Pinned `openai` and `websockets` |
| `HARNESS_MANIFEST.json` | Source commit and SHA-256 of every harness file |
| `artifacts/` | Dev-set artifacts written by `kit` (see below) |

## Artifacts

`artifacts/` holds one dev task, `wind-diaphragm-shear`, scored 0.0 by the kit's local grader. It was produced
with harness `ce562f1` driving `qwen3:14b` (open weights, served by Ollama on a free Colab T4), not with the
declared Carbon model: the entry was built at zero cost, and no free route to a listed model allows the requests one
task needs. The trajectory and final message are included.

## Running it

From a checkout of the PLE submission kit:

```bash
uv run python -m kit validate <path-to-this-repo>
uv run python -m kit artifacts <path-to-this-repo>
uv run python -m kit check <path-to-this-repo>
```

`kit check` needs a model proxy for `google-cloud` models (see the kit's `kit/model_proxy/`).

## Tests

The offline test suite (430 tests) and the gate mutation suite (880 injected faults, 320 clean controls) live in
the development workspace, not in this entry.

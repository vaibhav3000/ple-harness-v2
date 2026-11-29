"""Entry point of the PLE submission repo: picks the harness, then hands the session loop to it.

`PLE_HARNESS` selects it: "v2" (default) or "v1". Set it under `env:` in submission.yaml: the kit does
not forward --env-file variables to the harness. The harness modules sit next to this file, with
taskbridge.py from the kit's minimal sample; `package_harness.py` builds that flat folder.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Mapping

HARNESSES = {"v1": "harness_v1", "v2": "harness_v2"}
DEFAULT = "v2"


def select(env: Mapping[str, str] | None = None) -> str:
    """Module name of the harness `PLE_HARNESS` asks for; an unknown value stops before any task starts."""
    choice = (os.environ if env is None else env).get("PLE_HARNESS", DEFAULT).strip().lower() or DEFAULT
    if choice not in HARNESSES:
        raise SystemExit(f"PLE_HARNESS={choice!r}: expected one of {sorted(HARNESSES)}")
    return HARNESSES[choice]


def main() -> None:  # pragma: no cover - needs taskbridge and the evaluator
    importlib.import_module(select()).main()


if __name__ == "__main__":  # pragma: no cover
    main()

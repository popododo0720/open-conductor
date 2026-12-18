#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

python3 -m compileall -q src tests
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m open_conductor validate-contract overlay overlays/example/overlay.example.json

python3 - <<'PY'
import json
import sys
import tokenize
from pathlib import Path

sys.path.insert(0, "src")
from open_conductor.contracts import validate_public_hygiene

for schema_file in sorted(Path("contracts").glob("*.schema.json")):
    payload = json.loads(schema_file.read_text(encoding="utf-8"))
    if payload.get("$schema") != "https://json-schema.org/draft/2020-12/schema":
        raise SystemExit(f"{schema_file}: invalid $schema")
    validate_public_hygiene(payload, field=str(schema_file))

for py_root in (Path("src"), Path("tests")):
    for py_file in sorted(py_root.rglob("*.py")):
        with py_file.open("rb") as fh:
            for tok in tokenize.tokenize(fh.readline):
                if tok.type == tokenize.COMMENT:
                    raise SystemExit(f"{py_file}:{tok.start[0]}: unexpected comment {tok.string!r}")

for tracked in sorted(Path(".").rglob("*")):
    if not tracked.is_file():
        continue
    if ".git" in tracked.parts or "__pycache__" in tracked.parts:
        continue
    if tracked.suffix in {".json", ".md", ".toml", ".yml", ".yaml", ".sh"}:
        validate_public_hygiene(tracked.read_text(encoding="utf-8"), field=str(tracked))

print("hygiene-and-schema-check: ok")
PY

if command -v ruff >/dev/null 2>&1; then
    ruff check src tests
fi

if command -v mypy >/dev/null 2>&1; then
    mypy src tests
fi

if [ -d specs ] && find specs -name '*.tla' | grep -q .; then
    bunx everystate@0.4.6 -workers auto specs/*.tla
fi

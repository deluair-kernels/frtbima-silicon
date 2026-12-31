#!/usr/bin/env bash
# Executable 7-gate local CI verification for frtbima-silicon (zero hosted GitHub Actions).
unset PYTHONOPTIMIZE
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON_BIN:-python3}"
if [[ -z "${PYTHON_BIN:-}" ]] && ! "$PY" -c "import numpy, scipy, pytest" 2>/dev/null; then
    export PYTHON_BIN=python
    exec uv run --no-project --with numpy --with scipy --with pytest --with ruff bash scripts/verify.sh
fi
export PYTHONPATH="$ROOT"
"$PY" -c "import numpy, scipy, pytest"

echo "=== Gate 1: Rebuild Raw ARM64+NEON Mach-O & Matched C -O3 Baselines ==="
"$PY" silicon/build_frtbima.py
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/frtbima_c.c -o baselines/c/frtbima_c -lm
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror baselines/c/frtbima_c.c -o baselines/c/frtbima_c_scalar -lm

echo "=== Gate 2: Binary Hygiene (16-32 KiB, codesign -vvv, nm -u empty, otool -tvj audit) ==="
SIZE=$(stat -f%z dist/frtbima_arm64)
echo "dist/frtbima_arm64 size: ${SIZE} bytes"
test "$SIZE" -ge 16384
test "$SIZE" -le 32768
codesign -vvv dist/frtbima_arm64
for baseline in baselines/c/frtbima_c baselines/c/frtbima_c_scalar; do
    test -x "$baseline"
    file "$baseline" | grep -F 'Mach-O 64-bit executable arm64'
done
NM_OUT=$(nm -u dist/frtbima_arm64 2>/dev/null)
test -z "$NM_OUT"
NEON_COUNT=$(otool -tvj dist/frtbima_arm64 | grep -c '\.2d\|\.16b' || true)
MOV_SP=$(otool -tvj dist/frtbima_arm64 | grep -cE '(^|[[:space:]])mov[[:space:]]+x[0-9]+,[[:space:]]*sp($|[[:space:]])' || true)
ANY_X18=$(otool -tvj dist/frtbima_arm64 | grep -cE '(^|[^a-zA-Z0-9_])[xw]18([^a-zA-Z0-9_]|$)' || true)
BAD_SP=$(otool -tvj dist/frtbima_arm64 | grep -E '(^|[^a-zA-Z0-9_])sp([^a-zA-Z0-9_]|$)' | grep -cvE '(add|sub)[[:space:]]+sp,[[:space:]]*sp,[[:space:]]*#|\[sp(,|\])|add[[:space:]]+x[0-9]+,[[:space:]]*sp,[[:space:]]*#' || true)
BAD_LONG=$(otool -tvj dist/frtbima_arm64 | grep -c $'\t\.long\t' || true)
echo "Disasm audit: NEON=${NEON_COUNT}, mov_x_sp=${MOV_SP}, x18=${ANY_X18}, bad_sp=${BAD_SP}, .long=${BAD_LONG}"
test "$NEON_COUNT" -ge 35
test "$MOV_SP" -eq 0
test "$ANY_X18" -eq 0
test "$BAD_SP" -eq 0
test "$BAD_LONG" -eq 0

echo "=== Gate 3: Replay real books, verify receipt, sources, parity and README ==="
"$PY" scripts/benchmark.py --check

echo "=== Gate 4: Full Analytical Identity, 3-Way Parity & Safety Pytest Suite ==="
"$PY" -m pytest -q tests/

echo "=== Gate 5: Static Lint (ruff) ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check silicon/ scripts/ tests/
else
    uvx ruff check silicon/ scripts/ tests/
fi

echo "=== Gate 6: Local-Only CI Guard (Zero Hosted GitHub Actions) ==="
test ! -d "$ROOT/.github/workflows"
test -z "$(find "$ROOT" -maxdepth 3 -path '*/.github/workflows/*' 2>/dev/null || true)"

"$PY" - <<'CHECK'
import pathlib
import subprocess

junk = {".status", ".prompt.txt", ".runner.sh", ".run.log", ".events.jsonl", ".last.md",
        "target", "__pycache__"}
paths = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
for name in filter(None, paths):
    path = pathlib.Path(name)
    if junk.intersection(path.parts) or path.suffix in {".DONE", ".log", ".dta"}:
        raise SystemExit(f"Tracked runner artifact: {name}")
    if path.stat().st_size > 3_000_000:
        raise SystemExit(f"Oversized file: {name}")
CHECK

echo "=== Gate 7: Secret & Personal-Path Leak Scan ==="
LEAKS=$(grep -rInE '(/Users/[a-zA-Z0-9._-]+|sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}|gho_[a-zA-Z0-9]{20,}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY)' \
    silicon/ baselines/c/frtbima_c.c scripts/ tests/ docs/ data/ benchmarks/ README.md pyproject.toml 2>/dev/null || true)
if [ -n "$LEAKS" ]; then
    echo "ERROR: Secret or personal path leak detected:"
    echo "$LEAKS"
    exit 1
fi

echo "ALL 7 GATES PASSED!"

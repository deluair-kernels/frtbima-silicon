#!/usr/bin/env bash
# Executable 7-gate local CI verification for frtbima-silicon (zero hosted GitHub Actions).
unset PYTHONOPTIMIZE
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Resolve Python interpreter with numpy/scipy/pytest available
PY="${PYTHON_BIN:-/usr/local/bin/python3.13}"
if ! "$PY" -c "import numpy, scipy, pytest" >/dev/null 2>&1; then
    PY="$(command -v python3)"
fi

echo "=== Gate 1: Rebuild Raw ARM64+NEON Mach-O & Matched C -O3 Baselines ==="
PYTHONPATH="$ROOT" "$PY" silicon/build_frtbima.py
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/frtbima_c.c -o baselines/c/frtbima_c -lm
clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror baselines/c/frtbima_c.c -o baselines/c/frtbima_c_scalar -lm

echo "=== Gate 2: Binary Hygiene (16-32 KiB, codesign -vvv, nm -u empty, otool -tvj audit) ==="
SIZE=$(stat -f%z dist/frtbima_arm64)
echo "dist/frtbima_arm64 size: ${SIZE} bytes"
test "$SIZE" -ge 16384
test "$SIZE" -le 32768
codesign -vvv dist/frtbima_arm64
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

echo "=== Gate 3: Verify Rebuilt ARM64 SHA-256 1:1 Against Benchmark Receipt ==="
"$PY" - <<'PY'
import hashlib, json, os, pathlib, struct, sys

root = pathlib.Path(".")
bench = json.loads((root / "data" / "benchmark_results.json").read_text(encoding="utf-8"))
for key in ("arm64", "c_native", "c_scalar"):
    entry = bench["binaries"][key]
    p = root / entry["path"]
    if not p.is_file() or not os.access(p, os.X_OK):
        print(f"ERROR: {key} ({entry['path']}) missing or not executable", file=sys.stderr)
        sys.exit(1)
    raw = p.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if key == "arm64":
        if len(raw) != entry["size_bytes"] or sha != entry["sha256"]:
            print(
                f"ERROR: arm64 mismatch: disk={len(raw)}B/{sha} vs receipt={entry['size_bytes']}B/{entry['sha256']}",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"  {key:8s} ({entry['path']}): {len(raw):,} B sha256={sha[:16]}... EXACT MATCH")
    else:
        magic, cputype = struct.unpack_from("<II", raw, 0)
        if magic != 0xFEEDFACF or cputype != 0x0100000C:
            print(f"ERROR: {key} is not an arm64 Mach-O binary", file=sys.stderr)
            sys.exit(1)
        status = "EXACT MATCH" if sha == entry["sha256"] else "REBUILT (host clang/SDK)"
        print(f"  {key:8s} ({entry['path']}): {len(raw):,} B sha256={sha[:16]}... {status}")
PY

echo "=== Gate 4: Full Analytical Identity, 3-Way Parity & Safety Pytest Suite ==="
PYTHONPATH="$ROOT" "$PY" -m pytest -v tests/

echo "=== Gate 5: Static Lint (ruff) ==="
if command -v ruff >/dev/null 2>&1; then
    ruff check silicon/ scripts/ tests/
else
    uvx ruff check silicon/ scripts/ tests/
fi

echo "=== Gate 6: Local-Only CI Guard (Zero Hosted GitHub Actions) ==="
test ! -d "$ROOT/.github/workflows"
test -z "$(find "$ROOT" -maxdepth 3 -path '*/.github/workflows/*' 2>/dev/null || true)"

echo "=== Gate 7: Secret & Personal-Path Leak Scan ==="
LEAKS=$(grep -rnE '(/Users/[a-zA-Z0-9._-]+|sk-[a-zA-Z0-9]{20,}|ghp_[a-zA-Z0-9]{20,}|gho_[a-zA-Z0-9]{20,}|BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY)' \
    silicon/ baselines/ scripts/ tests/ docs/ data/ README.md pyproject.toml 2>/dev/null || true)
if [ -n "$LEAKS" ]; then
    echo "ERROR: Secret or personal path leak detected:"
    echo "$LEAKS"
    exit 1
fi

echo "ALL 7 GATES PASSED!"

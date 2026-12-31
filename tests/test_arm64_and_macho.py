"""Tests for raw ARM64 encoder guardrails, Mach-O binary hygiene, and codesign validity."""

from __future__ import annotations

import hashlib
import pathlib
import re
import struct
import subprocess

import pytest

from silicon.arm64 import SP, XZR, Arm64Asm
from silicon.build_frtbima import build_frtbima_binary

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "dist" / "frtbima_arm64"


def test_arm64_encoder_rejects_illegal_registers() -> None:
    asm = Arm64Asm()
    with pytest.raises(ValueError, match="x18"):
        asm.movz(18, 1)
    with pytest.raises(ValueError):
        asm.mov(SP, XZR)
    with pytest.raises(ValueError):
        asm.add(31, 0, 1)
    with pytest.raises(ValueError):
        asm.fadd_d(32, 0, 1)


def test_arm64_forward_backward_labels_and_rodata() -> None:
    asm = Arm64Asm()
    asm.add_f64_const("c_val", 3.141592653589793)
    asm.label("start")
    asm.ldr_d_lit(0, "c_val")
    asm.b("end")
    asm.nop()
    asm.label("end")
    asm.cbnz(0, "start")
    asm.ret()
    raw, code_len = asm.assemble()
    assert code_len % 16 == 0
    assert len(raw) == code_len + 8
    (val,) = struct.unpack_from("<d", raw, code_len)
    assert val == pytest.approx(3.141592653589793, rel=0, abs=0)


def test_macho_binary_hygiene_and_reproducibility(tmp_path: pathlib.Path) -> None:
    assert BIN_PATH.is_file(), f"Missing built binary: {BIN_PATH}"
    raw = BIN_PATH.read_bytes()
    assert 16384 <= len(raw) <= 32768, f"Expected 16-32 KiB Mach-O, got {len(raw)} bytes"

    # Reproducibility: rebuilding into tmp_path must match byte-for-byte
    rebuilt = tmp_path / "frtbima_arm64"
    info = build_frtbima_binary(rebuilt)
    assert info["sha256"] == hashlib.sha256(raw).hexdigest()
    assert rebuilt.read_bytes() == raw

    # Mach-O 64-bit ARM64 executable header
    magic, cputype, _, filetype = struct.unpack_from("<IIII", raw, 0)
    assert magic == 0xFEEDFACF
    assert cputype == 0x0100000C
    assert filetype == 2

    # Ad-hoc LC_CODE_SIGNATURE verification
    cs = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], capture_output=True, text=True)
    assert cs.returncode == 0, cs.stderr

    # Zero undefined external symbols (zero libc / zero libm)
    nm = subprocess.run(["nm", "-u", str(BIN_PATH)], capture_output=True, text=True)
    assert nm.stdout.strip() == "", f"Unexpected external imports: {nm.stdout}"

    # Disassembly audit via otool -tvj
    ot = subprocess.run(["otool", "-tvj", str(BIN_PATH)], capture_output=True, text=True, check=True)
    lines = ot.stdout.splitlines()
    bad_long = [ln for ln in lines if "\t.long\t" in ln]
    assert not bad_long, f"Undecodable instruction words: {bad_long[:5]}"

    neon_lines = [ln for ln in lines if ".2d" in ln or ".16b" in ln]
    assert len(neon_lines) >= 35, f"Expected substantial NEON SIMD usage, found {len(neon_lines)}"

    x18_lines = [ln for ln in lines if re.search(r"(^|[^a-zA-Z0-9_])[xw]18([^a-zA-Z0-9_]|$)", ln)]
    assert not x18_lines, f"Apple ABI reserved register x18 used: {x18_lines[:5]}"

    mov_sp = [ln for ln in lines if re.search(r"(^|\s)mov\s+x\d+,\s*sp($|\s)", ln)]
    assert not mov_sp, f"Illegal mov x*, sp alias found: {mov_sp[:5]}"

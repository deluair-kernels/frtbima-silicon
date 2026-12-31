"""Safety, bounds-validation, TOCTOU aliasing, and malformed-input tests for ARM64 & C binaries."""

from __future__ import annotations

import os
import pathlib
import struct
import subprocess

import numpy as np
import pytest

from silicon.protocol import (
    INPUT_HEADER_FMT,
    INPUT_MAGIC,
    BatchConfig,
    DeskInput,
    generate_synthetic_portfolio,
    pack_batch,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARIES = [
    ROOT / "dist" / "frtbima_arm64",
    ROOT / "baselines" / "c" / "frtbima_c",
]


def _valid_payload() -> bytes:
    cfg = BatchConfig(window_len=10, hist_len=12, stress_stride=2, n_nmrf_other=2, nmrf_scenarios=4)
    desks = generate_synthetic_portfolio(2, cfg, seed=1)
    return pack_batch(cfg, desks)


@pytest.mark.parametrize("binary", BINARIES, ids=["arm64", "c_native"])
def test_bad_argc_exits_1(binary: pathlib.Path) -> None:
    p = subprocess.run([str(binary)], capture_output=True)
    assert p.returncode == 1
    p2 = subprocess.run([str(binary), "only_one_arg"], capture_output=True)
    assert p2.returncode == 1


@pytest.mark.parametrize("binary", BINARIES, ids=["arm64", "c_native"])
def test_missing_or_tiny_input_exits_2(binary: pathlib.Path, tmp_path: pathlib.Path) -> None:
    out_p = tmp_path / "out.bin"
    p = subprocess.run([str(binary), str(tmp_path / "nope.bin"), str(out_p)], capture_output=True)
    assert p.returncode == 2
    assert not out_p.exists()

    tiny = tmp_path / "tiny.bin"
    tiny.write_bytes(b"short")
    p2 = subprocess.run([str(binary), str(tiny), str(out_p)], capture_output=True)
    assert p2.returncode == 2


@pytest.mark.parametrize("binary", BINARIES, ids=["arm64", "c_native"])
def test_aliasing_guard_preserves_input(binary: pathlib.Path, tmp_path: pathlib.Path) -> None:
    raw = _valid_payload()
    in_p = tmp_path / "data.bin"
    in_p.write_bytes(raw)

    # Direct same path
    p = subprocess.run([str(binary), str(in_p), str(in_p)], capture_output=True)
    assert p.returncode == 7
    assert in_p.read_bytes() == raw

    # Symlink alias
    sym_p = tmp_path / "sym.bin"
    sym_p.symlink_to(in_p)
    p2 = subprocess.run([str(binary), str(in_p), str(sym_p)], capture_output=True)
    assert p2.returncode == 7
    assert in_p.read_bytes() == raw

    # Hardlink alias
    hard_p = tmp_path / "hard.bin"
    os.link(in_p, hard_p)
    p3 = subprocess.run([str(binary), str(in_p), str(hard_p)], capture_output=True)
    assert p3.returncode == 7
    assert in_p.read_bytes() == raw


@pytest.mark.parametrize("binary", BINARIES, ids=["arm64", "c_native"])
@pytest.mark.parametrize(
    "mutator",
    [
        "bad_magic",
        "bad_version",
        "bad_flags",
        "zero_desks",
        "window_1",
        "hist_lt_window",
        "zero_stride",
        "nmrf_zero_scenarios",
        "bad_es_alpha_0",
        "bad_es_alpha_1",
        "bad_es_alpha_nan",
        "bad_var_alpha_nan",
        "truncated_payload",
        "trailing_bytes",
    ],
)
def test_corrupt_headers_and_sizes_exit_3(
    binary: pathlib.Path, mutator: str, tmp_path: pathlib.Path
) -> None:
    raw = bytearray(_valid_payload())
    fields = list(struct.unpack_from(INPUT_HEADER_FMT, raw, 0))
    # [magic, ver, flags, n_desks, W, H, stride, n_cr, n_eq, n_oth, M, es_alpha, var_alpha]
    if mutator == "bad_magic":
        fields[0] = b"BADMAGIC"
    elif mutator == "bad_version":
        fields[1] = 99
    elif mutator == "bad_flags":
        fields[2] = 1
    elif mutator == "zero_desks":
        fields[3] = 0
    elif mutator == "window_1":
        fields[4] = 1
    elif mutator == "hist_lt_window":
        fields[5] = fields[4] - 1
    elif mutator == "zero_stride":
        fields[6] = 0
    elif mutator == "nmrf_zero_scenarios":
        fields[10] = 0
    elif mutator == "bad_es_alpha_0":
        fields[11] = 0.0
    elif mutator == "bad_es_alpha_1":
        fields[11] = 1.0
    elif mutator == "bad_es_alpha_nan":
        fields[11] = float("nan")
    elif mutator == "bad_var_alpha_nan":
        fields[12] = float("nan")

    struct.pack_into(INPUT_HEADER_FMT, raw, 0, *fields)
    if mutator == "truncated_payload":
        raw = raw[:-8]
    elif mutator == "trailing_bytes":
        raw.extend(b"\x00" * 8)

    in_p = tmp_path / f"bad_{mutator}.bin"
    out_p = tmp_path / f"out_{mutator}.bin"
    in_p.write_bytes(bytes(raw))
    p = subprocess.run([str(binary), str(in_p), str(out_p)], capture_output=True)
    assert p.returncode == 3, f"{binary.name} {mutator} returned {p.returncode}"
    assert not out_p.exists()


@pytest.mark.parametrize("binary", BINARIES, ids=["arm64", "c_native"])
def test_nan_inside_data_terminates_cleanly(binary: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """NaN values in P&L arrays must never cause an infinite loop or crash."""
    w = 30
    cfg = BatchConfig(window_len=w, hist_len=w, n_nmrf_other=2, nmrf_scenarios=4)
    rng = np.random.default_rng(7)
    d = DeskInput(
        full_curr_pnl=rng.normal(0, 1, (5, w)),
        red_curr_pnl=rng.normal(0, 1, (5, w)),
        red_hist_pnl=rng.normal(0, 1, (5, w)),
        class_es=np.zeros(5),
        nmrf_lh_days=np.array([20.0, 40.0]),
        nmrf_pnl=rng.normal(0, 1, (2, 4)),
        hpl=rng.normal(0, 1, w),
        rtpl=rng.normal(0, 1, w),
        bt_pnl=rng.normal(0, 1, w),
        bt_var=np.full(w, 2.0),
        bt_es=np.full(w, 2.5),
    )
    d.full_curr_pnl[0, 3] = float("nan")
    d.hpl[5] = float("nan")
    d.bt_pnl[2] = float("nan")

    in_p = tmp_path / "nan_in.bin"
    out_p = tmp_path / "nan_out.bin"
    in_p.write_bytes(pack_batch(cfg, [d]))
    p = subprocess.run([str(binary), str(in_p), str(out_p)], capture_output=True, timeout=5)
    assert p.returncode == 0
    assert out_p.is_file()
    assert out_p.read_bytes()[:8] == b"FRTBIMO1"
    assert INPUT_MAGIC == b"FRTBIMA1"

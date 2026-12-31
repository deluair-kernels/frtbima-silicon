"""Cross-engine IEEE-754 parity suite: Raw ARM64+NEON vs C -O3 vs Python/NumPy/SciPy."""

from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest

from silicon.oracle import run_oracle
from silicon.protocol import (
    BatchConfig,
    BatchOutput,
    DeskInput,
    generate_synthetic_portfolio,
    result_to_dict,
    run_binary,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "frtbima_arm64"
C_BIN = ROOT / "baselines" / "c" / "frtbima_c"
C_SCALAR_BIN = ROOT / "baselines" / "c" / "frtbima_c_scalar"


def _assert_outputs_match(a: BatchOutput, b: BatchOutput, label: str, tol: float = 1e-11) -> None:
    assert len(a.desks) == len(b.desks)
    for d in range(len(a.desks)):
        da = result_to_dict(a.desks[d])
        db = result_to_dict(b.desks[d])
        for k, va in da.items():
            vb = db[k]
            if isinstance(va, tuple):
                for idx, (x, y) in enumerate(zip(va, vb, strict=True)):
                    assert abs(x - y) <= tol, f"{label} desk {d} {k}[{idx}]: {x} vs {y}"
            elif isinstance(va, float):
                if math.isnan(va) and math.isnan(vb):
                    continue
                assert abs(va - vb) <= tol, f"{label} desk {d} {k}: {va} vs {vb}"
            else:
                assert va == vb, f"{label} desk {d} {k}: {va} vs {vb}"


@pytest.mark.parametrize(
    ("name", "n_desks", "cfg"),
    [
        (
            "regulatory_250d_batch",
            32,
            BatchConfig(
                window_len=250,
                hist_len=500,
                stress_stride=5,
                n_nmrf_idio_cr=4,
                n_nmrf_idio_eq=4,
                n_nmrf_other=12,
                nmrf_scenarios=20,
            ),
        ),
        (
            "odd_window_neon_tails",
            10,
            BatchConfig(
                window_len=251,
                hist_len=303,
                stress_stride=3,
                n_nmrf_idio_cr=3,
                n_nmrf_idio_eq=5,
                n_nmrf_other=7,
                nmrf_scenarios=15,
            ),
        ),
        (
            "small_window_k0_max_path",
            8,
            BatchConfig(
                window_len=15,
                hist_len=25,
                stress_stride=1,
                n_nmrf_idio_cr=2,
                n_nmrf_idio_eq=1,
                n_nmrf_other=3,
                nmrf_scenarios=5,
            ),
        ),
        (
            "medium_window_topk31_path",
            6,
            BatchConfig(
                window_len=500,
                hist_len=560,
                stress_stride=10,
                n_nmrf_idio_cr=2,
                n_nmrf_idio_eq=2,
                n_nmrf_other=6,
                nmrf_scenarios=40,
            ),
        ),
        (
            "large_window_quickselect_k_ge_32",
            3,
            BatchConfig(
                window_len=1600,
                hist_len=1700,
                stress_stride=50,
                n_nmrf_idio_cr=1,
                n_nmrf_idio_eq=1,
                n_nmrf_other=4,
                nmrf_scenarios=10,
            ),
        ),
        (
            "zero_nmrf_and_975_var",
            8,
            BatchConfig(
                window_len=250,
                hist_len=300,
                stress_stride=10,
                n_nmrf_idio_cr=0,
                n_nmrf_idio_eq=0,
                n_nmrf_other=0,
                nmrf_scenarios=0,
                es_alpha=0.975,
                var_alpha=0.975,
            ),
        ),
    ],
)
def test_three_way_ieee754_parity(name: str, n_desks: int, cfg: BatchConfig) -> None:
    desks = generate_synthetic_portfolio(n_desks, cfg, seed=2026 + n_desks)
    out_py = run_oracle(cfg, desks)
    out_arm = run_binary(ARM_BIN, cfg, desks)
    out_c = run_binary(C_BIN, cfg, desks)
    out_cs = run_binary(C_SCALAR_BIN, cfg, desks)

    _assert_outputs_match(out_arm, out_py, f"{name}:ARM64_vs_Python")
    _assert_outputs_match(out_arm, out_c, f"{name}:ARM64_vs_C_native")
    _assert_outputs_match(out_arm, out_cs, f"{name}:ARM64_vs_C_scalar")


def test_heavy_ties_discrete_pnl_parity() -> None:
    """Exercise heavy ties across ES, KS, and Spearman midranks across all engines."""
    w, h = 250, 350
    cfg = BatchConfig(
        window_len=w,
        hist_len=h,
        stress_stride=5,
        n_nmrf_idio_cr=3,
        n_nmrf_idio_eq=3,
        n_nmrf_other=5,
        nmrf_scenarios=12,
    )
    rng = np.random.default_rng(999)
    desks = []
    for _ in range(8):
        # Integer-quantized P&L values guarantee massive tie groups
        fc = rng.integers(-5, 6, size=(5, w)).astype(np.float64)
        rc = rng.integers(-5, 6, size=(5, w)).astype(np.float64)
        rh = rng.integers(-6, 6, size=(5, h)).astype(np.float64)
        ce = np.array([1.0, 2.0, 0.0, 3.0, 1.5], dtype=np.float64)
        lh = np.array([0.0, 10.0, 20.0, 40.0, 60.0, 120.0, 0.0, 20.0, 40.0, 60.0, 120.0])
        npnl = rng.integers(-4, 3, size=(11, 12)).astype(np.float64)
        hpl = rng.integers(-3, 4, size=w).astype(np.float64)
        rtpl = rng.integers(-3, 4, size=w).astype(np.float64)
        bt_pnl = rng.integers(-4, 5, size=w).astype(np.float64)
        bt_var = np.full(w, 2.5, dtype=np.float64)
        bt_es = np.full(w, 3.5, dtype=np.float64)
        desks.append(
            DeskInput(
                full_curr_pnl=fc,
                red_curr_pnl=rc,
                red_hist_pnl=rh,
                class_es=ce,
                nmrf_lh_days=lh,
                nmrf_pnl=npnl,
                hpl=hpl,
                rtpl=rtpl,
                bt_pnl=bt_pnl,
                bt_var=bt_var,
                bt_es=bt_es,
            )
        )

    out_py = run_oracle(cfg, desks)
    out_arm = run_binary(ARM_BIN, cfg, desks)
    out_c = run_binary(C_BIN, cfg, desks)
    _assert_outputs_match(out_arm, out_py, "ties:ARM64_vs_Python")
    _assert_outputs_match(out_arm, out_c, "ties:ARM64_vs_C")

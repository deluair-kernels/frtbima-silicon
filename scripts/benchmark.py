"""Reproducible same-host benchmark harness for frtbima-silicon.

Benchmarks the raw ARM64+NEON Mach-O kernel (`dist/frtbima_arm64`) against:
  - Symmetric C99 compiled with `clang -O3 -mcpu=native` (`baselines/c/frtbima_c`)
  - Symmetric C99 compiled scalar `clang -O3 -fno-tree-vectorize -fno-slp-vectorize`
  - Pure Python + NumPy + SciPy reference oracle (`silicon/oracle.py`)

Writes verified receipts (including exact binary SHA-256 and cross-engine max abs error)
to `data/benchmark_results.json`.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import math
import pathlib
import platform
import statistics
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import scipy

from silicon.oracle import run_oracle
from silicon.protocol import (
    BatchConfig,
    BatchOutput,
    generate_synthetic_portfolio,
    pack_batch,
    result_to_dict,
    unpack_output,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
ARM_BIN = ROOT / "dist" / "frtbima_arm64"
C_NATIVE_BIN = ROOT / "baselines" / "c" / "frtbima_c"
C_SCALAR_BIN = ROOT / "baselines" / "c" / "frtbima_c_scalar"
OUT_JSON = ROOT / "data" / "benchmark_results.json"


def _cmd_out(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def _sha256_file(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _max_abs_diff(a: BatchOutput, b: BatchOutput) -> tuple[int, float]:
    mismatches = 0
    max_err = 0.0
    for d in range(len(a.desks)):
        da = result_to_dict(a.desks[d])
        db = result_to_dict(b.desks[d])
        for k, va in da.items():
            vb = db[k]
            if isinstance(va, tuple):
                for x, y in zip(va, vb, strict=True):
                    err = abs(x - y)
                    max_err = max(max_err, err)
                    if err > 1e-11:
                        mismatches += 1
            elif isinstance(va, float):
                if math.isnan(va) and math.isnan(vb):
                    continue
                err = abs(va - vb)
                max_err = max(max_err, err)
                if err > 1e-11:
                    mismatches += 1
            elif va != vb:
                mismatches += 1
    return mismatches, max_err


def _bench_binary(
    binary: pathlib.Path,
    in_path: pathlib.Path,
    out_path: pathlib.Path,
    warmup: int,
    runs: int,
) -> tuple[list[float], list[float], BatchOutput]:
    for _ in range(warmup):
        p = subprocess.run([str(binary), str(in_path), str(out_path)], check=True)
        assert p.returncode == 0

    kernel_ms: list[float] = []
    wall_ms: list[float] = []
    last_out: BatchOutput | None = None
    for _ in range(runs):
        t0 = time.perf_counter_ns()
        subprocess.run([str(binary), str(in_path), str(out_path)], check=True)
        t1 = time.perf_counter_ns()
        out = unpack_output(out_path.read_bytes())
        kernel_ms.append(out.kernel_ms)
        wall_ms.append((t1 - t0) / 1e6)
        last_out = out
    assert last_out is not None
    return kernel_ms, wall_ms, last_out


def _bench_oracle(cfg: BatchConfig, desks: list, runs: int) -> tuple[list[float], BatchOutput]:
    # 1 warmup
    run_oracle(cfg, desks)
    times: list[float] = []
    last_out: BatchOutput | None = None
    for _ in range(runs):
        out = run_oracle(cfg, desks)
        times.append(out.kernel_ms)
        last_out = out
    assert last_out is not None
    return times, last_out


def main() -> None:
    cpu_brand = _cmd_out(["sysctl", "-n", "machdep.cpu.brand_string"])
    clang_ver = _cmd_out(["clang", "--version"]).splitlines()[0]

    ot_arm = _cmd_out(["otool", "-tvj", str(ARM_BIN)])
    arm_instr = sum(1 for ln in ot_arm.splitlines() if ln.startswith("00000001"))
    arm_neon = sum(1 for ln in ot_arm.splitlines() if ".2d" in ln or ".16b" in ln)

    workloads: list[dict[str, Any]] = [
        {
            "id": "daily_desk_sweep_64",
            "label": "Daily 64-Desk FRTB-IMA Sweep (W=250, H=500, stride=5, 20 NMRFs/desk)",
            "n_desks": 64,
            "cfg": BatchConfig(
                window_len=250,
                hist_len=500,
                stress_stride=5,
                n_nmrf_idio_cr=4,
                n_nmrf_idio_eq=4,
                n_nmrf_other=12,
                nmrf_scenarios=20,
            ),
            "runs_native": 15,
            "runs_python": 5,
            "seed": 202601,
        },
        {
            "id": "enterprise_256_desks",
            "label": "Tier-1 Bank 256-Desk Sweep (W=250, H=750, stride=5, 20 NMRFs/desk)",
            "n_desks": 256,
            "cfg": BatchConfig(
                window_len=250,
                hist_len=750,
                stress_stride=5,
                n_nmrf_idio_cr=4,
                n_nmrf_idio_eq=4,
                n_nmrf_other=12,
                nmrf_scenarios=20,
            ),
            "runs_native": 11,
            "runs_python": 3,
            "seed": 202602,
        },
        {
            "id": "stress_history_5yr_64",
            "label": "5-Year Daily Rolling Stress Calibration (64 Desks, W=250, H=1250, stride=1)",
            "n_desks": 64,
            "cfg": BatchConfig(
                window_len=250,
                hist_len=1250,
                stress_stride=1,
                n_nmrf_idio_cr=4,
                n_nmrf_idio_eq=4,
                n_nmrf_other=12,
                nmrf_scenarios=20,
            ),
            "runs_native": 9,
            "runs_python": 2,
            "seed": 202603,
        },
    ]

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="frtbima_bench_") as td:
        td_p = pathlib.Path(td)
        for wl in workloads:
            cfg: BatchConfig = wl["cfg"]
            n_desks: int = wl["n_desks"]
            desks = generate_synthetic_portfolio(n_desks, cfg, seed=wl["seed"])
            payload = pack_batch(cfg, desks)
            in_p = td_p / f"{wl['id']}_in.bin"
            out_arm_p = td_p / f"{wl['id']}_arm.bin"
            out_c_p = td_p / f"{wl['id']}_c.bin"
            out_cs_p = td_p / f"{wl['id']}_cs.bin"
            in_p.write_bytes(payload)

            arm_k, arm_w, res_arm = _bench_binary(ARM_BIN, in_p, out_arm_p, 2, wl["runs_native"])
            c_k, c_w, res_c = _bench_binary(C_NATIVE_BIN, in_p, out_c_p, 2, wl["runs_native"])
            cs_k, cs_w, res_cs = _bench_binary(C_SCALAR_BIN, in_p, out_cs_p, 2, wl["runs_native"])
            py_k, res_py = _bench_oracle(cfg, desks, wl["runs_python"])

            mm_py, err_py = _max_abs_diff(res_arm, res_py)
            mm_c, err_c = _max_abs_diff(res_arm, res_c)
            mm_cs, err_cs = _max_abs_diff(res_arm, res_cs)
            assert mm_py == 0 and mm_c == 0 and mm_cs == 0, f"Parity failure in {wl['id']}"

            n_stress_wins = (cfg.hist_len - cfg.window_len) // cfg.stress_stride + 1
            total_es_evals = n_desks * (2 + n_stress_wins) * 5 + n_desks * cfg.n_nmrf

            arm_med = statistics.median(arm_k)
            c_med = statistics.median(c_k)
            cs_med = statistics.median(cs_k)
            py_med = statistics.median(py_k)

            row = {
                "id": wl["id"],
                "label": wl["label"],
                "n_desks": n_desks,
                "window_len": cfg.window_len,
                "hist_len": cfg.hist_len,
                "stress_stride": cfg.stress_stride,
                "stress_windows_per_desk": n_stress_wins,
                "n_nmrf_per_desk": cfg.n_nmrf,
                "total_es_evaluations": total_es_evals,
                "input_bytes": len(payload),
                "runs_native": wl["runs_native"],
                "runs_python": wl["runs_python"],
                "cntfrq_hz": res_arm.cntfrq_hz,
                "arm64_kernel_ms_median": round(arm_med, 4),
                "arm64_kernel_ms_min": round(min(arm_k), 4),
                "arm64_wall_ms_median": round(statistics.median(arm_w), 4),
                "arm64_us_per_desk": round((arm_med * 1000.0) / n_desks, 2),
                "c_native_kernel_ms_median": round(c_med, 4),
                "c_native_wall_ms_median": round(statistics.median(c_w), 4),
                "c_scalar_kernel_ms_median": round(cs_med, 4),
                "python_scipy_ms_median": round(py_med, 4),
                "speedup_vs_python_scipy": round(py_med / arm_med, 2),
                "speedup_vs_c_native": round(c_med / arm_med, 3),
                "speedup_vs_c_scalar": round(cs_med / arm_med, 3),
                "parity_mismatches": 0,
                "max_abs_err_vs_python_scipy": float(f"{err_py:.3e}"),
                "max_abs_err_vs_c_native": float(f"{err_c:.3e}"),
            }
            results.append(row)
            print(
                f"[{wl['id']}] ARM64={arm_med:.3f} ms ({row['arm64_us_per_desk']:.1f} us/desk) | "
                f"C-O3-native={c_med:.3f} ms ({row['speedup_vs_c_native']:.2f}x) | "
                f"Python/SciPy={py_med:.1f} ms ({row['speedup_vs_python_scipy']:.1f}x) | "
                f"max_err={err_py:.2e}"
            )

    receipt = {
        "schema_version": 1,
        "generated_utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "host": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "clang": clang_ver,
        },
        "binaries": {
            "arm64": {
                "path": "dist/frtbima_arm64",
                "size_bytes": ARM_BIN.stat().st_size,
                "instruction_count": arm_instr,
                "neon_instruction_count": arm_neon,
                "sha256": _sha256_file(ARM_BIN),
            },
            "c_native": {
                "path": "baselines/c/frtbima_c",
                "flags": "clang -O3 -mcpu=native -Wall -Wextra -Werror -lm",
                "size_bytes": C_NATIVE_BIN.stat().st_size,
                "sha256": _sha256_file(C_NATIVE_BIN),
            },
            "c_scalar": {
                "path": "baselines/c/frtbima_c_scalar",
                "flags": "clang -O3 -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror -lm",
                "size_bytes": C_SCALAR_BIN.stat().st_size,
                "sha256": _sha256_file(C_SCALAR_BIN),
            },
        },
        "benchmarks": results,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote verified benchmark receipt -> {OUT_JSON}")


if __name__ == "__main__":
    main()

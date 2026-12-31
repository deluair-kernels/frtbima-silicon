"""Matched, interleaved FIMA benchmark and local receipt verification."""

import argparse
import datetime as dt
import gzip
import hashlib
import json
import math
import platform
import shutil
import statistics
import subprocess
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import scipy

from silicon.empirical import CALIBRATION, DATA, ROOT, build_book, describe, load_panel
from silicon.oracle import run_oracle
from silicon.protocol import pack_batch, unpack_output

RECEIPT = ROOT / "benchmarks/results.json"
NATIVE = {"arm64": "dist/frtbima_arm64", "clang": "baselines/c/frtbima_c"}
ENGINES = [*NATIVE, "python"]
FLAGS = ["-O3", "-mcpu=native", "-Wall", "-Wextra", "-Werror"]
RUNS = 9
LIMIT = 1e-10
STRIDES = (1, 5)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def compare(outputs):
    arm = outputs["arm64"]
    errors = {}
    for engine, out in outputs.items():
        if (out.window_len, out.hist_len) != (arm.window_len, arm.hist_len):
            raise ValueError("inconsistent output dimensions")
        worst = 0.0
        for i, (x, y) in enumerate(zip(arm.desks, out.desks, strict=True)):
            for key, a in asdict(x).items():
                b = getattr(y, key)
                for left, right in zip(np.atleast_1d(a), np.atleast_1d(b), strict=True):
                    if key in ("acerbi_z1", "pla_spearman") and math.isnan(left) and math.isnan(right):
                        if key == "acerbi_z1" and x.bt_exceptions:
                            raise ValueError("undefined Z1 despite breaches")
                        continue
                    delta = abs(float(left) - float(right))
                    if not math.isfinite(delta) or delta > LIMIT or (isinstance(a, int) and a != b):
                        raise ValueError(f"{engine} desk {i} {key}: {left} vs {right}")
                    worst = max(worst, delta)
        errors[engine] = worst
    return errors


def measure(cfg, desks, folder, runs):
    payload = pack_batch(cfg, desks)
    source = folder / "in.bin"
    source.write_bytes(payload)
    samples = {e: [] for e in ENGINES}
    ticks = {e: [] for e in ENGINES}
    elapsed = {e: [] for e in ENGINES}
    frequencies = {}
    errors = dict.fromkeys(ENGINES, 0.0)
    checksums = {}
    for iteration in range(-1, runs):
        outputs = {}
        shift = iteration % len(ENGINES)
        for engine in ENGINES[shift:] + ENGINES[:shift]:
            before = time.perf_counter_ns()
            if engine == "python":
                out = run_oracle(cfg, desks)
            else:
                dest = folder / f"{engine}-{iteration}.bin"
                subprocess.run([ROOT / NATIVE[engine], source, dest], check=True)
                out = unpack_output(dest.read_bytes())
            wall = (time.perf_counter_ns() - before) / 1e6
            if frequencies.setdefault(engine, out.cntfrq_hz) != out.cntfrq_hz or out.kernel_ms > wall:
                raise ValueError(f"inconsistent timer for {engine}")
            if (len(out.desks), out.window_len, out.hist_len) != (len(desks), cfg.window_len, cfg.hist_len):
                raise ValueError("unexpected output shape")
            if out.kernel_ms <= 0:
                raise ValueError("invalid kernel timing")
            outputs[engine] = out
            if iteration >= 0:
                samples[engine].append(out.kernel_ms)
                ticks[engine].append(out.kernel_ticks)
                elapsed[engine].append(wall)
        for engine, err in compare(outputs).items():
            errors[engine] = max(errors[engine], err)
            out = outputs[engine]
            checksum = math.fsum(r.es_base_capital for r in out.desks)
            if checksums.setdefault(engine, checksum) != checksum:
                raise ValueError(f"unstable checksum for {engine}")
    medians = {e: statistics.median(times) for e, times in samples.items()}
    diffs = {e: abs(v - checksums["arm64"]) for e, v in checksums.items()}
    if max(diffs.values()) > LIMIT:
        raise ValueError("checksum tolerance exceeded")
    return {
        "config": asdict(cfg),
        "desks": len(desks),
        "desk_dates": cfg.hist_len * len(desks),
        "windows": len(desks) * (1 + (cfg.hist_len - cfg.window_len) // cfg.stress_stride),
        "input_sha256": digest(payload),
        "input_bytes": len(payload),
        "timer_hz": frequencies,
        "kernel_ticks": ticks,
        "elapsed_ms": elapsed,
        "samples_ms": samples,
        "median_ms": medians,
        "speedup": {e: v / medians["arm64"] for e, v in medians.items()},
        "max_abs_error": errors,
        "checksum_sum_es_base_capital": checksums,
        "checksum_abs_diff": diffs,
    }, outputs["arm64"]


def tables(receipt):
    lines = [
        "| Stride | Windows | Engine | Median ms | ARM speedup | Max abs. difference | Checksum difference |",
        "|---:|---:|---|---:|---:|---:|---:|",
    ]
    names = {"arm64": "ARM64+NEON", "clang": "Clang native", "python": "NumPy/SciPy"}
    for row in receipt["benchmarks"]:
        for engine in ENGINES:
            lines.append(
                f"| {row['config']['stress_stride']} | {row['windows']:,} | {names[engine]} "
                f"| {row['median_ms'][engine]:.4f} | {row['speedup'][engine]:.2f}× "
                f"| {row['max_abs_error'][engine]:.3g} | {row['checksum_abs_diff'][engine]:.3g} |"
            )
    lines.extend(
        [
            "",
            "| Focus | Full ES | Reduced ES | Stress ES | Scaled ES | SES | Spearman | KS | PLA | 99% breaches | Stress scenario end dates |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|",
        ]
    )
    for row in receipt["findings"]:
        if row["industry"] in ("Oil", "Banks", "Chips", "Steel", "Food"):
            zone = ["Green", "Amber", "Red"][row["pla_zone"]]
            lines.append(
                f"| {row['industry']} | {row['es_fc']:.3%} | {row['es_rc']:.3%} | {row['es_rs']:.3%} "
                f"| {row['es_scaled']:.3%} | {row['ses_total']:.3%} | {row['pla_spearman']:.4f} "
                f"| {row['pla_ks']:.3f} | {zone} | {row['bt_exceptions']} "
                f"| {row['stress_first_end']} to {row['stress_last_end']} |"
            )
    return "\n".join(lines)


def check(saved, current):
    if saved["data"] != current["data"] or saved["sources"] != current["sources"]:
        raise ValueError("data or code changed since measurement")
    if saved["binaries"]["arm64"] != current["binaries"]["arm64"]:
        raise ValueError("Mach-O differs from benchmark")
    assert saved["runs"] == RUNS and saved["tolerance"] == LIMIT and saved["warmups"] == 1
    manifest = (ROOT / "data/MANIFEST.md").read_text()
    assert all(saved["data"][key] in manifest for key in ("sha256", "csv_sha256"))
    for row, fresh in zip(saved["benchmarks"], current["benchmarks"], strict=True):
        for key in ("config", "desks", "desk_dates", "windows", "input_bytes"):
            if row[key] != fresh[key]:
                raise ValueError(f"workload mismatch: {key}")
        for e in ENGINES:
            samples = row["samples_ms"][e]
            assert len(samples) == RUNS and all(math.isfinite(v) and v > 0 for v in samples)
            for ticks, ms, wall in zip(row["kernel_ticks"][e], samples, row["elapsed_ms"][e], strict=True):
                assert ticks / row["timer_hz"][e] * 1000 == ms <= wall
            assert statistics.median(samples) == row["median_ms"][e]
            assert row["speedup"][e] == row["median_ms"][e] / row["median_ms"]["arm64"]
            assert 0 <= row["max_abs_error"][e] <= LIMIT
            sums = row["checksum_sum_es_base_capital"]
            assert abs(sums[e] - sums["arm64"]) == row["checksum_abs_diff"][e] <= LIMIT
            assert abs(sums[e] - fresh["checksum_sum_es_base_capital"][e]) <= LIMIT
        assert row["speedup"]["clang"] >= 1
        if (
            saved["host"]["numpy"] == current["host"]["numpy"]
            and saved["host"]["cpu"] == current["host"]["cpu"]
        ):
            assert row["input_sha256"] == fresh["input_sha256"]
    for a, b in zip(saved["findings"], current["findings"], strict=True):
        for key, value in b.items():
            if isinstance(value, (float, list, tuple)) and key != "residual_stress_starts":
                np.testing.assert_allclose(a[key], value, atol=LIMIT, rtol=0)
            else:
                assert a[key] == value, key
    assert tables(saved) in (ROOT / "README.md").read_text()
    print("Verified empirical results, medians, checksums, source hashes and README tables")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="replay both workloads without rewriting timings"
    )
    args = parser.parse_args()
    if not args.check:
        subprocess.run(
            ["clang", *FLAGS, "baselines/c/frtbima_c.c", "-o", NATIVE["clang"], "-lm"], cwd=ROOT, check=True
        )
    panel = load_panel(DATA)
    raw = DATA.read_bytes()
    sources = [
        *sorted((ROOT / "silicon").glob("*.py")),
        ROOT / "baselines/c/frtbima_c.c",
        Path(__file__).resolve(),
    ]
    receipt = {
        "schema_version": 2,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "host": {
            "cpu": command("sysctl", "-n", "machdep.cpu.brand_string"),
            "arch": platform.machine(),
            "macos": platform.mac_ver()[0],
            "kernel": platform.release(),
            "logical_cpus": int(command("sysctl", "-n", "hw.ncpu")),
            "ram_bytes": int(command("sysctl", "-n", "hw.memsize")),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "clang": command("clang", "--version").splitlines()[0],
            "Rscript": shutil.which("Rscript"),
        },
        "data": {
            "path": str(DATA.relative_to(ROOT)),
            "sha256": digest(raw),
            "csv_sha256": digest(gzip.decompress(raw)),
            "first": panel.dates[0],
            "last": panel.dates[-1],
            "sessions": len(panel.dates),
            "industries": len(panel.names),
            "dropped": panel.dropped,
            "calibration_end": panel.dates[CALIBRATION - 1],
            "first_scenario_end": panel.dates[CALIBRATION + 9],
        },
        "sources": {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in sources},
        "binaries": {
            e: {
                "path": path,
                "size_bytes": (ROOT / path).stat().st_size,
                "sha256": digest((ROOT / path).read_bytes()),
            }
            for e, path in NATIVE.items()
        },
        "clang_flags": FLAGS + ["-lm"],
        "warmups": 1,
        "runs": 1 if args.check else RUNS,
        "timing": "Rotating engine order. Native CNTVCT_EL0 and Python perf_counter_ns over desk evaluation only.",
        "tolerance": LIMIT,
        "benchmarks": [],
    }
    cfg, desks, meta = build_book(panel)
    for stride in STRIDES:
        with tempfile.TemporaryDirectory() as temp:
            row, output = measure(replace(cfg, stress_stride=stride), desks, Path(temp), receipt["runs"])
        receipt["benchmarks"].append(row)
        if stride == 1:
            receipt["findings"] = [
                describe(panel, name, r, meta[name]) for name, r in zip(meta, output.desks, strict=True)
            ]
        print("Stride", stride, row["median_ms"], flush=True)
    if args.check:
        check(json.loads(RECEIPT.read_text()), receipt)
    else:
        RECEIPT.write_text(json.dumps(receipt, allow_nan=False, indent=2) + "\n")
        print(tables(receipt))


if __name__ == "__main__":
    main()

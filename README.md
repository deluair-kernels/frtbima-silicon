# frtbima-silicon

Zero-dependency Apple Silicon ARM64+NEON Mach-O engine for **Basel III FRTB Internal Models Approach (BCBS MAR30–33)** — matching Bloomberg MARS FRTB-IMA workflows in a **16.24 KiB** (`16,634`-byte) standalone executable emitted directly from pure Python stdlib with inline SHA-256 `LC_CODE_SIGNATURE` and zero `clang`, `as`, `ld`, `libc`, or `libm` dependencies.

## Regulatory Scope (BCBS MAR30–33)

Every desk sweep evaluates all four FRTB-IMA regulatory modules in a single zero-copy `mmap` pass:

1. **Multi-Horizon Liquidity-Adjusted Expected Shortfall & IMCC (MAR33.4–33.15):**
   - Exact Acerbi–Tasche (2002) discrete tail Expected Shortfall at configurable confidence $\alpha$ (default $97.5\%$, $m = (1-\alpha)W$).
   - Five regulatory liquidity horizons $LH \in \{10, 20, 40, 60, 120\}$ days combined via the MAR33.4 square-root cascade:
     $$\mathrm{ES}_{\text{LH}} = \sqrt{\mathrm{ES}_{10}^2 + \mathrm{ES}_{20}^2 + 2\,\mathrm{ES}_{40}^2 + 2\,\mathrm{ES}_{60}^2 + 6\,\mathrm{ES}_{120}^2}$$
   - Sliding historical stress-window search (`red_hist_pnl[5][H]` with configurable stride $S$) locating `stress_start_idx`, reduced-to-full scaling $\mathrm{IMCC}(C) = \mathrm{ES}_{R,S} \cdot (\mathrm{ES}_{F,C}/\mathrm{ES}_{R,C})$, and aggregate $\mathrm{IMCC} = 0.5\,\mathrm{IMCC}(C) + 0.5\sum_{i=1}^5 \mathrm{IMCC}(C_i)$.
2. **Non-Modellable Risk Factors (NMRF) Stress Expected Shortfall (MAR33.16–33.18):**
   - Per-factor stress ES with MAR33.16 20-day minimum liquidity horizon floor $\sqrt{\max(LH_m, 20)/10}$.
   - NEON 2-wide aggregation across zero-correlation idiosyncratic credit and equity buckets plus the $\rho = 0.6$ non-idiosyncratic bucket:
     $$\mathrm{SES} = \sqrt{\sum_i \mathrm{ISES}_{\text{cr}, i}^2 + \sum_j \mathrm{ISES}_{\text{eq}, j}^2 + 0.36\left(\sum_k \mathrm{ISES}_k\right)^2 + 0.64\sum_k \mathrm{ISES}_k^2}$$
3. **Desk-Level P&L Attribution Test (PLAT, MAR32.4–32.10):**
   - Iterative $O(W\log W)$ HeapSort on 16-byte `(f64, u64)` NEON-loadable pairs, exact tie-averaged midranks, NEON 2-wide Pearson correlation ($\rho_S$), and exact tie-aware two-pointer two-sample Kolmogorov–Smirnov statistic ($D_{KS}$).
   - Traffic-light classification: **Green** ($\rho_S > 0.80 \land D_{KS} < 0.09$), **Red** ($\rho_S < 0.70 \lor D_{KS} > 0.12 \lor \mathrm{NaN}$), else **Amber**.
4. **Regulatory VaR & ES Backtesting (MAR32.16–32.40, MAR33.42):**
   - Single-pass NEON 2-wide breach scan ($-X_t > \mathrm{VaR}_t$) producing exception count $x$, first-order Markov transition counts $(n_{00}, n_{01}, n_{10}, n_{11})$, Basel traffic-light zone, and MAR33.42 capital multiplier $m_c \in [1.50, 2.00]$.
   - Inline `< 1 ULP` Cody–Waite + Horner `_ln_f64` (zero `libm`) for exact Kupiec (1995) $\mathrm{LR}_{\text{POF}}$, Christoffersen (1998) $\mathrm{LR}_{\text{IND}} / \mathrm{LR}_{\text{CC}}$, and Acerbi–Szekely (2014) $Z_1, Z_2$.

## Verified Same-Host Benchmarks (Apple M4)

All measurements recorded on **Apple M4** (`macOS-26.7.5-arm64`, Python `3.13.3`, NumPy `2.2.6`, SciPy `1.15.3`, Apple clang `21.0.0`) using hardware `CNTVCT_EL0` (`24 MHz`) kernel timers. Full JSON receipts and binary SHA-256 digests live in [data/benchmark_results.json](data/benchmark_results.json).

| Workload | Total ES Evals | Raw ARM64+NEON (`16.2 KiB`) | `clang -O3 -mcpu=native` (`33.4 KiB`) | `clang -O3` Scalar | Python / NumPy / SciPy | Speedup vs C `-O3` | Speedup vs Python/SciPy | Max Abs Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Daily 64-Desk Sweep** (`W=250, H=500, s=5`) | 18,240 | **5.334 ms** (`83.3 µs/desk`) | 8.186 ms | 8.180 ms | 103.678 ms | **1.54x** | **19.44x** | `8.53e-14` |
| **Tier-1 256-Desk Sweep** (`W=250, H=750, s=5`) | 136,960 | **37.255 ms** (`145.5 µs/desk`) | 66.317 ms | 69.201 ms | 776.202 ms | **1.78x** | **20.83x** | `8.53e-14` |
| **5-Yr Daily Stress Calib.** (`64 desks, H=1250, s=1`) | 322,240 | **72.882 ms** (min `64.39 ms`) | 108.569 ms | 108.407 ms | 1,787.242 ms | **1.49x** | **24.52x** | `8.53e-14` |

### Why Raw ARM64+NEON Beats `clang -O3 -mcpu=native` by 1.49x–1.78x

For the Basel III regulatory window ($W = 250, \alpha = 0.975 \implies m = 6.25, k = 6$), `clang -O3` compiles the top-7 tail tracker as a scalar loop with an unpredictable inner insertion-sort branch (`~25` branch mispredictions per bucket) and L1 scratchpad traffic. `dist/frtbima_arm64` instead holds all 7 worst P&Ls strictly inside FP64 registers `d20..d26`, streams 4 doubles per iteration via 256-bit `ldp q16, q17, [x4], #32` and dual parallel `fminp.2d` reductions (zero `fneg`, zero NEON-to-GP `umov` stalls), and handles tail hits via a 12-instruction branchless `fmin`/`fmax` compare-exchange network.

### Binary Hygiene (`dist/frtbima_arm64`)

- **Size:** `16,634` bytes (`1,524` ARM64 instructions, `48` NEON `.2d`/`.16b` instructions, `344` bytes rodata)
- **External symbols (`nm -u`):** `0` (direct macOS XNU `svc #0x80` syscalls, zero `libc`/`libm`)
- **Code signature (`codesign -vvv`):** Valid inline SHA-256 `LC_CODE_SIGNATURE`
- **SHA-256:** `d61b270f0f7c3d43b636f9e26169bb3b090f1a4ea637bd510bc19c992165eb4a`

## Quickstart

```bash
# 1. Build the standalone ARM64+NEON Mach-O binary from pure Python stdlib
PYTHONPATH=. python3 silicon/build_frtbima.py

# 2. Run the full 7-gate local verification suite (build, hygiene, SHA-256, 56 pytest tests, ruff, guards)
bash scripts/verify.sh

# 3. Re-run same-host benchmarks and regenerate data/benchmark_results.json
PYTHONPATH=. python3 scripts/benchmark.py
```

### Python API Example

```python
from silicon.protocol import BatchConfig, generate_synthetic_portfolio, run_binary

cfg = BatchConfig(
    window_len=250,
    hist_len=500,
    stress_stride=5,
    n_nmrf_idio_cr=4,
    n_nmrf_idio_eq=4,
    n_nmrf_other=12,
    nmrf_scenarios=20,
)
desks = generate_synthetic_portfolio(64, cfg, seed=42)
out = run_binary("dist/frtbima_arm64", cfg, desks)
print(f"64 desks swept in {out.kernel_ms:.3f} ms | desk[0] IMCC={out.desks[0].imcc:.4f}, "
      f"SES={out.desks[0].ses_total:.4f}, PLA zone={out.desks[0].pla_zone}")
```

## Honest Limits & Trade-Offs

- **Platform:** `dist/frtbima_arm64` targets macOS Apple Silicon (ARM64 / XNU BSD syscall ABI). Linux/x86_64 users can run the symmetric C99 baseline (`baselines/c/frtbima_c.c`, adjusting `CNTVCT_EL0` if non-ARM64) or the NumPy/SciPy reference oracle (`silicon/oracle.py`).
- **Single-threaded:** The kernel is deliberately single-core to keep binary size at 16.2 KiB and isolate per-core throughput; multi-desk batches parallelize trivially across processes/shards at the caller layer.
- **Inputs assumed pre-generated:** Like Bloomberg MARS FRTB-IMA aggregation engines, this kernel consumes desk-level scenario P&L vectors (`full_curr_pnl`, `red_curr_pnl`, `red_hist_pnl`, `nmrf_pnl`, `hpl`, `rtpl`, `bt_pnl/var/es`); upstream full-revaluation pricing of derivatives sits outside its scope.
- **DRC (MAR33.19–39):** Default Risk Charge (Monte Carlo obligor copula) is a separate regulatory pillar and is not bundled into this 16.2 KiB market-risk IMA kernel.

## Documentation & License

- Architecture, wire protocol (`FIMA` v1), exit codes, and invariants: [docs/CODEBASE_LEDGER.md](docs/CODEBASE_LEDGER.md)
- License: [MIT](LICENSE)

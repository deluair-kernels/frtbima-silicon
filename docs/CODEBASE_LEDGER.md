# Codebase Ledger — `frtbima-silicon`

Authoritative architectural specification, regulatory mapping, binary layout, and verification invariants.

## 1. Mission & Scope
`frtbima-silicon` implements the Basel III Fundamental Review of the Trading Book — Internal Models Approach (**BCBS MAR30–33**, matching Bloomberg MARS FRTB-IMA) as a standalone, zero-dependency Apple Silicon ARM64+NEON Mach-O executable (`dist/frtbima_arm64`, 16.24 KiB) emitted directly from pure Python stdlib without `clang`, `as`, `ld`, `codesign`, `libc`, or `libm`.

## 2. Regulatory Modules & Mathematical Definitions

| Module | BCBS Reference | Kernel Implementation |
|---|---|---|
| **1. Multi-Horizon Liquidity-Adjusted ES & IMCC** | MAR33.4–33.15 | Exact Acerbi-Tasche (2002) discrete tail ES $\mathrm{ES}_\alpha(L) = \frac{1}{m}\left(\sum_{i=1}^k L_{(i)} + (m-k)L_{(k+1)}\right)$ with $m=(1-\alpha)W$, floored at $0$. Five regulatory horizons $LH \in \{10, 20, 40, 60, 120\}$ combined via NEON cascade $\sqrt{e_0^2 + e_1^2 + 2e_2^2 + 2e_3^2 + 6e_4^2}$. Sliding stress-window search over `red_hist_pnl[5][H]` with stride $S$ locates `stress_start_idx = argmax_s ES_{R,s}`. Reduced-to-full scaling $\mathrm{IMCC}(C) = \mathrm{ES}_{R,S}\cdot(\mathrm{ES}_{F,C}/\mathrm{ES}_{R,C})$. Aggregate $\mathrm{IMCC} = 0.5\,\mathrm{IMCC}(C) + 0.5\sum_{i=1}^5 \mathrm{IMCC}(C_i)$ when constrained class ES values are supplied. |
| **2. NMRF Stress Expected Shortfall (SES)** | MAR33.16–33.18 | Per-factor stress ES with 20-day minimum liquidity horizon floor $\sqrt{\max(LH_m, 20)/10}$ when `lh_days > 0`. NEON 2-wide aggregation across zero-correlation idiosyncratic credit ($\sum \mathrm{ISES}_i^2$), idiosyncratic equity ($\sum \mathrm{ISES}_j^2$), and non-idiosyncratic factors ($\rho=0.6$: $0.36(\sum \mathrm{ISES}_k)^2 + 0.64\sum \mathrm{ISES}_k^2$). |
| **3. P&L Attribution Test (PLAT)** | MAR32.4–32.10 | Iterative $O(W\log W)$ HeapSort on 16-byte `(f64 val, u64 orig_idx)` NEON-loadable pairs for HPL and RTPL, exact 1-based tie-averaged midranks, NEON 2-wide Pearson correlation ($\rho_S$, clamped to $[-1,1]$; NaN on zero-variance series), exact tie-aware two-pointer Kolmogorov-Smirnov walk ($D_{KS} = \max|i-j|/W$). Traffic-light classification: Green ($\rho_S > 0.80 \land D_{KS} < 0.09$), Red ($\rho_S < 0.70 \lor D_{KS} > 0.12 \lor \mathrm{NaN}$), else Amber. |
| **4. VaR/ES Backtesting** | MAR32.16–32.40, MAR33.42 | Single-pass NEON 2-wide breach scan ($-X_t > \mathrm{VaR}_t$) computing exception count $x$, first-order Markov counts $(n_{00}, n_{01}, n_{10}, n_{11})$, and branchless masked Acerbi-Szekely ratio sum $\sum (L_t I_t / \mathrm{ES}_t)$. Basel MAR33.42 multiplier $m_c \in \{1.50, 1.70, 1.76, 1.83, 1.88, 1.92, 2.00\}$. Pure-ARM64 `< 1 ULP` Cody-Waite + Horner `_ln_f64` computes exact Kupiec (1995) $\mathrm{LR}_{\text{POF}}$ and Christoffersen (1998) $\mathrm{LR}_{\text{IND}}, \mathrm{LR}_{\text{CC}}$, plus Acerbi-Szekely (2014) $Z_1, Z_2$. |

## 3. ARM64+NEON Kernel Architecture (`silicon/build_frtbima.py`)
- **Direct XNU Syscall Runtime (`silicon/runtime_helpers.py`):** Uses raw `svc #0x80` traps (`SYS_open`, `SYS_fstat64`, `SYS_stat64`, `SYS_mmap`, `SYS_ftruncate`, `SYS_write`, `SYS_close`, `SYS_exit`) with EINTR retry, partial-write loop, and TOCTOU-free `(st_dev, st_ino)` input==output aliasing prevention (output opened without `O_TRUNC`, `fstat64` verified before `ftruncate`).
- **Register-Resident Branchless Top-7 ES Fast Path (`k == 6`):** For the Basel III regulatory standard ($W=250, \alpha=0.975 \implies m=6.25, k=6$), the 7 worst P&Ls stay in FP64 registers `d20..d26` with zero scratchpad traffic. The array streams 4-wide via 256-bit `ldp q16, q17, [x4], #32` and dual parallel `fminp.2d` reductions; on the ~10% tail hit, a 12-instruction branchless `fmin`/`fmax` compare-exchange network inserts into `d20..d26` with zero inner branch mispredictions.
- **General ES Paths:** `k == 0` uses a direct max scan; `1 <= k <= 31` uses a 4-wide `ldp_q` + `fminp` filter into L1d scratchpad; `k >= 32` uses NEON 2-wide negation + iterative median-of-3 Hoare QuickSelect + deterministic descending sort of the top-$k$ slice so sliding-window `argmax` tie-breaking is 0-ULP consistent across all engines.
- **Hardware Timing:** Serialized `isb` + `mrs cntvct_el0` around the desk loop records exact Apple Silicon tick counts in the output header alongside `cntfrq_el0`.

## 4. Binary Wire Format (`FIMA` v1 — `silicon/protocol.py`)
- **Input (`FRTBIMA1`, 64-byte header + $D$ contiguous FP64 desk payloads):** Strict exact-size validation `file_size == 64 + n_desks * 8 * (15*W + 5*H + 5 + N_nmrf * (1 + M))`.
- **Output (`FRTBIMO1`, 64-byte header + $D \times 256$-byte records):** 32 8-byte fields per desk covering every regulatory output and audit intermediate (`es_fc_buckets[5]`, `stress_start_idx`, `pla_ks_num`, packed Markov transition counts).
- **Exit Codes:** `0` success, `1` bad argc, `2` input open/stat/mmap/tiny-file error, `3` invalid FIMA header or size mismatch, `4` output open/fstat error, `5` ftruncate/write error, `6` mmap allocation failure, `7` input==output alias detected (input preserved untouched).

## 5. File Inventory
- `silicon/arm64.py`: Two-pass AArch64 + NEON FP64 instruction encoder (`SP`/`XZR` sentinel safety, `x18` ban).
- `silicon/macho.py`: Standalone 64-bit ARM64 Mach-O emitter with inline SHA-256 `LC_CODE_SIGNATURE`.
- `silicon/runtime_helpers.py`: Direct XNU `svc #0x80` I/O and `mmap` subroutines.
- `silicon/build_frtbima.py`: Emits `dist/frtbima_arm64`.
- `silicon/protocol.py`: FIMA v1 pack/unpack, validation, runner, and multi-desk portfolio generator.
- `silicon/oracle.py`: Independent Python/NumPy/SciPy reference implementation.
- `baselines/c/frtbima_c.c`: Symmetric C99 baseline compiled `-O3 -mcpu=native` and scalar `-O3`.
- `scripts/benchmark.py`: Same-host benchmark harness emitting `data/benchmark_results.json`.
- `scripts/verify.sh`: 7-gate local CI script (zero GitHub-hosted Actions).
- `tests/`: 56 automated tests covering Mach-O hygiene, closed-form BCBS MAR30–33 identities, 3-way IEEE-754 parity, and safety/aliasing guards.

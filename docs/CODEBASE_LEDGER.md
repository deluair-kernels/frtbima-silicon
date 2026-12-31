# Codebase ledger

## Architecture verified 2026-12-30

`silicon/build_frtbima.py` uses the AArch64 encoder in `silicon/arm64.py`, the Mach-O writer in `silicon/macho.py` and XNU routines in `silicon/runtime_helpers.py`. The executable is a single-threaded, directly emitted arm64 binary with an inline ad hoc signature. The generator requires only the Python standard library. Rebuild with `python3 -m silicon.build_frtbima`.

`silicon/protocol.py` packs and decodes FIMA v1. The low-level packer validates dimensions and shapes. `run_binary` and `run_oracle` additionally reject nonfinite arrays, negative NMRF horizons and nonpositive ES forecasts. Treat direct binary input as trusted finite FP64 scenarios. The legacy wire-level NaN termination check is not a numerical validity guarantee. The synthetic generator remains a test fixture.

`silicon/empirical.py` converts decimal returns from CSV or JSON into scenario arrays. `silicon/oracle.py` computes reference results using blockwise partition, rankdata and empirical CDFs. `baselines/c/frtbima_c.c` is the native C reference. Both native engines read the same file and time the desk loop, including mapped input access. `scripts/benchmark.py` writes [the measurement receipt](../benchmarks/results.json). `scripts/verify.sh` runs the complete local gate.

## Binary contract

The little-endian 64-byte `FRTBIMA1` header has version, flags, desk count D, window W, history H, stride S, three NMRF counts, scenario count M and two confidence levels. N is the sum of the factor counts. Input bytes must equal `64 + 8 D (15 W + 5 H + 5 + N (1 + M))`. Both native readers bound products against the mapped size before multiplication. Confidence levels must give representable tail probabilities strictly between zero and one.

Each desk contains two 5 × W current matrices, a 5 × H reduced history, five constrained class charges, N horizons, an N × M scenario matrix, then HPL, RTPL, realised P&L, VaR and ES vectors of length W. Rows are contiguous. Gains are positive. Forecasts are expressed in loss units. The `FRTBIMO1` output is a 64-byte header plus 256 bytes per desk. Timing ticks and timer frequency belong to the producing process. Four transition counts occupy two packed words. See `DESK_OUTPUT_FMT` and `unpack_output` for field order.

| Exit | Meaning |
|---:|---|
| 0 | Success |
| 1 | Invalid arguments |
| 2 | Input open, stat, mapping or minimum size failure |
| 3 | Header, size or undefined ES scaling |
| 4 | Output open or stat failure |
| 5 | Truncation or write failure |
| 6 | Allocation failure |
| 7 | Input and output point to the same file |

Output opens without truncation, compares the open file's device and inode with the input, then truncates. The writer retries interrupted and partial writes.

## Calculation rules and corrections, 2026-12-30

- **VERIFIED** against [MAR33](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/33/inforce/2023-01-01/published/2020-06-05). The ES input rows are nested ten-day shocks. The variance weights are the horizon increments divided by ten. For a positive reduced current ES, all engines now floor the scaling ratio at one. A zero denominator with positive full or stressed risk is rejected. An all-zero ES triple retains the v1 ratio sentinel zero. Positive constrained charges trigger the half unconstrained plus half sum of constrained charges calculation. All-zero class inputs select the unconstrained result.
- **VERIFIED** against the [MAR33.17 equation](https://www.bis.org/sites/default/files/committees/bcbs/basel-framework-images/MAR33_20220101_13.svg). Credit and equity idiosyncratic charges each use their own Euclidean norm. Add both to the other-factor charge `sqrt(0.36 (sum x)^2 + 0.64 sum(x^2))`. The previous combined square root and the corresponding analytical expectation were incorrect. A zero horizon means pre-scaled. Positive horizons use a 20-day minimum in the square-root-time approximation.
- **VERIFIED** against [MAR32](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/32/inforce/2023-01-01/published/2020-03-27). PLA uses average ranks and a tie-aware two-sample KS distance. Green requires correlation above 0.80 and KS below 0.09. Red requires correlation below 0.70 or KS above 0.12. Other defined combinations are amber. Undefined correlation maps to red by implementation convention. The bank multiplier table is MAR32.9. The desk screen uses more than 12 exceptions at 99% or more than 30 at 97.5%. Breaches use strict loss greater than VaR. Z1 is undefined at zero breaches.
- **VERIFIED** by cross-engine replay. For daily steps with six whole tail observations, ARM retains five cutoffs and five ES values in registers. A bucket is unchanged if both entering and leaving P&Ls exceed the previous seventh minimum or if they are equal to each other. A departing value tied at the boundary otherwise forces a rescan. C uses the same rule. The NEON cascade packs cached values with ZIP1. Other strides use the full search. The ES routine has a maximum-loss path, a short sorted tail path, and QuickSelect followed by ordered tail summation for larger tails. First maximum wins.
- **VERIFIED** using [the source manifest](../data/MANIFEST.md) and the measured book. No missing dates were excluded. The first 500 sessions determine volatility groups and two least-squares projections on three peer baskets. The last 250 one-day observations use strictly preceding forecast windows. A separate JSON replay with a missing return and duplicated observed series excluded that date and returned rank one, with coefficient errors suppressed. All three engines agreed within the benchmark tolerance.
- **VERIFIED** for all 49 portfolios against statsmodels HC0–HC3, month-cluster CRV1 and Bartlett HAC, plus SciPy Spearman and two-sample KS. The maximum absolute difference across those comparisons was below 1e-10. CRV2 and CRV3 use inverse square-root and inverse cluster residual-maker adjustments respectively. CRV3 includes the (G−1)/G factor. The bootstrap resamples circular blocks of paired regression rows. These last three options were exercised without an independent package comparison.

## Verification and limits

The 2026-12-30 local review checked the signed 16,634-byte executable, undefined symbols and disassembly. The receipt uses UTC, which places this evening's measurements on 2026-12-31. The native timer frequencies differed on this host. Each conversion uses its own reported frequency and is checked against wall time. The benchmark rotates engine order, checks every run, and retains full precision for timings and errors. The verification replay checks the data and source digests, recomputes medians and speedups, compares results and enforces README table consistency.

**COULD NOT CONFIRM** proprietary Bloomberg parity or regulatory eligibility. No terminal was available. The example has only equity-return proxies and uses the other-factor SES bucket. The local analytical suite exercises the idiosyncratic buckets. There is no bank-wide actual P&L, supervisory approval workflow, default risk charge or full regulatory capital aggregation. The likelihood-ratio and ES statistics are diagnostics. The internal logarithm uses range reduction and a polynomial, with no global ULP guarantee.

**VERIFIED 2026-12-30.** All seven local gates passed, including the 56 existing tests, both real-book replays and the tracked-file audit. Replay compares the live ES bucket tuple with its JSON array by numerical value. The final nine-run medians and full per-run timings are in the receipt. Rscript was absent from PATH.

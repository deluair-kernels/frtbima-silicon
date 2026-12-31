# frtbima-silicon

A standalone Apple Silicon kernel for liquidity-adjusted expected shortfall (ES), stress-window selection, non-modellable risk factor (NMRF) aggregation, P&L attribution (PLA) and VaR/ES backtesting. Python emits the 16,634-byte ARM64+NEON Mach-O executable from the standard library. It uses direct XNU system calls and has no external symbols. The Python data adapter and statistical reference use NumPy and SciPy.

## What the historical book shows

The [October 2026 French industry panel](data/MANIFEST.md) contains 330,652 daily returns across 49 industries from 2000-01-03 through 2026-10-30. We constructed one portfolio per industry. These are illustrative equity portfolios with assumed liquidity horizons. The returns come from the public data, and the desk weights, reduced models and residual stress scenarios are ours.

Of the 49 portfolios, **46** selected a stress window ending 2020-03-23 and **3** selected one ending 2008-11-20. The PLA screen classified **10 green, 18 amber and 21 red**. Chips had a rank correlation above 0.80 but failed the distribution test with KS of 0.144. In nine portfolios, including Oil, the reduced ES exceeded the full ES. The scaling floor kept their stressed ES from falling.

## Same-host results

The first table compares identical prepared inputs. The second shows selected daily-stride results as of 2026-10-30. ES and SES are percentages of initial portfolio value. The date range covers the endpoints of the overlapping ten-session scenarios in each selected window. [Full results](benchmarks/results.json) include every portfolio, exact timings, hashes and errors.

| Stride | Windows | Engine | Median ms | ARM speedup | Max abs. difference | Checksum difference |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 293,510 | ARM64+NEON | 11.8439 | 1.00× | 0 | 0 |
| 1 | 293,510 | Clang native | 32.2638 | 2.72× | 7.11e-15 | 0 |
| 1 | 293,510 | NumPy/SciPy | 1358.4342 | 114.69× | 7.11e-15 | 0 |
| 5 | 58,702 | ARM64+NEON | 34.1569 | 1.00× | 0 | 0 |
| 5 | 58,702 | Clang native | 82.1153 | 2.40× | 7.11e-15 | 0 |
| 5 | 58,702 | NumPy/SciPy | 281.9575 | 8.25× | 7.11e-15 | 0 |

| Focus | Full ES | Reduced ES | Stress ES | Scaled ES | SES | Spearman | KS | PLA | 99% breaches | Stress scenario end dates |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| Food | 7.526% | 5.966% | 28.577% | 36.050% | 5.728% | 0.8392 | 0.080 | Green | 1 | 2019-03-27 to 2020-03-23 |
| Steel | 10.473% | 6.230% | 33.140% | 55.711% | 13.898% | 0.7873 | 0.100 | Amber | 5 | 2019-03-27 to 2020-03-23 |
| Oil | 5.458% | 5.867% | 26.967% | 26.967% | 20.446% | 0.2420 | 0.148 | Red | 1 | 2019-03-27 to 2020-03-23 |
| Chips | 6.087% | 8.141% | 37.922% | 37.922% | 17.203% | 0.8408 | 0.144 | Red | 3 | 2007-11-27 to 2008-11-20 |
| Banks | 7.025% | 6.696% | 33.650% | 35.303% | 12.961% | 0.8345 | 0.044 | Green | 0 | 2019-03-27 to 2020-03-23 |

**Method.** Apple M5 Max, macOS 27.3.1, Apple Clang 21.0.0 with `-O3 -mcpu=native`, Python 3.12.14, NumPy 2.6.0 and SciPy 1.18.1. Rscript was absent from PATH. Each engine had one warm-up and nine timed runs per stride in rotating order. Speedup is the reference median divided by the ARM median. Native timers use each process's reported counter frequency (ARM 24 MHz, Clang 1 GHz). Python uses `perf_counter_ns`. The comparison covers the four calculations on prepared arrays, excluding file conversion, model fitting, residual period selection, process startup and output I/O. The receipt also records elapsed times around each invocation.

Both native implementations reuse unchanged tails for daily steps. This makes the daily search faster than a five-session stride, which rescans each sampled window. The Python reference partitions blocks of sliding windows, sorts only the selected tails, computes SciPy midranks and compares empirical CDFs. Every run checks every field against ARM, including the winning start, zone codes and transition counts. The checksum sums IMCC plus SES over portfolios as a numerical check only. The maximum absolute tolerance is `1e-10`. No Bloomberg terminal or proprietary MARS calculations were benchmarked.

## Run locally

Use macOS on Apple Silicon with the command-line developer tools, Python 3.11+ and `uv`. Run these commands from the repository root.

```bash
python3 -m silicon.build_frtbima
uv run --no-project --with numpy --with scipy python -m silicon.empirical --industry Banks --inference
./scripts/verify.sh
```

Omit `--industry` for all portfolios. Pass a CSV or JSON path as the positional argument, optionally compressed with gzip. CSV needs a `date` column and at least five distinct return columns. JSON takes an array of objects with the same keys. Use strictly increasing ISO or YYYYMMDD dates and decimal simple returns. The adapter reports and excludes dates with missing values across the panel, including blanks, NaN, null and French sentinels. Horizons count retained sessions. At least 759 complete dates are needed.

For caller-supplied scenarios, use `BatchConfig`, `DeskInput` and `run_binary` in [silicon/protocol.py](silicon/protocol.py), or pass validated binary files directly as `dist/frtbima_arm64 input.bin output.bin`. The [ledger](docs/CODEBASE_LEDGER.md) describes the FIMA v1 layout and limitations.

To remeasure, build the kernel first and run the following command. It recompiles C, overwrites the receipt and prints both tables. Update the README tables after a new measurement. Verification replays both workloads without changing the recorded timings.

```bash
uv run --no-project --with numpy --with scipy python -m scripts.benchmark
```

## Portfolio and risk conventions

1. **Calibration.** The first 500 dates through 2001-12-31 determine fixed peer groups and model coefficients. The focal industry receives 50%. Four equal-weight baskets of the remaining industries, sorted by increasing calibration volatility, receive 12.5% each. The five sleeves have assumed horizons of 10, 20, 40, 60 and 120 days. The reduced model projects the first two weighted sleeves onto the last three by least squares without an intercept. It reports singular values and rank, uses the minimum-norm solution for collinearity and suppresses unidentified coefficient errors.
2. **Stress and scaling.** Compound each industry's returns over ten sessions before applying portfolio weights. Cumulative sleeve sums give the nested risk sets. ES averages the worst 2.5% of losses with fractional boundary weight and a zero floor. Combine squared bucket ES with weights 1, 1, 2, 2, 6 and take the square root. The 6,239 scenario dates per portfolio yield 305,711 portfolio-date observations. The earliest maximum over 250-scenario windows is scaled by `max(1, full_current / reduced_current)`. The example uses a single risk class.
3. **Residual stress.** Each omitted sleeve's projection residual supplies a separate worst 250-scenario window. Both are treated as other NMRFs for illustration. Positive horizons use square-root scaling from ten days with a 20-day minimum. The kernel also accepts pre-scaled scenarios and separate idiosyncratic credit and equity inputs. It adds the three component charges as specified by [MAR33.17](https://www.bis.org/sites/default/files/committees/bcbs/basel-framework-images/MAR33_20220101_13.svg).
4. **Attribution and backtesting.** Full and reduced one-day portfolio returns proxy HPL and RTPL over the final 250 sessions. The lagged empirical VaR and ES forecasts use the preceding 250 returns for each date. The CLI reports 99% and 97.5% exception counts, a desk-limit screen, Kupiec coverage, Christoffersen independence and joint coverage, asymptotic likelihood-ratio p-values, and Acerbi–Székely Z1/Z2 statistics at 99%. Z1 is undefined without exceptions. JSON uses null for undefined statistics.
5. **Optional inference.** `--inference` reports coefficient standard errors for the calibration regressions. Options reported together are HC0–HC3, calendar-month CRV1–CRV3, Bartlett HAC with nine lags and a circular ten-session pairs bootstrap with 499 resamples and seed zero. These describe uncertainty in the projection coefficients.

## Limits

[MAR32](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/32/inforce/2023-01-01/published/2020-03-27) distinguishes bank-wide multipliers from desk eligibility. The example has one hypothetical series, no actual desk P&L and no supervisor-approved factor mapping. The multiplier fields use the bank-wide 250-day 99% table. Other window lengths or confidence levels are research settings.

[MAR33](https://www.bis.org/committees/bcbs/basel-framework/standard/mar/33/inforce/2023-01-01/published/2020-06-05) requires additional evidence and aggregation. The example does not demonstrate reduced-set eligibility, actual non-modellability or idiosyncratic independence. Residual charges can overlap the full portfolio. The one-day capital fields exclude rolling averages, supervisory add-ons, default risk and standardised charges. They cannot be used as filed capital. The kernel consumes scenarios and does no derivative repricing. No ES test critical values are simulated.

[MIT license](LICENSE) for code. See the [data manifest](data/MANIFEST.md) for source attribution.

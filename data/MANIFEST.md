# Daily industry returns

**VERIFIED 2026-12-30** against the [Kenneth R. French Data Library archive](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip), October 2026 CRSP vintage. The [portfolio definitions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html) describe the annual SIC assignment. The archive URL rolls forward.

The committed gzip contains the staged `ff49_daily_2000_2026.csv` byte for byte after decompression. The extract covers 2000-01-03 through 2026-10-30 inclusive, with 6,748 observations plus a header and 50 columns. The first column is the trading date (YYYYMMDD). The remaining 49 are simple daily **value-weighted** returns in decimal units. All 330,652 returns were compared with the first return panel of the archive divided by 100. Maximum absolute floating-point difference was 2.7755575615628914e-17. Dates matched in order. No missing rows were dropped.

| Object | SHA-256 |
|---|---|
| Source ZIP at verification | `40f34cf571d1f6ae4aed9474ef4445adfdd06a34f6bd826b5830853d50d68353` |
| Staged CSV, also decompressed payload | `b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951` |
| [ff49_daily.csv.gz](ff49_daily.csv.gz) | `b49ece100f727e68ee07029f38b2f64ea13e00c22c0b0a2ea870cb7afeb3b7ca` |

Compression used Python 3.12 `gzip.compress(csv_bytes, mtime=0)`. No benchmark scenarios, factor classifications or desk P&Ls are supplied by the data publisher. The repository MIT license applies to code. Source data retain their original attribution and terms.

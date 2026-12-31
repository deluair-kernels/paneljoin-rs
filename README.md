# paneljoin-rs

Join irregular panels, compute window and group statistics, and prune fixed effects from Parquet, Arrow IPC, CSV or JSON. The Rust engine stages ordered partitions in a temporary SQLite database. The CLI writes CSV to stdout. Separate slice kernels operate on arrays already in memory.

## Run

Build with stable Rust and a C compiler for bundled SQLite. These examples run on the included [49-industry daily panel](data/MANIFEST.md).

```sh
cargo build --release --locked --bin paneljoin
export PATH="$PWD/target/release:$PATH"
paneljoin collapse data/ff49.csv.gz industry ret
paneljoin peers data/ff49.csv.gz industry,year ret > peers.csv
paneljoin rolling data/ff49.csv.gz industry day ret 30 0 true > windows.csv
paneljoin fe data/ff49.csv.gz industry+year,day true true > levels.csv
gzip -dc data/ff49.csv.gz | awk -F, 'NR==1 || $5>=0.02 || $5<=-0.02' > events.csv
paneljoin asof data/ff49.csv.gz industry day ret events.csv backward 5 > joined.csv
paneljoin ols data/ff49.csv.gz ret day crv1:industry
```

Set `PANELJOIN_CACHE_MIB` (default 64) and `PANELJOIN_RADIX_BITS` (default 8, range 0–16) for disk operations. The cache target controls SQLite pages. Reader batches, temporary sorting and other allocations add to resident memory. Allow local space for staged rows and indexes.

## Data and semantics

- Use `.parquet` or `.pq`, `.arrow` for IPC files or `.arrows` for streams. Parquet projects required columns. IPC memory depends on producer batch size. Keys and timestamps must be non-null Int64. Measures must be Float64.
- Text readers accept headered `.csv`, an array of objects in `.json` and successive objects in `.jsonl` or `.ndjson`. Append `.gz` for gzip. Requested fields must exist. Numeric strings are accepted. Empty measures, a single dot, NA, N/A, null and NaN are missing. Arrow nulls and NaNs are also missing. Infinity is rejected. Convert timestamps to a common integer unit. The included `day` field counts calendar days. Subtracting YYYYMMDD dates would give incorrect windows.
- Input order is unrestricted. Use zero-based `row` and `right_row` for alignment. Results can arrive in partition order. The engine scatters batches by low hash bits. Ordered disk keys include the entire tuple and original row ID to disambiguate collisions and ties.
- **ASOF** takes input, keys, time, measure, right file, direction and inclusive tolerance. Backward takes the last right row at or before the probe. Forward takes the first at or after it. Nearest breaks equal distances backward. A matched null keeps its row ID. Unmatched right fields are blank. After one seek per left group the merge advances through ordered quotes.
- **Rolling** uses the closed interval [t − before, t + after]. The final flag excludes only the current row. **Peers** excludes it from its entire group. The engine maintains two window endpoints, a compensated sum, centered moments and an ordered index for extrema. It recomputes moments when removing a dominant observation would leave a tiny residual sum of squares.
- **Statistics** skip missing measures. Outputs include count, sum, mean, sample variance, standard deviation, extrema, standard error of the mean and range. Empty sums are zero. Undefined statistics are blank. **Collapse** adds row, missing and distinct counts, first and last in input order, nonmissing counterparts, quartiles and interquartile range. At probability p use rank ceil(np) or average ranks np and np + 1 for integral np, counting from one.
- **FE** separates dimensions with commas and combines columns with `+`. IDs are positive, possibly sparse and local to the input. The first flag repeatedly removes rows incident to degree-one levels. The second keeps the component with most surviving observations, breaking ties by earliest input row. Disk union-find operates on surviving levels.

## Least squares

`paneljoin ols INPUT Y X1,X2 MODE` fits an intercept and drops rows missing any model variable. This command materializes the design in memory. SVD retains singular values above the largest times machine epsilon times max(n, p). Diagnostics include rank, dropped rows, residual sum of squares, maximum leverage and condition number on the retained subspace. With aliased columns the coefficients and standard errors describe the minimum-norm solution. Individual aliased effects are unidentified.

| Mode | Convention |
|---|---|
| `hc0`, `hc1`, `hc2`, `hc3` | Squared residuals, n/(n−rank) correction, or division by (1−leverage) to power one or two |
| `crv1:ID`, `crv2:ID`, `crv3:ID` | One integer cluster key. CRV1 scales by G/(G−1) × (n−1)/(n−rank). CRV2 uses the inverse square root of the within-cluster residual maker. CRV3 uses its inverse and (G−1)/G scaling around the full fit |
| `hac:5` | Bartlett weights through lag 5 in complete-case file order, one series, no finite-sample correction |
| `wild:999:42` | 999 fixed-design wild bootstrap draws using independent Rademacher signs on raw residuals, nonzero seed 42 |

Singular leverage adjustments and fits without residual degrees of freedom fail. FE pruning and OLS are independent commands. OLS does not absorb fixed effects or infer panel boundaries for HAC.

## Empirical results

The [FF49 extract](data/MANIFEST.md) spans January 3, 2000 through October 30, 2026. Coal had the highest sample standard deviation among the 49 series and Food the lowest. These are descriptive statistics of the staged returns.

<!-- measurements -->
Across 330,652 observations, 51,495 industry-days had an absolute return of at least 2%. Each industry has 6,748 daily observations. The table shows arithmetic means and sample standard deviations in percent.

| Industry | Mean | SD | Minimum | Maximum | Days with ≥2% absolute return |
|---|---:|---:|---:|---:|---:|
| Food | 0.0315% | 1.0072% | -8.74% | 9.07% | 320 |
| Coal | 0.0651% | 3.1657% | -19.33% | 21.34% | 2,789 |
| Oil | 0.0530% | 1.7842% | -19.89% | 19.12% | 1,236 |
| Chips | 0.0582% | 1.9623% | -14.03% | 16.85% | 1,477 |
| Banks | 0.0440% | 1.8338% | -16.96% | 16.94% | 1,023 |

## Same-host kernel timings

Median milliseconds per full panel on Apple M4, 9 samples after warmup. Ratios divide each reference time by Rust time. Values below 1 mean the reference was faster.

| Kernel | Rust ms | Clang ms | NumPy ms | R ms | vs Clang | vs NumPy | vs R |
|---|---:|---:|---:|---:|---:|---:|---:|
| Backward | 0.12195 | 0.15170 | 2.73712 | 5.11003 | 1.24× | 22.44× | 41.90× |
| Forward | 0.10637 | 0.15140 | 3.14971 | 4.69899 | 1.42× | 29.61× | 44.18× |
| Nearest | 0.17415 | 0.19330 | 6.23133 | 11.07883 | 1.11× | 35.78× | 63.62× |
| Rolling peers | 0.19740 | 0.22130 | 5.99700 | 7.36404 | 1.12× | 30.38× | 37.31× |
| Pair hash | 0.07301 | 0.07420 | 1.18312 | 55.19509 | 1.02× | 16.20× | 755.97× |

Maximum absolute differences from Rust across every output element follow. Sums include −1 for misses and use zero-based positions within each industry.

| Kernel | Rust sum | Misses | Clang error | NumPy error | R error |
|---|---:|---:|---:|---:|---:|
| Backward | 83,175,511 | 197,529 | 0 | 0 | 0 |
| Forward | 82,832,333 | 198,347 | 0 | 0 | 0 |
| Nearest | 106,427,292 | 157,759 | 0 | 0 | 0 |
| Rolling peers | 3121.3897999999895 | — | 0 | 5.947e-15 | 5.947e-15 |
| Pair hash | 711,083,002,290,361 | — | 0 | 0 | 0 |
<!-- /measurements -->

The [recorded run](benchmarks/results.json) includes raw batch times, versions, input and output SHA-256 digests, checksum differences and results for all 49 industries. ASOF probes each day against days in the same industry with absolute return ≥2%, allowing a five-calendar-day gap. Rolling sums exclude the current return over the trailing 30 calendar days. The pair hash folds industry and day into a 32-bit state.

Each native sample includes four workers processing disjoint groups, ten full passes per worker over its block and thread startup and joins, normalized to one panel pass. Clang uses `-O3 -mcpu=native` and pthreads. Rust uses scoped threads, fat LTO and one codegen unit. Both reuse output buffers. NumPy and base R use one vectorized pass per sample including result allocation. R implements unsigned mixing with exact arithmetic on 16-bit halves. These are in-process throughput measurements on a shared host. They exclude startup of the executables, reading, sorting, group discovery and file output. Small timing differences can change across runs.

The independent DuckDB check compares all backward match IDs, all 330,652 rolling windows and all industry counts, means, standard deviations and extrema with a 1 MiB SQLite cache target. The largest absolute difference in rolling sums was below 10⁻¹⁰. All backward match IDs agreed. The FE example retained 12,397 observations in the largest year. No file-throughput advantage over DuckDB, Polars or Stata is established.

## Library and limits

`paneljoin_core::Engine::run` accepts a path, key expressions, time and value names, an `Operation` and any `Write` destination. Disk operations run on one database connection. The JSON array reader uses a bounded producer queue. Collapse handles one unweighted measure per invocation. String keys, arbitrary Stata options and weights are unsupported. Extreme dynamic ranges can still degrade floating-point removal accuracy.

For one group, `asof` accepts unordered probes and a sorted right slice. It uses NEON binary searches for backward and forward on little-endian ARM64, scalar tails and scalar nearest. `asof_sorted` uses a linear merge when both slices are ordered. Both use `usize::MAX` for misses. `rolling_peer_sum` is a plain floating-point fast path for sorted finite, nonmissing observations. `radix_pair` fuses the first two integer columns, and `radix_columns` handles arbitrary tuples. `grouped_blocks` partitions disjoint output ranges across scoped threads.

## Local verification

Run `./scripts/verify.sh` with Cargo, rustfmt, Clippy, Bash, Clang, uv and Python 3.12. The script uses Rscript when available. It rebuilds and checks parity, reruns the measurements in a temporary directory and checks the saved tables. Use `./scripts/verify.sh --record` to refresh the JSON and README together. See the [codebase ledger](docs/CODEBASE_LEDGER.md).

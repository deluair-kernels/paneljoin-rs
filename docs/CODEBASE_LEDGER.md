# Codebase ledger

## 2026-12-31 · SOTA v2

The previous timing input contained 28,192 time-zone transitions and only exact backward hits. The earlier report covered a single hash column, omitted R, and omitted the spill path from measurement. The transition sample remains a regression test for columnar readers. The current workload uses 330,652 unique industry-day observations from the [staged FF49 extract](../data/MANIFEST.md).

| Path | Responsibilities and invariants |
|---|---|
| `scripts/extract.py`, `data/` | Digest-gated wide-to-long conversion. Each source cell becomes one return observation. Original column order defines integer industry IDs. |
| `crates/paneljoin-core/src/lib.rs` | Unordered-probe binary ASOF, sorted two-way merge, rolling peer sums, hash folding and scoped output partitioning. Little-endian ARM64 NEON paths search eight probes in parallel and fuse four pairs of Int64 keys per vector block. Scalar tails and fallbacks preserve the same semantics. |
| `crates/paneljoin-core/src/text.rs` | Header and projected-field checks, gzip, CSV, streamed JSON arrays and JSON Lines. Projects 16,384 rows per batch. The array visitor has a 256-object queue with backpressure. |
| `crates/paneljoin-core/src/disk.rs` | Typed projection, counting scatter, disk staging and ordered scans. Partitions retain full tuple bytes, timestamp and input position. ASOF seeks per group and keeps two neighboring quotes. Window extrema skip an excluded row through index scans. Shifted moments rebuild from active values on severe cancellation. Collapse uses a partial ordered index for exact quantiles. |
| `crates/paneljoin-core/src/fe.rs` | Tuple interning by dimension, hash and bytes. Partial degree-one index drives recursive peeling. Disk union-find chooses components by surviving row count then first input position. |
| `crates/paneljoin-core/src/inference.rs` | Complete-case SVD, minimum-norm estimates, covariance adjustments and diagnostics. Cluster corrections diagonalize rank-sized Gram matrices. Memory grows with design size. |
| `crates/paneljoin-cli/src/main.rs` | Positional arguments, SQLite cache and partition settings, buffered CSV output. |
| `benchmarks/check.py` | File and inference parity, independent DuckDB SQL, NumPy and SciPy checks. |
| `benchmarks/kernel.rs`, `reference.c`, `reference.R`, `measure.py` | In-process kernel loops on identical native-endian columns, complete output comparison and per-engine timers. Both native engines use four group blocks and reuse output buffers. |
| `benchmarks/report.py` | Recomputes medians and ratios, gates errors and generates README tables from [results.json](../benchmarks/results.json). |

## Verification

Run `./scripts/verify.sh` locally. It rejects hosted workflows and tracked runner debris, checks formatting and strict Clippy, runs release tests, builds the binaries and compiles Clang with native CPU tuning. uv provisions pinned scientific packages. Rscript runs when present. Add `--record` to publish the current run into the working tree. The default checks the saved report without replacing timings.

- Slice tests exercise signed extremes, exact tolerance, empty references, duplicate runs, nearest ties, scalar tails, NEON equivalence and unequal worker blocks.
- File tests force one radix bucket and a 1 MiB cache for collision and edge cases. Coverage includes cross-format joins, null and NaN values, invalid schema and JSON, quartiles, extreme offsets, leave-one-out cancellation, composite IDs, singleton cascades and component ties.
- Full-panel checks use eight radix bits with a 1 MiB cache. DuckDB independently derives industry summaries, backward quote IDs and closed trailing windows. The FE graph decomposes by year. A separate query derives the complete expected largest-component membership. NumPy recomputes a clustered linear trend on the full panel.
- A small rank-deficient design with a missing row checks all nine covariance modes against an observation-space reference, including a deterministic wild bootstrap. Maximum absolute errors and raw kernel samples are stored with hardware and tool versions.

## Dependency follow-up

The initial push surfaced [Dependabot alert 1](https://github.com/deluair/paneljoin-rs/security/dependabot/1) for the Thrift 0.23.0 dependency of Parquet 57.3.3. Arrow and Parquet 60.3.0 remove Thrift from the resolved dependency tree. The report records the lockfile SHA-256 alongside the empirical input digests.

## Boundaries

SQLite cache size is a page budget. Process RSS, disk capacity, billion-row scaling and cross-host throughput are unmeasured. Disk operations are single-connection. Timers isolate pre-grouped slice kernels and do not measure the CLI, database staging or FE graph operations. The comparison does not time Stata, Polars or DuckDB. Unweighted single-measure collapse, numeric keys, one-way clustering and in-memory regression limit incumbent compatibility. HAC follows file order. See the [README](../README.md) for method conventions.

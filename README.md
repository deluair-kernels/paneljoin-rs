# paneljoin-rs

Join timestamped panels, summarize groups, and prune fixed effects from Parquet or Arrow IPC. The Rust library exposes allocation-free slice kernels and a file engine that stages ordered partitions on local disk. The CLI streams CSV to stdout.

## Run

Build with a current stable Rust toolchain and a C compiler for bundled SQLite.

```sh
cargo build --release --locked --bin paneljoin
export PATH="$PWD/target/release:$PATH"
paneljoin asof trades.parquet symbol time bid quotes.arrow backward 1000
paneljoin rolling trades.parquet symbol time price 60000 0 true
paneljoin peers wages.arrow firm,year wage
paneljoin collapse wages.parquet firm,year wage
paneljoin fe wages.parquet worker,firm+year true true
```

Keys and timestamps must be non-null Arrow Int64. Convert dates to a common integer unit before joining. Tolerance and window widths use that unit. The measure must be Float64, with nulls allowed and nonfinite values rejected. Use `.parquet` or `.pq` for Parquet, `.arrows` for IPC streams and `.arrow` for IPC files. Input order is unrestricted. Use zero-based `row` and `right_row` to align output with input files. Partition order can differ from input order.

## Semantics

- **ASOF** matches within the exact key tuple. Backward takes the last right row at or before the probe. Forward takes the first at or after it. Nearest minimizes absolute time distance and breaks ties backward. The tolerance is inclusive. Unmatched right fields are blank. A matched null keeps its row ID.
- **Rolling** uses the closed interval [t − before, t + after]. The last flag excludes the current row, retaining other rows with the same timestamp. **Peers** excludes the current row from its entire group. Three ordered cursors advance the probe and both window endpoints. A disk index maintains extrema.
- **Statistics** skip nulls. Outputs include count, compensated sum, mean, sample variance, standard deviation, minimum and maximum. Removing or adding x with sign s updates the mean by s(x − μ)/n′ and the centered sum of squares by s(x − μ)(x − μ′). Variance divides by n − 1. Empty sums are zero, undefined results blank.
- **Collapse** adds row, missing and distinct counts, first and last in input order, their nonmissing counterparts, quartiles and interquartile range. At probability p, take ordered rank ceil(np) or average ranks np and np + 1 for integral np, counting from one.
- **FE** separates dimensions with commas and forms a joint level with `+`. IDs are positive, possibly sparse and local to the input. The first flag repeatedly removes rows incident to degree-one levels. The second keeps the component with most surviving rows, breaking ties by earliest input row. Union by size and path compression connect the levels of each surviving observation.

## Library

Add `paneljoin-core` from this workspace or the Git repository.

```rust
use paneljoin_core::{asof, Direction, Engine, Operation, Result};
use std::{io, path::Path};

fn match_quotes(quotes: &[i64], trades: &[i64]) -> Vec<usize> {
    let mut positions = vec![usize::MAX; trades.len()];
    asof(quotes, trades, Direction::Backward, 1000, &mut positions);
    positions
}

fn summarize(path: &Path) -> Result<()> {
    let engine = Engine { cache_mib: 64, radix_bits: 8 };
    engine.run(path, &["firm", "year"], "", "wage",
               Operation::Collapse, io::stdout().lock())
}
```

Pass sorted quotes for one group to `asof`. It returns positions through the output buffer, using `usize::MAX` for misses. `radix_first` hashes one column, then `radix_hash` folds each subsequent column into the same buffer. Hash equality alone never establishes identity in the file engine.

## Execution limits

Each batch is scattered by low hash bits into disk-backed SQLite key ranges. Full tuple bytes disambiguate collisions. The file join seeks predecessor and successor records in the ordered index. Slice searches use NEON on little-endian 64-bit ARM with NEON enabled for backward and forward, and scalar binary searches for nearest, tails and other targets.

The cache setting targets SQLite pages. Reader batches, sorting and runtime allocations consume additional memory. Parquet reads project required columns. IPC memory depends on the producer's batch size. Allow local temporary storage for inputs and indexes. Disk execution is single-threaded. Floating-point removal can lose precision in ill-conditioned windows. Collapse handles one unweighted measure per invocation and a fixed set of statistics. Arbitrary Stata options, weights and string keys are outside this interface.

## Kernel measurements

[Measured samples and compiler versions](benchmarks/results.json) on Apple M5 Max. Each median covers 11 timed samples after warmup, normalized per call over 64 calls per sample. Speedup is reference time divided by Rust time.

| Kernel | Rust µs | Clang -O3 µs | NumPy µs | vs C | vs NumPy | Output sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Backward ASOF | 179.263 | 230.906 | 186.378 | 1.29× | 1.04× | 397,529,325 |
| Radix hash | 5.032 | 6.281 | 34.076 | 1.25× | 6.77× | 60,488,683,400,157 |

The input contains 28,192 explicit UTC transition timestamps from the [tzdata 2025.2 distribution](https://pypi.org/project/tzdata/2025.2/), in zone order. ASOF probes a sorted copy, so every probe has an exact match. The hash benchmark processes one Int64 column. All three output arrays agree byte for byte for each kernel. Startup, sorting, file I/O and disk indexes are outside the timers. These results do not establish throughput on large financial panels.

Run `scripts/verify.sh` with Cargo, rustfmt, Clippy, Clang and uv to regenerate the measurements and run the local checks. SciPy independently checks sample variance. NumPy supplies the timed Python kernels.

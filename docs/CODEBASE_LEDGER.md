# Codebase ledger

## Architecture, 2026-12-30

| Module | Responsibilities and invariants |
| --- | --- |
| `crates/paneljoin-core/src/lib.rs` | Slice ASOF, tuple hash, scalar and NEON paths. Each lane maintains base + remaining length ≤ reference length. Tail elements use scalar code. |
| `crates/paneljoin-core/src/disk.rs` | Parquet projection, Arrow IPC, stable radix scatter, temporary SQLite indexes, ASOF seeks, rolling and collapse statistics. Partition, full key, time and input position order rows. Null measures contribute no moments. |
| `crates/paneljoin-core/src/fe.rs` | Exact tuple interning by dimension, hash and bytes. A partial degree-one index drives iterative pruning. Disk union-find ranks components by surviving row count. |
| `crates/paneljoin-cli/src/main.rs` | Positional argument parsing and buffered CSV output. |
| `benchmarks/` | In-process Rust and Clang timing loops, Python parity checks and same-host measurements. |

## Verification scope

Run `scripts/verify.sh` locally. It rejects hosted workflows and tracked runner artifacts, checks formatting and Clippy, runs release tests, builds both binaries, compiles the C reference and regenerates [results.json](../benchmarks/results.json). It requires Cargo with rustfmt and Clippy, Clang, Bash and uv. Numerical libraries and the time-zone corpus are pinned in the script.

The kernel tests cover all directions, tolerance boundaries, duplicates, empty reference slices, signed extremes, composite hashing and scalar tails. Python reads the first 512 recorded transitions for file checks across Parquet row groups and IPC batches. It verifies exact and sparse joins, multi-key collapse, null handling, quartiles, leave-one-out windows, SciPy sample variance, composite IDs and largest-component retention against independent calculations.

## Limits, 2026-12-30

The engine uses temporary disk indexes even for small inputs. No billion-row throughput, peak resident memory or cross-host performance result has been verified. File execution uses scalar indexed searches. The benchmark isolates array search and hashing. The Stata command surface and weighted aggregates are not implemented.

## Verified 2026-12-30

`scripts/verify.sh` exited 0 on Apple M5 Max (arm64). Both Rust tests passed. Formatting, strict Clippy, release builds, file parity and the local-only workflow gate passed. Rust, C and NumPy produced byte-identical arrays across 28,192 probes. The backward position sum was 397,529,325 and the hash sum was 60,488,683,400,157. The README table was rederived from the 11 recorded batch timings per implementation and kernel.

#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob dotglob
workflows=(.github/workflows/*.{yml,yaml})
if (( ${#workflows[@]} )); then
    echo "Hosted workflows are forbidden" >&2
    exit 1
fi
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    artifacts="$(git ls-files -- .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md '*.DONE' '.github/workflows/*.yml' '.github/workflows/*.yaml')"
    if [[ -n "$artifacts" ]]; then
        printf 'Unexpected tracked files\n%s\n' "$artifacts" >&2
        exit 1
    fi
fi
cargo fmt --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --release --locked
cargo build --release --locked --bins
root="$PWD"
bin="$(cd "${CARGO_TARGET_DIR:-target}/release" && pwd)"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
clang -std=gnu11 -O3 -Wall -Wextra -Werror benchmarks/reference.c -o "$tmp/reference"
cd "$tmp"
export UV_CACHE_DIR="${UV_CACHE_DIR:-${TMPDIR:-/tmp}/paneljoin-uv-$UID}"
uv run --no-project --python 3.13 --with numpy==2.6.0 --with scipy==1.18.1 --with pyarrow==27.0.0 --with tzdata==2025.2 python -E "$root/benchmarks/check.py" "$bin"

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
    artifacts="$(git ls-files -- .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md '*.DONE' '.github/workflows/*.yml' '.github/workflows/*.yaml' '*.log' '*.dta' 'target/*' '*/target/*' '__pycache__/*' '*/__pycache__/*' '*.pyc')"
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
clang -std=gnu11 -O3 -mcpu=native -pthread -Wall -Wextra -Werror benchmarks/reference.c -o "$tmp/reference"
cd "$tmp"
python_bin=/tmp/sota-venv/bin/python
if [[ ! -x "$python_bin" ]]; then python_bin="$(command -v python3)"; fi
run_python() {
    uv run --no-project --python "$python_bin" --with numpy==2.6.0 --with scipy==1.18.1 \
        --with pyarrow==27.0.0 --with tzdata==2026.6 --with duckdb==2.0.1 python -E "$@"
}
run_python "$root/benchmarks/check.py" "$bin"
run_python "$root/benchmarks/measure.py" "$bin"
run_python "$root/benchmarks/report.py" "$@"

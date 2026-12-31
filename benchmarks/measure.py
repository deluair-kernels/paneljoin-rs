"""Same-host sorted slice kernels. No file access or process startup in timers."""

import gzip
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

import duckdb
import numpy as np
import pyarrow
import scipy
import tzdata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ff49.csv.gz"
BIN = Path(sys.argv[1]).resolve()
MODES = ["backward", "forward", "nearest", "rolling", "radix"]
RUNS = 9


def cmd(*args):
    return subprocess.check_output(args, text=True).strip()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def mix(x):
    x = (x ^ (x >> 16)) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * np.uint32(0x846CA68B)
    return x ^ (x >> 16)


def radix(g, t):
    h = mix(g.astype(np.uint32))
    return mix((h << 7) ^ (h >> 25) ^ t.astype(np.uint32))


def join(t, r, mode):
    if mode != "forward":
        pos = np.searchsorted(r, t, side="right") - 1
        a = t - r[pos]
        a[pos < 0] = sys.maxsize
    if mode != "backward":
        nxt = np.searchsorted(r, t)
        b = r.take(nxt, mode="clip") - t
        b[nxt == len(r)] = sys.maxsize
    if mode == "nearest":
        pos = np.where(b < a, nxt, pos)
        a = np.minimum(a, b)
    if mode == "forward":
        pos, a = nxt, b
    pos[a > 5] = -1
    return pos


def rolling(t, v):
    s = np.empty(len(v) + 1)
    s[0] = 0
    np.cumsum(v, out=s[1:])
    return s[t.searchsorted(t, "right")] - s[t.searchsorted(t - 30)] - v


def main():
    raw = gzip.decompress(DATA.read_bytes())
    assert (
        sha(raw) == "507fdf36e24209dab6a9d4fdb0e4dc2f053f3bd8f9a2be4e75414a6e2ff393f7"
    )
    g, t, x = np.loadtxt(
        DATA, delimiter=",", skiprows=1, usecols=(0, 2, 4), unpack=True
    )
    g, t, x = g.astype("i8"), t.astype("i8"), x.copy()
    mask = abs(x) >= 0.02
    groups = np.split(t, np.flatnonzero(np.diff(g)) + 1)
    values = np.split(x, np.flatnonzero(np.diff(g)) + 1)
    events = [q[abs(v) >= 0.02] for q, v in zip(groups, values)]
    sizes = np.array([(len(q), len(r)) for q, r in zip(groups, events)], dtype="i8")
    assert all(len(r) and np.all(np.diff(q) > 0) for q, r in zip(groups, events))
    inputs = {"industry": g, "day": t, "ret": x, "events": t[mask], "sizes": sizes}
    for name, v in inputs.items():
        v.tofile(name + ".bin")
    engines = {"rust": [BIN / "kernel"], "clang": ["./reference"]}
    if shutil.which("Rscript"):
        engines["r"] = ["Rscript", "--vanilla", ROOT / "benchmarks/reference.R"]
    calls = {"rust": 10, "clang": 10, "numpy": 1}
    if "r" in engines:
        calls["r"] = 1
    native = {}
    for key, args in engines.items():
        native[key] = np.array(cmd(*args).split(), dtype="i8").reshape(len(MODES), RUNS)
    results = {}
    for i, mode in enumerate(MODES):

        def run(mode=mode):
            if mode == "radix":
                return radix(g, t)
            if mode == "rolling":
                return np.concatenate([rolling(q, v) for q, v in zip(groups, values)])
            return np.concatenate([join(q, r, mode) for q, r in zip(groups, events)])

        samples = {k: v[i].tolist() for k, v in native.items()}
        expected = run()
        samples["numpy"] = []
        for _ in range(RUNS):
            start = time.perf_counter_ns()
            expected = run()
            samples["numpy"].append(time.perf_counter_ns() - start)
        outputs = {"numpy": expected.astype("f8")}
        for k in engines:
            outputs[k] = np.fromfile(k + "-" + mode, dtype="f8")
            assert outputs[k].shape == expected.shape
        errors = {
            k: float(np.max(abs(v - outputs["rust"]))) for k, v in outputs.items()
        }
        assert all(e <= (1e-10 if mode == "rolling" else 0) for e in errors.values()), (
            mode,
            errors,
        )
        med = {k: median(v) / calls[k] / 1e6 for k, v in samples.items()}
        results[mode] = {
            "batch_ns": samples,
            "median_ms": med,
            "speedup": {k: v / med["rust"] for k, v in med.items() if k != "rust"},
            "sum": {k: math.fsum(v) for k, v in outputs.items()},
            "abs_sum_diff_vs_rust": {
                k: abs(math.fsum(v) - math.fsum(outputs["rust"]))
                for k, v in outputs.items()
            },
            "sha256_f64": {k: sha(v.tobytes()) for k, v in outputs.items()},
            "max_abs_diff_vs_rust": errors,
        }
        assert max(results[mode]["abs_sum_diff_vs_rust"].values()) <= 1e-10
        if i < 3:
            results[mode]["misses"] = int((expected < 0).sum())
        print(mode, med, errors, flush=True)
    host = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu": cmd("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin"
        else platform.processor(),
        "logical_cpus": os.cpu_count(),
        "memory_bytes": cmd("sysctl", "-n", "hw.memsize")
        if sys.platform == "darwin"
        else None,
        "rust": cmd("rustc", "-V"),
        "clang": cmd("clang", "--version").splitlines()[0],
        "flags": "clang -std=gnu11 -O3 -mcpu=native -pthread -Wall -Wextra -Werror; cargo build --release --locked --bins",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pyarrow": pyarrow.__version__,
        "duckdb": duckdb.__version__,
        "tzdata": tzdata.__version__,
        "r": cmd("Rscript", "-e", "cat(R.version.string)") if "r" in engines else None,
    }
    record = {
        "host": host,
        "cargo_lock_sha256": sha((ROOT / "Cargo.lock").read_bytes()),
        "native_workers": 4,
        "runs": RUNS,
        "calls_per_sample": calls,
        "warmup_calls": 1,
        "dataset": DATA.name,
        "sha256": sha(DATA.read_bytes()),
        "csv_sha256": sha(raw),
        "input_sha256": {k: sha(v.tobytes()) for k, v in inputs.items()},
        "rows": len(t),
        "groups": len(groups),
        "events": int(mask.sum()),
        "event_abs_return_min": 0.02,
        "tolerance_days": 5,
        "rolling_days": 30,
        "results": results,
    }
    Path("timings.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()

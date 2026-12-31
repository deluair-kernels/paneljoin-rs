"""Cross-language kernel and end-to-end panel verification."""

import csv
import hashlib
import io
import json
import platform
import subprocess
import sys
import time
from importlib.resources import files
from pathlib import Path
from statistics import median
from zoneinfo import _common

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import scipy.stats
import tzdata

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(sys.argv[1]).resolve()
RUNS = 11
REPEATS = 64


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def transitions():
    root = files(tzdata)
    for z, zone in enumerate(sorted(root.joinpath("zones").read_text().splitlines())):
        with root.joinpath("zoneinfo", *zone.split("/")).open("rb") as f:
            indices, times, offsets, *_ = _common.load_data(f)
        for t, i in zip(times, indices):
            yield z, t, offsets[i]


def radix(q):
    x = q.astype(np.uint32) ^ ((q >> 32).astype(np.uint32) * np.uint32(0x9E3779B9))
    x = (x ^ (x >> 16)) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * np.uint32(0x846CA68B)
    return x ^ (x >> 16)


def timed(fn):
    fn()
    samples = []
    for _ in range(RUNS):
        start = time.perf_counter_ns()
        for _ in range(REPEATS):
            result = fn()
        samples.append(time.perf_counter_ns() - start)
    return result, samples


def cli(*args):
    return list(csv.DictReader(io.StringIO(command(BIN / "paneljoin", *args))))


def validate(data):
    z, t, x = data[:512].T
    x = x.astype(float)
    a = pa.table({"zone": z, "t": t, "x": x, "offset": x.astype(np.int64)})
    pq.write_table(a, "a.parquet", row_group_size=37)
    with pa.ipc.new_file("b.arrow", a.schema) as f:
        f.write_table(a, max_chunksize=29)
    for mode in ("backward", "forward", "nearest"):
        rows = cli("asof", "a.parquet", "zone", "t", "x", "b.arrow", mode, "0")
        assert sorted(int(r["row"]) for r in rows) == list(range(len(t)))
        for r in rows:
            i = int(r["row"])
            assert int(r["right_row"]) == i and float(r["value"]) == x[i]
    groups = cli("collapse", "b.arrow", "zone,offset", "x")
    assert len(groups) == len(set(zip(z, x)))
    for r in groups:
        mask = (z == int(r["zone"])) & (x == int(r["offset"]))
        assert mask.sum() == int(r["rows"])
        assert x[mask].sum() == float(r["sum"])
    # Mask equal UTC offsets to exercise both partially and entirely null groups.
    missing = x == x[0]
    masked = a.set_column(2, "x", pa.array(x, mask=missing))
    with pa.ipc.new_stream("masked.arrows", a.schema) as stream:
        stream.write_table(masked)
    for r in cli("collapse", "masked.arrows", "zone", "x"):
        mask = z == int(r["zone"])
        v = x[mask & ~missing]
        assert len(v) == int(r["count"])
        assert int(r["missing"]) == sum(mask & missing)
        assert int(r["distinct"]) == len(set(v))
        if len(v):
            quantiles = np.quantile(
                v, [0.25, 0.5, 0.75], method="averaged_inverted_cdf"
            )
            np.testing.assert_array_equal(
                [float(r[k]) for k in ("p25", "median", "p75")], quantiles
            )
            assert float(r["firstnm"]) == v[0] and float(r["lastnm"]) == v[-1]
        else:
            assert r["mean"] == r["min"] == r["median"] == ""
    width = 31536000
    pq.write_table(a.take(np.arange(0, len(t), 2)), "sparse.parquet")
    for mode in ("backward", "forward", "nearest"):
        rows = cli(
            "asof", "b.arrow", "zone", "t", "x", "sparse.parquet", mode, str(width)
        )
        for r in rows:
            i = int(r["row"])
            delta = t[::2] - t[i]
            ok = (z[::2] == z[i]) & (abs(delta) <= width)
            if mode == "backward":
                ok &= delta <= 0
            if mode == "forward":
                ok &= delta >= 0
            j = min(
                np.flatnonzero(ok),
                key=lambda j: (abs(delta[j]), delta[j]),
                default=None,
            )
            assert r["right_row"] == ("" if j is None else str(j))
    for op in (
        ["peers", "a.parquet", "zone", "x"],
        ["rolling", "b.arrow", "zone", "t", "x", str(width), str(width), "true"],
    ):
        rows = cli(*op)
        assert len(rows) == len(x)
        for r in rows:
            i = int(r["row"])
            mask = z == z[i]
            mask[i] = False
            if op[0] == "rolling":
                mask &= abs(t - t[i]) <= width
            v = x[mask]
            assert int(r["count"]) == len(v) and float(r["sum"]) == v.sum()
            if len(v):
                assert float(r["mean"]) == v.mean()
                assert (float(r["min"]), float(r["max"])) == (min(v), max(v))
            if len(v) > 1:
                np.testing.assert_allclose(
                    float(r["variance"]),
                    0.0 if min(v) == max(v) else scipy.stats.tvar(v),
                    rtol=1e-10,
                    atol=1e-6,
                )
            else:
                assert r["variance"] == ""
    edges = list(zip(z, x))
    live = set(range(len(edges)))
    while True:
        bad = set()
        for col in (z, x):
            vals, counts = np.unique(col[list(live)], return_counts=True)
            singles = set(vals[counts == 1])
            bad.update(i for i in live if col[i] in singles)
        if not bad:
            break
        live -= bad
    components = []
    while live:
        group = {min(live)}
        while True:
            zs, xs = zip(*(edges[i] for i in group))
            bigger = {i for i in live if z[i] in zs or x[i] in xs}
            if bigger == group:
                break
            group = bigger
        components.append(group)
        live -= group
    rows = cli("fe", "a.parquet", "zone,offset", "true", "true")
    assert {int(r["row"]) for r in rows} == max(components, key=len)
    rows = cli("fe", "b.arrow", "zone+offset,zone", "false", "false")
    ids = {edges[int(r["row"])]: r["fe0"] for r in rows}
    assert len(set(ids.values())) == len(set(edges))
    assert all(ids[edges[int(r["row"])]] == r["fe0"] for r in rows)


def main():
    data = np.array(list(transitions()), dtype=np.int64)
    validate(data)
    q = data[:, 1].copy()
    q.tofile("input.bin")
    right = np.sort(q)
    native = {
        k: list(map(int, command(path).splitlines()))
        for k, path in [("rust", BIN / "kernel"), ("clang", "./reference")]
    }
    assert all(len(v) == 2 * RUNS for v in native.values())
    expected = b""
    results = {}
    for i, (name, fn) in enumerate(
        [
            ("backward", lambda: np.searchsorted(right, q, side="right") - 1),
            ("radix", lambda: radix(q)),
        ]
    ):
        out, py = timed(fn)
        expected += out.tobytes()
        samples = {k: v[i * RUNS : (i + 1) * RUNS] for k, v in native.items()}
        samples["numpy"] = py
        med = {k: median(v) / REPEATS for k, v in samples.items()}
        results[name] = {
            "batch_samples_ns": samples,
            "median_ns": med,
            "speedup": {k: med[k] / med["rust"] for k in ("clang", "numpy")},
            "checksum": sum(map(int, out)),
        }
    for name in ("rust", "c"):
        assert Path(name + ".bin").read_bytes() == expected, name
    host = {
        "os": platform.platform(),
        "arch": platform.machine(),
        "cpu": command("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin"
        else platform.processor() or platform.machine(),
        "rust": command("rustc", "-V"),
        "clang": command("clang", "--version").splitlines()[0],
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pyarrow": pa.__version__,
    }
    record = {
        "host": host,
        "tzdata": tzdata.__version__,
        "rows": len(q),
        "runs": RUNS,
        "calls_per_sample": REPEATS,
        "warmup": 1,
        "input_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
        "output_sha256": hashlib.sha256(expected).hexdigest(),
        "results": results,
    }
    (ROOT / "benchmarks/results.json").write_text(json.dumps(record, indent=2) + "\n")
    for name, info in results.items():
        print(name, info["median_ns"], info["speedup"], info["checksum"])


if __name__ == "__main__":
    main()

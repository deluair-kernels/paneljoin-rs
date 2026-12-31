"""Cross-language kernel and end-to-end panel verification."""

import csv
import io
import json
import os
import subprocess
import sys
from importlib.resources import files
from pathlib import Path
from zoneinfo import _common

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import scipy
import scipy.stats
import tzdata

ROOT = Path(__file__).resolve().parents[1]
BIN = Path(sys.argv[1]).resolve()


def command(*args):
    return subprocess.check_output(args, text=True).strip()


def transitions():
    root = files(tzdata)
    for z, zone in enumerate(sorted(root.joinpath("zones").read_text().splitlines())):
        with root.joinpath("zoneinfo", *zone.split("/")).open("rb") as f:
            indices, times, offsets, *_ = _common.load_data(f)
        for t, i in zip(times, indices):
            yield z, t, offsets[i]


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


def reject(*args):
    proc = subprocess.run([BIN / "paneljoin", *args], check=False, capture_output=True)
    assert proc.returncode and b"panicked" not in proc.stderr, args


def formats():
    # Unsorted, duplicated times, matched missing measures, and an all-null group.
    rows = [
        {"k": k, "t": t, "v": v}
        for k, t, v in [
            (2, 8, None),
            (1, 2, "NaN"),
            (1, 0, 3.0),
            (1, 2, 5.0),
            (1, 4, 10.0),
            (1, 3, 2.0),
        ]
    ]
    Path("panel.json").write_text(json.dumps(rows))
    Path("panel.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with open("panel.csv", "w") as f:
        w = csv.DictWriter(f, fieldnames=["k", "t", "v"])
        w.writeheader()
        w.writerows(rows)
    base = cli("collapse", "panel.csv", "k", "v")
    for ext in ("jsonl", "json"):
        assert cli("collapse", "panel." + ext, "k", "v") == base
    assert sum(int(r["missing"]) for r in base) == 2
    for mode, want in [("backward", 3), ("nearest", 3), ("forward", 1)]:
        result = cli("asof", "panel.csv", "k", "t", "v", "panel.json", mode, "0")
        for r in result:
            if int(r["row"]) in (1, 3):
                assert int(r["right_row"]) == want
                assert r["value"] == ("" if mode == "forward" else "5")
    loo = cli("rolling", "panel.jsonl", "k", "t", "v", "0", "0", "true")
    assert {int(r["row"]): r["sum"] for r in loo} == {
        0: "0",
        1: "5",
        2: "0",
        3: "0",
        4: "0",
        5: "0",
    }
    for v in ["null", "[] garbage", '[{"k":null,"v":1}]', '[{"k":1,"v":"Inf"}]']:
        Path("bad.json").write_text(v)
        reject("collapse", "bad.json", "k", "v")
    reject("rolling", "panel.csv", "k", "t", "v", "-1", "0", "false")
    Path("bad.csv").write_text("k,k,v\n1,2,3\n")
    reject("collapse", "bad.csv", "k", "v")
    Path("stable.csv").write_text(
        "k,v\n1,1e16\n1,1\n1,2\n1,3\n2,1000000000000\n2,1000000000000.5\n"
    )
    assert (
        next(r for r in cli("peers", "stable.csv", "k", "v") if r["row"] == "0")[
            "variance"
        ]
        == "1"
    )
    assert (
        next(r for r in cli("collapse", "stable.csv", "k", "v") if r["k"] == "2")[
            "variance"
        ]
        == "0.125"
    )
    # A length-three chain peels recursively. The tied surviving pairs
    # exercise deterministic first-row tie breaking and composite levels.
    Path("graph.csv").write_text(
        "a,b,c\n1,1,0\n2,1,0\n2,2,0\n3,3,1\n3,3,1\n4,4,0\n4,4,0\n"
    )
    assert [r["row"] for r in cli("fe", "graph.csv", "a+c,b", "true", "true")] == [
        "3",
        "4",
    ]


def inference():
    # Independent small-matrix reference uses the full hat matrix and
    # observation-space cluster adjustments, unlike Rust's thin SVD.
    x = np.arange(24, dtype=float) / 8
    g = np.arange(24) % 4
    y = np.sin(3 * x) + x
    X = np.column_stack((np.ones(len(x)), x, 2 * x))
    with open("reg.csv", "w") as f:
        f.write("y,x,z,g\n")
        np.savetxt(
            f,
            np.column_stack((y, x, 2 * x, g)),
            delimiter=",",
            fmt=["%.17g"] * 3 + ["%d"],
        )
        f.write("NA,0,0,0\n")
    pinv = np.linalg.pinv(X)
    beta = pinv @ y
    e = y - X @ beta
    h = X @ pinv
    cases = {}
    for j in range(4):
        w = e**2 / (1 - np.diag(h)) ** max(j - 1, 0)
        cases[f"hc{j}"] = (pinv * w) @ pinv.T * (24 / 22 if j == 1 else 1)
    for j in range(1, 4):
        v = np.zeros((3, 3))
        for group in range(4):
            mask = g == group
            a = np.eye(6) - h[mask][:, mask]
            adjust = scipy.linalg.fractional_matrix_power(a, -(j - 1) / 2)
            score = pinv[:, mask] @ adjust @ e[mask]
            v += np.outer(score, score)
        cases[f"crv{j}:g"] = v * [0, 4 / 3 * 23 / 22, 1, 3 / 4][j]
    lag = np.abs(np.subtract.outer(np.arange(24), np.arange(24)))
    cases["hac:3"] = (pinv * e) @ np.maximum(1 - lag / 4, 0) @ (pinv * e).T
    samples = []
    state = 42
    for _ in range(99):
        signs = []
        for i in range(24):
            state ^= (state << 13) % (1 << 64)
            state ^= state >> 7
            state ^= (state << 17) % (1 << 64)
            signs.append(1 if state >> 63 else -1)
        samples.append(pinv @ (e * signs))
    cases["wild:99:42"] = np.cov(np.array(samples).T)
    errors = {}
    for mode, v in cases.items():
        rows = cli("ols", "reg.csv", "y", "x,z", mode)
        assert len(rows) == 3 and all(
            (r["rank"], r["dropped"]) == ("2", "1") for r in rows
        )
        diffs = np.array(
            [[float(r["estimate"]), float(r["se"])] for r in rows]
        ) - np.column_stack((beta, np.sqrt(v.diagonal())))
        errors[mode] = float(np.max(abs(diffs)))
        assert errors[mode] <= 1e-10, errors
    reject("ols", "reg.csv", "y", "x,z", "hac:24")
    reject("ols", "reg.csv", "y", "x,z", "wild:1:0")
    return errors


def empirical():
    path = ROOT / "data/ff49.csv.gz"
    db = duckdb.connect()
    db.execute(
        "CREATE TABLE panel AS SELECT row_number() OVER ()-1 AS id,* FROM read_csv_auto(?,parallel=false)",
        [str(path)],
    )
    db.execute(
        "CREATE TABLE events AS SELECT row_number() OVER (ORDER BY id)-1 AS rid,* FROM panel WHERE abs(ret)>=0.02"
    )
    db.execute(
        "COPY (SELECT industry,day,ret FROM events ORDER BY rid) TO 'events.parquet' (FORMAT PARQUET)"
    )
    ref = db.sql("""SELECT industry,count(*),avg(ret),stddev_samp(ret),min(ret),max(ret),
                      count(*) FILTER (WHERE abs(ret)>=0.02)
                   FROM panel GROUP BY industry ORDER BY industry""").fetchall()
    rows = sorted(
        cli("collapse", path, "industry", "ret"), key=lambda r: int(r["industry"])
    )
    assert len(rows) == len(ref) == 49
    summary = []
    err = 0
    for r, (ind, n, avg, sd, low, high, events) in zip(rows, ref):
        assert (int(r["industry"]), int(r["count"])) == (ind, n)
        for k, v in zip(["mean", "sd", "min", "max"], [avg, sd, low, high]):
            err = max(err, abs(float(r[k]) - v))
        summary.append(
            {k: float(r[k]) for k in ("mean", "sd", "min", "max")}
            | {"industry": ind, "n": n, "events": events}
        )
    assert err <= 1e-10
    expected = db.sql("""SELECT CASE WHEN p.day-e.day<=5 THEN e.rid ELSE -1 END AS matched
        FROM panel p ASOF LEFT JOIN events e ON p.industry=e.industry AND p.day>=e.day ORDER BY p.id""").fetchnumpy()[
        "matched"
    ]
    with open("join.csv", "w") as out:
        subprocess.run(
            [
                BIN / "paneljoin",
                "asof",
                path,
                "industry",
                "day",
                "ret",
                "events.parquet",
                "backward",
                "5",
            ],
            stdout=out,
            check=True,
        )
    actual = db.sql(
        """SELECT coalesce(right_row,-1) AS matched FROM 'join.csv' ORDER BY "row" """
    ).fetchnumpy()["matched"]
    np.testing.assert_array_equal(actual, expected)
    with open("windows.csv", "w") as out:
        subprocess.run(
            [
                BIN / "paneljoin",
                "rolling",
                path,
                "industry",
                "day",
                "ret",
                "30",
                "0",
                "true",
            ],
            stdout=out,
            check=True,
        )
    # This panel has one observation per industry-day. Ending one day
    # before the probe therefore excludes exactly the current row.
    window = db.sql("""
        WITH ref AS (
            SELECT id, count(ret) OVER w AS n, coalesce(sum(ret) OVER w,0) AS s,
                   var_samp(ret) OVER w AS v, min(ret) OVER w AS lo, max(ret) OVER w AS hi
            FROM panel WINDOW w AS (PARTITION BY industry ORDER BY day
                RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING)
        )
        SELECT count(*), count(DISTINCT id),
               count(*) FILTER (WHERE n!=a.count OR lo IS DISTINCT FROM a.min
                   OR hi IS DISTINCT FROM a.max OR (v IS NULL)!=(a.variance IS NULL)),
               max(abs(s-a.sum)), max(abs(v-a.variance))
        FROM ref JOIN 'windows.csv' a ON id=a."row"
    """).fetchall()[0]
    assert window[:3] == (len(actual), len(actual), 0) and max(window[3:]) <= 1e-10, (
        window
    )
    # Each connected component is a year. No degree-one levels exist.
    kept = cli("fe", path, "industry+year,day", "true", "true")
    want = db.sql("""SELECT id FROM panel WHERE year=(SELECT year FROM panel GROUP BY year
          ORDER BY count(*) DESC,min(id) LIMIT 1) ORDER BY id""").fetchnumpy()["id"]
    np.testing.assert_array_equal([int(r["row"]) for r in kept], want)
    assert len({r["component"] for r in kept}) == 1
    fit = cli("ols", path, "ret", "day", "crv1:industry")
    raw = db.sql("SELECT industry,day,ret FROM panel ORDER BY id").fetchnumpy()
    design = np.column_stack((np.ones(len(actual)), raw["day"]))
    inv = np.linalg.pinv(design)
    beta = inv @ raw["ret"]
    scores = inv * (raw["ret"] - design @ beta)
    clusters = np.stack([np.bincount(raw["industry"], weights=s) for s in scores])
    se = np.sqrt(
        np.sum(clusters**2, axis=1) * 49 / 48 * (len(actual) - 1) / (len(actual) - 2)
    )
    estimates = np.array([[float(r["estimate"]), float(r["se"])] for r in fit])
    model_error = float(np.max(abs(estimates - np.column_stack((beta, se)))))
    assert model_error <= 1e-10
    return {
        "duckdb_rolling_rows": window[0],
        "rolling_sum_max_abs_diff": window[3],
        "rolling_variance_max_abs_diff": window[4],
        "fe_retained_rows": len(kept),
        "crv1_trend_max_abs_diff": model_error,
        "cache_mib": int(os.environ["PANELJOIN_CACHE_MIB"]),
        "duckdb_backward_rows": len(actual),
        "backward_mismatches": int((actual != expected).sum()),
        "collapse_max_abs_diff": err,
        "industries": summary,
    }


if __name__ == "__main__":
    os.environ.update(PANELJOIN_CACHE_MIB="1", PANELJOIN_RADIX_BITS="0")
    validate(np.array(list(transitions()), dtype=np.int64))
    formats()
    errors = inference()
    os.environ["PANELJOIN_RADIX_BITS"] = "8"
    file_results = empirical()
    print(
        "DuckDB parity",
        file_results["duckdb_backward_rows"],
        file_results["collapse_max_abs_diff"],
    )
    Path("checks.json").write_text(
        json.dumps({"ols_max_abs_diff": errors, "file_checks": file_results})
    )

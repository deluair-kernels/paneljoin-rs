"""Validate measurements and keep README tables tied to the recorded run."""

import json
import sys
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks/results.json"
README = ROOT / "README.md"
START = "<!-- measurements -->"
END = "<!-- /measurements -->"


def render(data):
    lines = [
        f"Across {data['rows']:,} observations, {data['events']:,} industry-days had an absolute return of at least 2%. Each industry has 6,748 daily observations. The table shows arithmetic means and sample standard deviations in percent.",
        "",
        "| Industry | Mean | SD | Minimum | Maximum | Days with ≥2% absolute return |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i, key in [
        (2, "Food"),
        (29, "Coal"),
        (30, "Oil"),
        (37, "Chips"),
        (45, "Banks"),
    ]:
        r = data["file_checks"]["industries"][i - 1]
        assert r["industry"] == i
        lines.append(
            f"| {key} | {r['mean']:.4%} | {r['sd']:.4%} | {r['min']:.2%} | {r['max']:.2%} | {r['events']:,} |"
        )
    lines.extend(
        [
            "",
            "## Same-host kernel timings",
            "",
            f"Median milliseconds per full panel on {data['host']['cpu']}, {data['runs']} samples after warmup. Ratios divide each reference time by Rust time. Values below 1 mean the reference was faster.",
            "",
            "| Kernel | Rust ms | Clang ms | NumPy ms | R ms | vs Clang | vs NumPy | vs R |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    names = {
        "backward": "Backward",
        "forward": "Forward",
        "nearest": "Nearest",
        "rolling": "Rolling peers",
        "radix": "Pair hash",
    }
    for k, name in names.items():
        info = data["results"][k]
        med = info["median_ms"]
        ratio = info["speedup"]
        for engine, samples in info["batch_ns"].items():
            assert len(samples) == data["runs"] and min(samples) > 0
            assert (
                median(samples) / data["calls_per_sample"][engine] / 1e6 == med[engine]
            )
            if engine != "rust":
                assert ratio[engine] == med[engine] / med["rust"]
        cells = [
            f"{med[e]:.5f}" if e in med else "—"
            for e in ("rust", "clang", "numpy", "r")
        ]
        cells.extend(
            f"{ratio[e]:.2f}×" if e in ratio else "—" for e in ("clang", "numpy", "r")
        )
        lines.append("| " + name + " | " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Maximum absolute differences from Rust across every output element follow. Sums include −1 for misses and use zero-based positions within each industry.",
            "",
            "| Kernel | Rust sum | Misses | Clang error | NumPy error | R error |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for k, name in names.items():
        info = data["results"][k]
        err = info["max_abs_diff_vs_rust"]
        assert (
            max(err.values()) <= 1e-10
            and max(info["abs_sum_diff_vs_rust"].values()) <= 1e-10
        )
        total = info["sum"]["rust"]
        cells = [f"{err[e]:.4g}" if e in err else "—" for e in ("clang", "numpy", "r")]
        printed = str(total) if k == "rolling" else f"{total:,.0f}"
        misses = f"{info['misses']:,}" if "misses" in info else "—"
        lines.append(f"| {name} | {printed} | {misses} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


live = json.loads(Path("timings.json").read_text()) | json.loads(
    Path("checks.json").read_text()
)
render(live)
before, rest = README.read_text().split(START)
old, after = rest.split(END)
if sys.argv[1:] == ["--record"]:
    RESULTS.write_text(json.dumps(live, indent=2, allow_nan=False) + "\n")
    README.write_text(before + START + "\n" + render(live) + "\n" + END + after)
else:
    assert len(sys.argv) == 1, "expected no arguments or --record"
    saved = json.loads(RESULTS.read_text())
    assert old.strip() == render(saved)
    assert (
        saved["cargo_lock_sha256"] == live["cargo_lock_sha256"]
        and saved["sha256"] == live["sha256"]
        and saved["input_sha256"] == live["input_sha256"]
    )
    for name, info in saved["results"].items():
        assert abs(live["results"][name]["sum"]["rust"] - info["sum"]["rust"]) <= 1e-10
print("Local verification passed")

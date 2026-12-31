"""Reshape the staged wide FF49 returns without rounding or resampling."""

import csv
import datetime as dt
import gzip
import hashlib
import sys
from pathlib import Path

source = Path(
    sys.argv[1] if len(sys.argv) > 1 else "/tmp/sota-data/ff49_daily_2000_2026.csv"
)
assert (
    hashlib.sha256(source.read_bytes()).hexdigest()
    == "b33bf9a4eca813beae2462d85c132370d05588fb1cd495fec8c0e0e8a5021951"
)
with source.open() as f:
    reader = csv.reader(f)
    _, *names = next(reader)
    rows = list(reader)
days = [
    (dt.datetime.strptime(r[0], "%Y%m%d").date() - dt.date(1970, 1, 1)).days
    for r in rows
]
assert len(names) == 49 and len(rows) == 6748 and all(len(r) == 50 for r in rows)
assert days == sorted(set(days))
print(", ".join(names))
with gzip.GzipFile("data/ff49.csv.gz", "wb", mtime=0) as out:
    out.write(b"industry,date,day,year,ret\n")
    for i in range(1, 50):
        for day, r in zip(days, rows):
            out.write(f"{i},{r[0]},{day},{r[0][:4]},{r[i]}\n".encode())

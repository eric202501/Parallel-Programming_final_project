"""Paths and definitions shared by the V4 experiment checks."""
import csv
from pathlib import Path

NS = (1, 8, 32, 128, 512, 2048)
HS = (128, 256, 768, 1024, 4096, 8192, 16384)
SHAPES = [(n, h) for n in NS for h in HS]
V4 = ('v4_sr_u1', 'v4_sr', 'v4_sk', 'v4_pr', 'v4_pk', 'v4_fr', 'v4_fk')
BASE = ('v1', 'v2', 'v3', 'v3b256', 'v3b256u1', 'v3b512')
IMPLS = BASE + V4
# Profile in a separate process after the benchmark. Values are (N, H).
PROFILES = [(2048, h) for h in HS if h != 768] + [(128, 4096), (8, 16384), (1, 16384)]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def save(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = list(values)
    require(values, f'No records for {path}')
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def groups(impl, h):
    width = 1 if impl.startswith('v4_s') else 4
    return (h + 256*width - 1)//(256*width)

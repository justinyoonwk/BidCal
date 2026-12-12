"""Load Criteo feature arrays from the pinned Iceberg snapshot (see criteo_pipeline export)."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from bidcal import paths
from bidcal.features import criteo_spec as S

MANIFEST = paths.ARRAYS / "criteo" / "manifest.json"
ID_COLS = [f"f{i}" for i in range(len(S.ALL_FIELDS))]
DENSE_COLS = [f"d{i}" for i in range(len(S.NUM_FIELDS))]
TRAIN_DAYS, VALID_DAY, TEST_DAY = [0, 1, 2, 3, 4], 5, 6


@dataclass
class Split:
    ids: np.ndarray      # int32 [n, 39]
    dense: np.ndarray    # float32 [n, 13] (empty [n, 0] when not loaded)
    y: np.ndarray        # float32 [n]
    day: np.ndarray      # int8 [n]

    def __len__(self):
        return len(self.y)

    def take(self, idx):
        return Split(self.ids[idx], self.dense[idx], self.y[idx], self.day[idx])


def manifest():
    return json.loads(MANIFEST.read_text())


def load_day(day: int, dense=True, frac: float = 1.0, seed: int = 0) -> Split:
    files = manifest()["days"][str(day)]["files"]
    cols = ["row_key", "label"] + ID_COLS + (DENSE_COLS if dense else [])
    parts = []
    for p in files:
        t = pq.read_table(p, columns=cols)
        parts.append(t)
    key = np.concatenate([t.column("row_key").to_numpy() for t in parts])
    order = np.argsort(key, kind="stable")  # deterministic row order independent of files
    if frac < 1.0:
        rng = np.random.default_rng(seed + 1000 * day)
        order = order[np.sort(rng.choice(len(order), int(len(order) * frac), replace=False))]
    ids = np.empty((len(order), len(ID_COLS)), dtype=np.int32)
    for j, c in enumerate(ID_COLS):
        ids[:, j] = np.concatenate([t.column(c).to_numpy() for t in parts])[order]
    if dense:
        d = np.empty((len(order), len(DENSE_COLS)), dtype=np.float32)
        for j, c in enumerate(DENSE_COLS):
            d[:, j] = np.concatenate([t.column(c).to_numpy() for t in parts])[order]
    else:
        d = np.zeros((len(order), 0), dtype=np.float32)
    y = np.concatenate([t.column("label").to_numpy() for t in parts])[order].astype(np.float32)
    return Split(ids, d, y, np.full(len(order), day, dtype=np.int8))


def concat(splits):
    return Split(np.concatenate([s.ids for s in splits]),
                 np.concatenate([s.dense for s in splits]),
                 np.concatenate([s.y for s in splits]),
                 np.concatenate([s.day for s in splits]))


def load_days(days, dense=True, frac=1.0, seed=0) -> Split:
    """Load several days into preallocated arrays (peak memory ~ final size + one day)."""
    total = 0
    for d in days:
        n = manifest()["days"][str(d)]["rows"]
        total += n if frac >= 1.0 else int(n * frac)
    ids = np.empty((total, len(ID_COLS)), dtype=np.int32)
    dn = np.empty((total, len(DENSE_COLS) if dense else 0), dtype=np.float32)
    y = np.empty(total, dtype=np.float32)
    day = np.empty(total, dtype=np.int8)
    pos = 0
    for d in days:
        s = load_day(d, dense, frac, seed)
        k = len(s)
        ids[pos:pos + k] = s.ids
        dn[pos:pos + k] = s.dense
        y[pos:pos + k] = s.y
        day[pos:pos + k] = s.day
        pos += k
        del s
    assert pos == total, (pos, total)
    return Split(ids, dn, y, day)


def vocab_sizes():
    return json.loads((paths.ARRAYS / "criteo" / "vocab_sizes.json").read_text())


def field_dims(buckets: int):
    """Per-field embedding rows. Categorical field f gets B_f = min(B, next_pow2(4 * n_f))
    hash buckets, where n_f is the number of frequent values in train days."""
    vs = vocab_sizes()
    dims, per_field_b = [S.NUM_VOCAB] * len(S.NUM_FIELDS), []
    for f in S.CAT_FIELDS:
        b = 1
        while b < 4 * max(vs[f], 1):
            b <<= 1
        b = min(b, buckets)
        per_field_b.append(b)
        dims.append(S.RESERVED + b)
    return dims, per_field_b


def apply_buckets(ids: np.ndarray, per_field_b) -> np.ndarray:
    """In-place rehash of categorical columns to each field's bucket count (exact, see spec)."""
    n_num = len(S.NUM_FIELDS)
    for j, b in enumerate(per_field_b):
        c = ids[:, n_num + j]
        m = c >= S.RESERVED
        c[m] = S.RESERVED + (c[m] - S.RESERVED) % b
    return ids

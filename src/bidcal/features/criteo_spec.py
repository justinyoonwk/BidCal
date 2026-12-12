"""Single source of truth for Criteo feature processing.

Every backend (PySpark batch pipeline, Apache Beam pipeline, online serving) imports the
constants and rules from this module. `transform_row` is the reference implementation in
pure Python; `bidcal.pipeline.spark_features` builds equivalent Spark column expressions
from the same constants, and `tests/test_criteo_spec.py` checks that both produce identical ids.

Output per row
--------------
cat_ids  : 39 int ids, one per field (13 bucketized numerical fields, then 26 categorical)
           numerical  : 0 = missing, 1 = negative value, 2.. = log bucket
           categorical: 0 = missing, 1 = rare (below frequency threshold), 2.. = hash bucket
           Categorical ids are stored with HASH_SPACE buckets; a smaller power-of-two bucket
           count B is derived exactly as 2 + (id - 2) % B (see `rehash_ids`).
dense    : 13 floats, log1p(max(v, 0)); 0.0 when missing
"""
from __future__ import annotations

import math
import zlib
from typing import Mapping, Optional, Sequence

import numpy as np

NUM_FIELDS = [f"I{i}" for i in range(1, 14)]
CAT_FIELDS = [f"C{i}" for i in range(1, 27)]
ALL_FIELDS = NUM_FIELDS + CAT_FIELDS
LABEL = "label"

# numerical bucketize: bucket = 2 + min(floor(log1p(v) * NUM_LOG_SCALE), NUM_MAX_BUCKET)
NUM_LOG_SCALE = 2.0
NUM_MAX_BUCKET = 40
NUM_VOCAB = 2 + NUM_MAX_BUCKET + 1  # ids 0..42

# categorical
FREQ_THRESHOLD = 10          # values seen < 10 times in train days become "rare" (id 1)
HASH_SPACE = 1 << 22         # stored id range: 2 + crc32 % HASH_SPACE
MISSING_ID = 0
RARE_ID = 1
RESERVED = 2


def hash_key(field: str, value: str) -> str:
    return f"{field}:{value}"


def stable_hash(field: str, value: str) -> int:
    """crc32 of utf-8 'field:value'. Spark's F.crc32 computes the same function."""
    return zlib.crc32(hash_key(field, value).encode("utf-8"))


def normalize_cat(value) -> Optional[str]:
    """Raw categorical value -> canonical string, or None when missing."""
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    s = str(value)
    return s if s != "" else None


def num_bucket(value) -> int:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0
    v = float(value)
    if v < 0:
        return 1
    return RESERVED + min(int(math.floor(math.log1p(v) * NUM_LOG_SCALE)), NUM_MAX_BUCKET)


def num_dense(value) -> float:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0.0
    return float(math.log1p(max(float(value), 0.0)))


def cat_id(field: str, value, vocab: Mapping[str, set]) -> int:
    s = normalize_cat(value)
    if s is None:
        return MISSING_ID
    if s not in vocab[field]:
        return RARE_ID
    return RESERVED + stable_hash(field, s) % HASH_SPACE


def transform_row(row: Mapping, vocab: Mapping[str, set]) -> dict:
    """Reference implementation used by Beam and the serving path."""
    ids = [num_bucket(row.get(f)) for f in NUM_FIELDS]
    ids += [cat_id(f, row.get(f), vocab) for f in CAT_FIELDS]
    dense = [num_dense(row.get(f)) for f in NUM_FIELDS]
    out = {"cat_ids": ids, "dense": dense}
    if LABEL in row and row[LABEL] is not None:
        out[LABEL] = int(row[LABEL])
    return out


def rehash_ids(cat_ids: np.ndarray, buckets: int) -> np.ndarray:
    """Map stored categorical ids (HASH_SPACE) to a smaller bucket count B (power of two).

    Only the 26 categorical columns are changed. Because HASH_SPACE is a multiple of B,
    (crc % HASH_SPACE) % B == crc % B, so this equals hashing directly into B buckets.
    """
    assert HASH_SPACE % buckets == 0
    out = cat_ids.copy()
    c = out[:, len(NUM_FIELDS):]
    mask = c >= RESERVED
    c[mask] = RESERVED + (c[mask] - RESERVED) % buckets
    out[:, len(NUM_FIELDS):] = c
    return out


def field_vocab_sizes(buckets: int) -> Sequence[int]:
    return [NUM_VOCAB] * len(NUM_FIELDS) + [RESERVED + buckets] * len(CAT_FIELDS)

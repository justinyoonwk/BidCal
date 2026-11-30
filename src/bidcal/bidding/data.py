"""iPinYou season 2 data for CTR modelling and auction replay.

Split (time ordered): train = 2013-06-06..06-11, valid = 06-12, test = leaderboard test
06-13..06-15 (collected after training). Features are hashed with the same crc32 scheme as
the Criteo spec (field-prefixed), 2^16 buckets per field; user tags are a bag of up to 8 tags.
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from bidcal import paths
from bidcal.data.criteo import Split

FIELDS = ["weekday", "hour", "region", "city", "adexchange", "domain", "slotid", "slotsize",
          "slotvisibility", "slotformat", "slotprice_b", "creative", "ua", "keypage"]
N_TAGS = 8
BUCKETS = 1 << 16
TRAIN_DAYS = [20130606, 20130607, 20130608, 20130609, 20130610, 20130611]
VALID_DAYS = [20130612]


def load(advertiser: int):
    cols = ["timestamp", "day", "hour", "weekday", "region", "city", "adexchange", "domain",
            "slotid", "slotwidth", "slotheight", "slotvisibility", "slotformat", "slotprice",
            "creative", "ua", "keypage", "usertag", "bidprice", "payprice", "click", "conv",
            "advertiser"]
    out = {}
    for name in ("train", "test"):
        t = pq.read_table(paths.DATA / "ipinyou" / f"season2_{name}.parquet", columns=cols,
                          filters=[("advertiser", "=", advertiser)])
        df = t.to_pandas().sort_values("timestamp", kind="stable").reset_index(drop=True)
        df["slotsize"] = df["slotwidth"].astype(str) + "x" + df["slotheight"].astype(str)
        df["slotprice_b"] = pd.cut(df["slotprice"], [-10, 0, 10, 50, 100, 200, 10 ** 6],
                                   labels=False).astype(str)
        out[name] = df
    tr = out["train"]
    return (tr[tr.day.isin(TRAIN_DAYS)].reset_index(drop=True),
            tr[tr.day.isin(VALID_DAYS)].reset_index(drop=True),
            out["test"])


def _h(field, values):
    return np.fromiter((2 + zlib.crc32(f"{field}:{v}".encode()) % BUCKETS for v in values),
                       dtype=np.int32, count=len(values))


def featurize(df: pd.DataFrame) -> Split:
    ids = [_h(f, df[f].astype(str).values) for f in FIELDS]
    tags = np.zeros((len(df), N_TAGS), dtype=np.int32)  # 0 = no tag
    for i, s in enumerate(df["usertag"].astype(str).values):
        if s and s != "null":
            for j, tag in enumerate(s.split(",")[:N_TAGS]):
                tags[i, j] = 2 + zlib.crc32(f"tag:{tag}".encode()) % BUCKETS
    ids = np.concatenate([np.stack(ids, 1), tags], 1)
    return Split(ids, np.zeros((len(df), 0), np.float32), df["click"].values.astype(np.float32),
                 np.zeros(len(df), np.int8))


def field_dims():
    return [BUCKETS + 2] * (len(FIELDS) + N_TAGS)

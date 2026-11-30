"""Unit tests for the feature spec and Spark/Python equivalence on edge cases."""
import json
import math
import zlib

import numpy as np
import pytest

from bidcal import paths
from bidcal.features import criteo_spec as S

VOCAB = {f: {"aa", "bb", "한글"} for f in S.CAT_FIELDS}


def test_num_bucket_edges():
    assert S.num_bucket(None) == 0
    assert S.num_bucket(float("nan")) == 0
    assert S.num_bucket(-1) == 1
    assert S.num_bucket(0) == 2
    assert S.num_bucket(1) == 2 + math.floor(math.log1p(1) * 2)
    assert S.num_bucket(10 ** 12) == 2 + S.NUM_MAX_BUCKET


def test_cat_ids():
    assert S.cat_id("C1", None, VOCAB) == S.MISSING_ID
    assert S.cat_id("C1", "", VOCAB) == S.MISSING_ID
    assert S.cat_id("C1", "zz", VOCAB) == S.RARE_ID
    h = S.cat_id("C1", "aa", VOCAB)
    assert h == 2 + zlib.crc32(b"C1:aa") % S.HASH_SPACE
    # field name is part of the key, so equal strings in different fields hash differently
    assert S.cat_id("C1", "aa", VOCAB) != S.cat_id("C2", "aa", VOCAB)


def test_rehash_is_exact():
    rng = np.random.default_rng(0)
    crc = rng.integers(0, 2 ** 32, size=1000, dtype=np.int64)
    ids = np.zeros((1000, 39), dtype=np.int64)
    ids[:, 13:] = (2 + crc % S.HASH_SPACE)[:, None]
    small = S.rehash_ids(ids, 1 << 16)
    assert np.all(small[:, 13] == 2 + crc % (1 << 16))


def test_spark_matches_python_on_edge_cases():
    pyspark = pytest.importorskip("pyspark")
    from pyspark.sql import Row
    from bidcal.pipeline.spark_features import transform
    from bidcal.pipeline.spark_session import get_spark
    spark = get_spark("test_spec", cores=2, driver_mem="2g")
    base = {f: None for f in S.ALL_FIELDS}
    cases = [
        {**base, "label": 1},
        {**base, "label": 0, "I1": -3, "I2": 0, "I3": 1, "I4": 2 ** 31 - 1, "C1": "aa",
         "C2": "", "C3": "zz", "C4": "한글"},
        {**base, "label": 0, **{f: 7 for f in S.NUM_FIELDS}, **{f: "bb" for f in S.CAT_FIELDS}},
    ]
    from pyspark.sql.types import IntegerType, StringType, StructField, StructType, LongType
    schema = StructType([StructField("label", IntegerType())] +
                        [StructField(f, IntegerType()) for f in S.NUM_FIELDS] +
                        [StructField(f, StringType()) for f in S.CAT_FIELDS] +
                        [StructField("day", IntegerType()), StructField("row_key", LongType())])
    rows = [Row(**{**c, "day": 0, "row_key": i}) for i, c in enumerate(cases)]
    df = spark.createDataFrame([tuple(r[k] for k in schema.names) for r in rows], schema)
    vocab = spark.createDataFrame([(f, v, 99) for f in S.CAT_FIELDS for v in VOCAB[f]],
                                  ["field", "value", "cnt"])
    got = {r["row_key"]: r for r in transform(df, vocab).collect()}
    spark.stop()
    for i, c in enumerate(cases):
        ref = S.transform_row(c, VOCAB)
        r = got[i]
        assert [r[f"f{k}"] for k in range(39)] == ref["cat_ids"]
        assert np.allclose([r[f"d{k}"] for k in range(13)], ref["dense"], atol=1e-6)


def test_full_skew_report_if_present():
    p = paths.TABLES / "skew_check.json"
    if not p.exists():
        pytest.skip("run python -m bidcal.pipeline.skew_check first")
    res = json.loads(p.read_text())
    assert res["joined"] > 0
    assert res["id_mismatch_total"] == 0
    assert res["label_mismatch"] == 0
    assert res["dense_max_abs_diff"] <= 1e-6

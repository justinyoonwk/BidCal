"""Spark column expressions generated from bidcal.features.criteo_spec (same constants)."""
from pyspark.sql import DataFrame, functions as F

from bidcal.features import criteo_spec as S


def num_bucket_col(c):
    col = F.col(c)
    return (F.when(col.isNull(), F.lit(0))
            .when(col < 0, F.lit(1))
            .otherwise(F.lit(S.RESERVED) + F.least(
                F.floor(F.log1p(col.cast("double")) * F.lit(S.NUM_LOG_SCALE)),
                F.lit(S.NUM_MAX_BUCKET)).cast("int"))
            .cast("int"))


def num_dense_col(c):
    col = F.col(c)
    return (F.when(col.isNull(), F.lit(0.0))
            .otherwise(F.log1p(F.greatest(col.cast("double"), F.lit(0.0))))
            .cast("float"))


def build_vocab(train_df: DataFrame, threshold: int = S.FREQ_THRESHOLD) -> DataFrame:
    """(field, value, cnt) for categorical values with cnt >= threshold in the train days."""
    stacked = train_df.select(F.explode(F.array(*[
        F.struct(F.lit(f).alias("field"), F.col(f).alias("value")) for f in S.CAT_FIELDS
    ])).alias("kv")).select("kv.field", "kv.value")
    stacked = stacked.where(F.col("value").isNotNull() & (F.col("value") != ""))
    return (stacked.groupBy("field", "value").agg(F.count(F.lit(1)).alias("cnt"))
            .where(F.col("cnt") >= threshold))


def transform(df: DataFrame, vocab: DataFrame, keep=("day", "row_key")) -> DataFrame:
    """Raw rows -> label, f0..f38 (int ids), d0..d12 (float dense), plus `keep` columns."""
    out = df
    for f in S.CAT_FIELDS:
        v = (vocab.where(F.col("field") == f).select(F.col("value").alias(f"__v_{f}"))
             .withColumn(f"__in_{f}", F.lit(True)))
        out = out.join(F.broadcast(v), out[f] == v[f"__v_{f}"], "left").drop(f"__v_{f}")
    cols = [F.col(S.LABEL).cast("int").alias("label")] + [F.col(k) for k in keep]
    for i, f in enumerate(S.NUM_FIELDS):
        cols.append(num_bucket_col(f).alias(f"f{i}"))
    for j, f in enumerate(S.CAT_FIELDS):
        col = F.col(f)
        hashed = (F.lit(S.RESERVED) + F.pmod(F.crc32(F.concat(F.lit(f + ":"), col)),
                                             F.lit(S.HASH_SPACE))).cast("int")
        cols.append(F.when(col.isNull() | (col == ""), F.lit(S.MISSING_ID))
                    .when(F.col(f"__in_{f}").isNull(), F.lit(S.RARE_ID))
                    .otherwise(hashed).cast("int").alias(f"f{len(S.NUM_FIELDS) + j}"))
    for i, f in enumerate(S.NUM_FIELDS):
        cols.append(num_dense_col(f).alias(f"d{i}"))
    return out.select(*cols)

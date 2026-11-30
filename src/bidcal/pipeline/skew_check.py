"""Training-serving skew check: Spark feature output vs Beam (pure Python spec) output.

1. Spark samples raw rows (day 6, pmod(row_key, MOD) == 0) from the Iceberg raw table and
   writes them, plus the Spark-transformed features for the same rows, as plain parquet.
2. Beam transforms the sampled raw rows with criteo_spec.transform_row.
3. Rows are joined on row_key and every id/dense column is compared.

Run: python -m bidcal.pipeline.skew_check [--mod 100]
"""
import argparse
import glob
import json
import shutil
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from bidcal import paths
from bidcal.features import criteo_spec as S

SKEW_DIR = paths.DATA / "skew"


def spark_side(mod, day):
    from pyspark.sql import functions as F
    from bidcal.pipeline.criteo_pipeline import RAW_TABLE, FEAT_TABLE
    from bidcal.pipeline.spark_session import get_spark
    spark = get_spark("skew_check", cores=8)
    raw = spark.table(RAW_TABLE).where((F.col("day") == day) &
                                       (F.pmod(F.col("row_key"), F.lit(mod)) == 0))
    raw.drop("source_file").coalesce(4).write.mode("overwrite").parquet(
        str(SKEW_DIR / "raw_sample"))
    feats = spark.table(FEAT_TABLE).where((F.col("day") == day) &
                                          (F.pmod(F.col("row_key"), F.lit(mod)) == 0))
    feats.coalesce(1).write.mode("overwrite").parquet(str(SKEW_DIR / "spark_out"))
    spark.stop()


def compare():
    sp = pq.read_table(str(SKEW_DIR / "spark_out")).to_pandas()
    bm = pa.concat_tables([pq.read_table(f) for f in
                           glob.glob(str(SKEW_DIR / "beam_out" / "*.parquet"))]).to_pandas()
    # row_key duplicates are exact duplicate raw rows (identical features), keep one.
    sp = sp.drop_duplicates("row_key").set_index("row_key").sort_index()
    bm = bm.drop_duplicates("row_key").set_index("row_key").sort_index()
    common = sp.index.intersection(bm.index)
    res = {"spark_rows": int(len(sp)), "beam_rows": int(len(bm)), "joined": int(len(common))}
    id_cols = [f"f{i}" for i in range(len(S.ALL_FIELDS))]
    dense_cols = [f"d{i}" for i in range(len(S.NUM_FIELDS))]
    a, b = sp.loc[common], bm.loc[common]
    id_mismatch = {c: int((a[c].values != b[c].values).sum()) for c in id_cols}
    dense_maxdiff = {c: float(np.abs(a[c].values - b[c].values).max()) for c in dense_cols}
    res["label_mismatch"] = int((a["label"].values != b["label"].values).sum())
    res["id_mismatch_total"] = int(sum(id_mismatch.values()))
    res["id_mismatch_by_field"] = {k: v for k, v in id_mismatch.items() if v}
    res["dense_max_abs_diff"] = max(dense_maxdiff.values())
    res["rows_fully_equal"] = int(((a[id_cols].values == b[id_cols].values).all(1) &
                                   (np.abs(a[dense_cols].values - b[dense_cols].values)
                                    <= 1e-6).all(1)).sum())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mod", type=int, default=100)
    ap.add_argument("--day", type=int, default=6)
    ap.add_argument("--skip-spark", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    if not args.skip_spark:
        spark_side(args.mod, args.day)
    t1 = time.time()
    shutil.rmtree(SKEW_DIR / "beam_out", ignore_errors=True)
    (SKEW_DIR / "beam_out").mkdir(parents=True)
    from bidcal.pipeline.beam_features import run
    n_raw = sum(pq.ParquetFile(f).metadata.num_rows
                for f in glob.glob(str(SKEW_DIR / "raw_sample" / "*.parquet")))
    run(str(SKEW_DIR / "raw_sample" / "*.parquet"), str(SKEW_DIR / "beam_out" / "part"))
    t2 = time.time()
    res = compare()
    res.update({"sample": f"day {args.day}, pmod(row_key,{args.mod})==0",
                "spark_seconds": round(t1 - t0, 1), "beam_seconds": round(t2 - t1, 1),
                "beam_rows_per_sec": round(n_raw / (t2 - t1), 1),
                "date": time.strftime("%Y-%m-%d %H:%M")})
    print(json.dumps(res, indent=1))
    (paths.TABLES / "skew_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

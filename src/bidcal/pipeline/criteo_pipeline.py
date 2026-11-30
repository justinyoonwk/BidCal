"""Criteo batch pipeline: raw parquet -> Iceberg raw -> vocab -> Iceberg features -> numpy.

Run: python -m bidcal.pipeline.criteo_pipeline [--stages ingest,vocab,features,export]
Every stage logs wall time and rows/s to results/tables/pipeline_criteo.json.
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from bidcal import paths
from bidcal.features import criteo_spec as S

RAW_TABLE = "local.bidcal.criteo_raw"
VOCAB_TABLE = "local.bidcal.criteo_vocab"
FEAT_TABLE = "local.bidcal.criteo_features"
TRAIN_DAYS = [0, 1, 2, 3, 4]
VALID_DAY = 5
TEST_DAY = 6
ARR_DIR = paths.ARRAYS / "criteo"


def stage_ingest(spark):
    from pyspark.sql import functions as F
    raw_dir = paths.RAW / "criteo"
    days = sorted(int(p.name.split("=")[1]) for p in raw_dir.glob("day=*"))
    # day=<k> directories are discovered as a partition column.
    df = spark.read.parquet(str(raw_dir))
    rename = {"label": "label"}
    rename.update({f"integer_feature_{i}": f"I{i}" for i in range(1, 14)})
    rename.update({f"categorical_feature_{i}": f"C{i}" for i in range(1, 27)})
    df = df.select([F.col(k).alias(v) for k, v in rename.items()] + [F.col("day").cast("int")])
    df = df.withColumn("source_file", F.regexp_extract(F.input_file_name(), r"(part-\d+)", 1))
    df = df.withColumn("row_key", F.xxhash64(*[F.col(c) for c in ["label"] + S.ALL_FIELDS
                                                + ["source_file"]]))
    spark.sql("CREATE NAMESPACE IF NOT EXISTS local.bidcal")
    (df.writeTo(RAW_TABLE).partitionedBy(F.col("day"))
     .tableProperty("write.spark.fanout.enabled", "true")
     .tableProperty("write.distribution-mode", "none")
     .tableProperty("write.parquet.compression-codec", "zstd")
     .createOrReplace())
    rows = spark.table(RAW_TABLE).count()
    return {"rows": rows, "days": days}


def stage_vocab(spark):
    from pyspark.sql import functions as F
    from bidcal.pipeline.spark_features import build_vocab
    train = spark.table(RAW_TABLE).where(F.col("day").isin(TRAIN_DAYS))
    vocab = build_vocab(train)
    vocab.writeTo(VOCAB_TABLE).createOrReplace()
    stats = {r["field"]: r["n"] for r in
             spark.table(VOCAB_TABLE).groupBy("field").agg(F.count("*").alias("n")).collect()}
    n_train = train.count()
    (paths.ARRAYS / "criteo").mkdir(parents=True, exist_ok=True)
    with open(ARR_DIR / "vocab_sizes.json", "w") as f:
        json.dump({k: stats.get(k, 0) for k in S.CAT_FIELDS}, f, indent=1)
    # Plain-file copy of the vocab for Beam/serving (same content as the Iceberg table).
    spark.table(VOCAB_TABLE).select("field", "value").coalesce(1).write.mode("overwrite") \
        .parquet(str(ARR_DIR / "vocab_parquet"))
    return {"rows": n_train, "vocab_entries": sum(stats.values()), "per_field": stats}


def stage_features(spark):
    from pyspark.sql import functions as F
    from bidcal.pipeline.spark_features import transform
    raw = spark.table(RAW_TABLE)
    vocab = spark.table(VOCAB_TABLE)
    feats = transform(raw, vocab)
    (feats.writeTo(FEAT_TABLE).partitionedBy(F.col("day"))
     .tableProperty("write.spark.fanout.enabled", "true")
     .tableProperty("write.distribution-mode", "none")
     .tableProperty("write.parquet.compression-codec", "zstd")
     .createOrReplace())
    return {"rows": spark.table(FEAT_TABLE).count()}


def stage_export(spark):
    """Record the current Iceberg snapshot's data files per day (no copy is written).

    Training reads these parquet files directly with pyarrow (bidcal.data.criteo_loader), so
    the model always trains on a pinned Iceberg snapshot without a second 10GB numpy copy.
    """
    import pyarrow.parquet as pq
    snap = spark.sql(f"SELECT snapshot_id, committed_at FROM {FEAT_TABLE}.snapshots "
                     "ORDER BY committed_at DESC LIMIT 1").collect()[0]
    files = spark.sql(f"SELECT file_path, partition.day AS day, record_count "
                      f"FROM {FEAT_TABLE}.files").collect()
    by_day = {}
    for r in files:
        by_day.setdefault(int(r["day"]), []).append(
            (r["file_path"].replace("file:", ""), int(r["record_count"])))
    ARR_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for day, fl in sorted(by_day.items()):
        y = np.concatenate([pq.read_table(p, columns=["label"]).column(0).to_numpy()
                            for p, _ in fl])
        summary[day] = {"rows": int(len(y)), "ctr": float(y.mean()),
                        "files": sorted(p for p, _ in fl)}
    manifest = {"table": FEAT_TABLE, "snapshot_id": int(snap["snapshot_id"]),
                "committed_at": str(snap["committed_at"]), "days": summary}
    with open(ARR_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1)
    return {"rows": sum(v["rows"] for v in summary.values()),
            "snapshot_id": manifest["snapshot_id"],
            "per_day": {d: {"rows": v["rows"], "ctr": round(v["ctr"], 5)}
                        for d, v in summary.items()}}


STAGES = {"ingest": stage_ingest, "vocab": stage_vocab, "features": stage_features,
          "export": stage_export}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="ingest,vocab,features,export")
    ap.add_argument("--cores", type=int, default=12)
    args = ap.parse_args()
    from bidcal.pipeline.spark_session import get_spark
    spark = get_spark("criteo_pipeline", cores=args.cores)
    out_path = paths.TABLES / "pipeline_criteo.json"
    log = json.loads(out_path.read_text()) if out_path.exists() else {}
    log["env"] = {"spark": spark.version, "cores": args.cores, "host": platform.node(),
                  "platform": platform.platform(), "date": time.strftime("%Y-%m-%d %H:%M")}
    for name in args.stages.split(","):
        t0 = time.time()
        info = STAGES[name](spark)
        dt = time.time() - t0
        info.update({"seconds": round(dt, 1), "rows_per_sec": round(info["rows"] / dt, 1)})
        log[name] = info
        print(f"[{name}] {json.dumps(info)[:400]}", flush=True)
        out_path.write_text(json.dumps(log, indent=1))
    spark.stop()


if __name__ == "__main__":
    main()

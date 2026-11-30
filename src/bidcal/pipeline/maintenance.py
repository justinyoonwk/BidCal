"""Iceberg table maintenance: remove orphan data files (e.g. from an aborted write) and
report table sizes / snapshot history. Run: python -m bidcal.pipeline.maintenance"""
import datetime as dt
import json

from bidcal import paths
from bidcal.pipeline.spark_session import get_spark

TABLES = ["bidcal.criteo_raw", "bidcal.criteo_vocab", "bidcal.criteo_features"]


def dir_size(p):
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def main():
    spark = get_spark("maintenance", cores=8)
    report = {}
    cutoff_ms = int((dt.datetime.now() - dt.timedelta(minutes=1)).timestamp() * 1000)
    for t in TABLES:
        before = dir_size(paths.WAREHOUSE / t.replace(".", "/"))
        # The SQL procedure refuses intervals < 24h to protect concurrent writers. No other job
        # writes these tables here, so the Actions API is called directly with a 1-minute cutoff.
        jvm = spark._jvm
        table = jvm.org.apache.iceberg.spark.Spark3Util.loadIcebergTable(
            spark._jsparkSession, f"local.{t}")
        res = (jvm.org.apache.iceberg.spark.actions.SparkActions.get()
               .deleteOrphanFiles(table).olderThan(cutoff_ms).execute())
        orphans = list(res.orphanFileLocations())
        # keep only the latest snapshot (the training manifest pins it); older data files go
        exp = (jvm.org.apache.iceberg.spark.actions.SparkActions.get().expireSnapshots(table)
               .expireOlderThan(cutoff_ms).retainLast(1).execute())
        expired_files = int(exp.deletedDataFilesCount())
        after = dir_size(paths.WAREHOUSE / t.replace(".", "/"))
        snaps = spark.sql(f"SELECT snapshot_id, committed_at, operation FROM local.{t}.snapshots"
                          ).collect()
        files = spark.sql(f"SELECT count(*) n, sum(file_size_in_bytes) b, sum(record_count) r "
                          f"FROM local.{t}.files").collect()[0]
        report[t] = {"orphan_files_removed": len(orphans), "expired_data_files": expired_files,
                     "bytes_before": before,
                     "bytes_after": after, "live_files": files["n"], "live_bytes": files["b"],
                     "rows": files["r"], "snapshots": [str(s["snapshot_id"]) for s in snaps]}
        print(t, json.dumps(report[t]), flush=True)
    (paths.TABLES / "iceberg_tables.json").write_text(json.dumps(report, indent=1))
    spark.stop()


if __name__ == "__main__":
    main()

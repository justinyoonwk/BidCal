"""Local Spark session with an Iceberg Hadoop catalog named `local`."""
import os

from bidcal import paths


def get_spark(app="bidcal", cores=12, driver_mem="9g"):
    os.environ.setdefault("JAVA_HOME", str(paths.TOOLS / "jdk"))
    from pyspark.sql import SparkSession

    paths.SPARK_TMP.mkdir(parents=True, exist_ok=True)
    spark = (
        SparkSession.builder.appName(app)
        .master(f"local[{cores}]")
        .config("spark.driver.memory", driver_mem)
        .config("spark.local.dir", str(paths.SPARK_TMP))
        .config("spark.sql.shuffle.partitions", str(cores * 4))
        .config("spark.jars", str(paths.ICEBERG_JAR))
        .config("spark.sql.extensions",
                "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions")
        .config("spark.sql.catalog.local", "org.apache.iceberg.spark.SparkCatalog")
        .config("spark.sql.catalog.local.type", "hadoop")
        .config("spark.sql.catalog.local.warehouse", str(paths.WAREHOUSE))
        .config("spark.sql.parquet.compression.codec", "zstd")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark

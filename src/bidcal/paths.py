"""Filesystem layout. Data lives on the Windows drive (reclaimable space); see PLAN.md."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("BIDCAL_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
WAREHOUSE = DATA / "warehouse"          # Iceberg hadoop catalog
ARRAYS = DATA / "arrays"                # numpy exports for training
SPARK_TMP = DATA / "spark_tmp"
MODELS = DATA / "models"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
LOGS = ROOT / "logs"
TOOLS = Path.home() / "bidcal_tools"
ICEBERG_JAR = TOOLS / "iceberg-spark-runtime-3.5_2.12-1.6.1.jar"

for p in (DATA, ARRAYS, MODELS, TABLES, FIGURES, LOGS):
    p.mkdir(parents=True, exist_ok=True)

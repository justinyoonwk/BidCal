#!/usr/bin/env bash
# Creates the WSL2 (Ubuntu) environment used for every experiment.
# No sudo needed: Python via uv, JDK via Temurin tarball, Iceberg runtime jar from Maven Central.
set -euo pipefail
ENV_DIR="${HOME}/bidcal_env"
TOOLS_DIR="${HOME}/bidcal_tools"
mkdir -p "$TOOLS_DIR"

echo "[setup] $(date -Is) python venv"
if [ ! -d "$ENV_DIR" ]; then
  uv venv --python 3.10 "$ENV_DIR"
fi
source "$ENV_DIR/bin/activate"
uv pip install -r "$(dirname "$0")/../requirements.txt"

echo "[setup] $(date -Is) JDK 17"
if [ ! -d "$TOOLS_DIR/jdk" ]; then
  curl -sL -o "$TOOLS_DIR/jdk.tar.gz" \
    "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jdk/hotspot/normal/eclipse"
  mkdir -p "$TOOLS_DIR/jdk" && tar -xzf "$TOOLS_DIR/jdk.tar.gz" -C "$TOOLS_DIR/jdk" --strip-components=1
  rm "$TOOLS_DIR/jdk.tar.gz"
fi

echo "[setup] $(date -Is) Iceberg Spark runtime jar"
ICEBERG_JAR="$TOOLS_DIR/iceberg-spark-runtime-3.5_2.12-1.6.1.jar"
if [ ! -f "$ICEBERG_JAR" ]; then
  curl -sL -o "$ICEBERG_JAR" \
    "https://repo1.maven.org/maven2/org/apache/iceberg/iceberg-spark-runtime-3.5_2.12/1.6.1/iceberg-spark-runtime-3.5_2.12-1.6.1.jar"
fi

echo "[setup] $(date -Is) check"
export JAVA_HOME="$TOOLS_DIR/jdk"
"$JAVA_HOME/bin/java" -version
python -c "import tensorflow as tf; print('tf', tf.__version__, tf.config.list_physical_devices('GPU'))"
python -c "import pyspark, apache_beam; print('spark', pyspark.__version__, 'beam', apache_beam.__version__)"
echo "[setup] done"

"""Apache Beam version of the Criteo feature pipeline (DirectRunner locally, Dataflow-compatible).

The per-row logic is `criteo_spec.transform_row`, the same function the serving path uses.
The vocabulary comes from the plain-parquet copy written by the Spark vocab stage.

Run:
  python -m bidcal.pipeline.beam_features --input 'data/skew/raw_sample/*.parquet' \
      --output data/skew/beam_out/part --workers 8
"""
import argparse
import json
import time

import apache_beam as beam
import pyarrow as pa
from apache_beam.options.pipeline_options import PipelineOptions

from bidcal import paths
from bidcal.features import criteo_spec as S

RAW_RENAME = {"label": "label",
              **{f"integer_feature_{i}": f"I{i}" for i in range(1, 14)},
              **{f"categorical_feature_{i}": f"C{i}" for i in range(1, 27)}}


def load_vocab(vocab_dir=None):
    import pyarrow.parquet as pq
    vocab_dir = vocab_dir or (paths.ARRAYS / "criteo" / "vocab_parquet")
    t = pq.read_table(str(vocab_dir))
    vocab = {f: set() for f in S.CAT_FIELDS}
    for f, v in zip(t.column("field").to_pylist(), t.column("value").to_pylist()):
        vocab[f].add(v)
    return vocab


class TransformFn(beam.DoFn):
    def __init__(self, vocab_dir):
        self.vocab_dir = vocab_dir
        self.vocab = None

    def setup(self):
        self.vocab = load_vocab(self.vocab_dir)

    def process(self, row):
        row = {RAW_RENAME.get(k, k): v for k, v in row.items()}
        out = S.transform_row(row, self.vocab)
        rec = {"label": out["label"], "row_key": row.get("row_key")}
        rec.update({f"f{i}": v for i, v in enumerate(out["cat_ids"])})
        rec.update({f"d{i}": v for i, v in enumerate(out["dense"])})
        yield rec


def output_schema():
    fields = [("label", pa.int32()), ("row_key", pa.int64())]
    fields += [(f"f{i}", pa.int32()) for i in range(len(S.ALL_FIELDS))]
    fields += [(f"d{i}", pa.float32()) for i in range(len(S.NUM_FIELDS))]
    return pa.schema(fields)


def run(input_glob, output_prefix, workers=8, vocab_dir=None):
    opts = PipelineOptions(runner="DirectRunner", direct_num_workers=workers,
                           direct_running_mode="multi_processing")
    with beam.Pipeline(options=opts) as p:
        (p | "read" >> beam.io.ReadFromParquet(input_glob)
           | "transform" >> beam.ParDo(TransformFn(str(vocab_dir) if vocab_dir else None))
           | "write" >> beam.io.WriteToParquet(output_prefix, output_schema(),
                                              file_name_suffix=".parquet"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="beam")
    args = ap.parse_args()
    import glob
    import pyarrow.parquet as pq
    n_in = sum(pq.ParquetFile(f).metadata.num_rows for f in glob.glob(args.input))
    t0 = time.time()
    # import by module path so DoFns pickle by reference (not as __main__) for the workers
    from bidcal.pipeline import beam_features as bf
    bf.run(args.input, args.output, args.workers)
    dt = time.time() - t0
    info = {"rows": n_in, "seconds": round(dt, 1), "rows_per_sec": round(n_in / dt, 1),
            "runner": "DirectRunner(multi_processing)", "workers": args.workers}
    print(json.dumps(info), flush=True)
    out = paths.TABLES / "pipeline_beam.json"
    log = json.loads(out.read_text()) if out.exists() else {}
    log[args.tag] = info
    out.write_text(json.dumps(log, indent=1))


if __name__ == "__main__":
    main()

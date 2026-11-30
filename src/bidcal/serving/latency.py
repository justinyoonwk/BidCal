"""CPU inference latency (p50/p99) per backend and batch size, and a size/latency-vs-AUC curve.

Run with the GPU hidden:  CUDA_VISIBLE_DEVICES=-1 python -m bidcal.serving.latency
  backends : TF SavedModel, ONNX Runtime fp32, ONNX Runtime dynamic int8
  batches  : 1, 16, 128, 1024
  e2e      : batch 1 including raw-feature transform (criteo_spec.transform_row)
Curve: every trained architecture (LR, DeepFM dims, DCN-v2 cross depths) is re-built with the
same shapes, exported to ONNX and timed; AUC comes from that run's test result.
"""
import json
import os
import time

import numpy as np

from bidcal import paths
from bidcal.data import criteo as D

EXPORT = paths.MODELS / "export"


def timeit(fn, n, warm=50):
    for _ in range(warm):
        fn()
    lat = np.empty(n)
    for i in range(n):
        t0 = time.perf_counter()
        fn()
        lat[i] = time.perf_counter() - t0
    return {"p50_ms": float(np.percentile(lat, 50) * 1e3),
            "p99_ms": float(np.percentile(lat, 99) * 1e3),
            "mean_ms": float(lat.mean() * 1e3), "n": n}


def backends(name):
    import onnxruntime as ort
    import tensorflow as tf
    out = EXPORT / name
    sm = tf.saved_model.load(str(out / "saved_model")).signatures["serving_default"]
    so = ort.SessionOptions()
    s32 = ort.InferenceSession(str(out / "model.onnx"), so, providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(out / "model_int8.onnx"), so,
                              providers=["CPUExecutionProvider"])
    return {
        "tf_saved_model": lambda ids, d: sm(ids=tf.constant(ids), dense=tf.constant(d))["p"].numpy(),
        "onnx_fp32": lambda ids, d: s32.run(None, {"ids": ids, "dense": d})[0],
        "onnx_int8": lambda ids, d: s8.run(None, {"ids": ids, "dense": d})[0],
    }


def raw_rows(n):
    """Sample raw rows from the Iceberg raw table files of the test day (for e2e timing)."""
    import pyarrow.parquet as pq
    d = paths.WAREHOUSE / "bidcal" / "criteo_raw" / "data"
    f = sorted(d.glob("day=6/*.parquet"))[0]
    return pq.read_table(f).slice(0, n).to_pylist()


def backend_table(name="deepfm"):
    from bidcal.features import criteo_spec as S
    from bidcal.pipeline.beam_features import load_vocab
    test = D.load_day(D.TEST_DAY, dense=True, frac=0.01)
    _, pfb = D.field_dims(1 << 18)
    D.apply_buckets(test.ids, pfb)
    rows = []
    for bname, f in backends(name).items():
        for bs in (1, 16, 128, 1024):
            n = 2000 if bs <= 16 else (500 if bs == 128 else 200)
            k = [0]

            def call():
                i = (k[0] * bs) % (len(test) - bs)
                k[0] += 1
                f(test.ids[i:i + bs], test.dense[i:i + bs])
            r = timeit(call, n)
            rows.append({"backend": bname, "batch": bs, **r,
                         "rows_per_sec": bs / (r["mean_ms"] / 1e3)})
            print(rows[-1], flush=True)
    # end to end, batch 1, raw row -> spec transform -> ONNX fp32
    vocab = load_vocab()
    raws = raw_rows(3000)
    f = backends(name)["onnx_fp32"]
    k = [0]

    def e2e():
        r = raws[k[0] % len(raws)]
        k[0] += 1
        o = S.transform_row(r, vocab)
        ids = np.asarray([o["cat_ids"]], np.int32)
        D.apply_buckets(ids, pfb)
        f(ids, np.asarray([o["dense"]], np.float32))
    r = timeit(e2e, 2000)
    rows.append({"backend": "onnx_fp32 + feature transform (raw row)", "batch": 1, **r,
                 "rows_per_sec": 1 / (r["mean_ms"] / 1e3)})
    print(rows[-1], flush=True)
    return rows


def curve():
    """Latency/size vs AUC for every trained configuration that has a run json."""
    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx
    from bidcal.serving.export import Serve, build_and_load
    runs = paths.RESULTS / "runs"
    configs = []
    for d in sorted(runs.glob("p2_*")):
        f = d / "seed0.json"
        if not f.exists() or "tune" in d.name or "loss" in d.name:
            continue
        r = json.loads(f.read_text())
        a = r["args"]
        configs.append((d.name, a, r["eval"]["test"]["auc"] if "test" in r["eval"] else None,
                        r["n_params"]))
    rng = np.random.default_rng(0)
    rows = []
    for tag, a, auc, n_params in configs:
        if auc is None:
            continue
        m, pfb = build_and_load(a["model"], None, dim=a["dim"], n_cross=a["n_cross"],
                                hidden=tuple(a["hidden"]), buckets=a["buckets"])
        s = Serve(m)
        spec = (tf.TensorSpec([None, 39], tf.int32, name="ids"),
                tf.TensorSpec([None, 13], tf.float32, name="dense"))
        path = paths.DATA / "tmp_curve.onnx"
        tf2onnx.convert.from_function(s.mod.predict, input_signature=spec, opset=17,
                                      output_path=str(path))
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        dims, _ = D.field_dims(a["buckets"])
        ids = np.stack([rng.integers(0, d, 256) for d in dims], 1).astype(np.int32)
        dense = rng.random((256, 13)).astype(np.float32)
        r1 = timeit(lambda: sess.run(None, {"ids": ids[:1], "dense": dense[:1]}), 1000)
        r256 = timeit(lambda: sess.run(None, {"ids": ids, "dense": dense}), 200)
        rows.append({"tag": tag, "model": a["model"], "dim": a["dim"], "n_cross": a["n_cross"],
                     "buckets": a["buckets"], "train_frac": a["train_frac"],
                     "n_params": n_params, "onnx_mb": path.stat().st_size / 1e6, "test_auc": auc,
                     "p50_ms_b1": r1["p50_ms"], "p99_ms_b1": r1["p99_ms"],
                     "p50_ms_b256": r256["p50_ms"], "p99_ms_b256": r256["p99_ms"]})
        print(rows[-1], flush=True)
        tf.keras.backend.clear_session()
    path.unlink(missing_ok=True)
    return rows


def main():
    import pandas as pd
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "-1", "run with CUDA_VISIBLE_DEVICES=-1"
    meta = {"cpu_threads": os.cpu_count(), "date": time.strftime("%Y-%m-%d %H:%M"),
            "note": "WSL2, CPU only, single process, onnxruntime default threads"}
    bt = pd.DataFrame(backend_table())
    bt.to_csv(paths.TABLES / "p6_latency_backends.csv", index=False)
    cv = pd.DataFrame(curve())
    cv.to_csv(paths.TABLES / "p6_cost_curve.csv", index=False)
    (paths.TABLES / "p6_latency_meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

"""Export trained CTR models to SavedModel and ONNX (fp32 + dynamic int8) and check parity.

  python -m bidcal.serving.export --ckpt p2_deepfm/seed0 --model deepfm --name deepfm
Outputs under data/models/export/<name>/ : saved_model/, model.onnx, model_int8.onnx
Writes results/tables/p6_export_<name>.json (sizes, parity, test AUC per format).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from bidcal import paths
from bidcal.data import criteo as D
from bidcal.metrics import core as M

EXPORT = paths.MODELS / "export"


def build_and_load(model, ckpt, dim=16, n_cross=3, hidden=(400, 400, 400), buckets=1 << 18):
    import tensorflow as tf
    from bidcal.models import ctr as C
    dims, pfb = D.field_dims(buckets)
    m = C.build(model, dims, 13, dim=dim, n_cross=n_cross, hidden=hidden)
    m({"ids": tf.zeros([1, 39], tf.int32), "dense": tf.zeros([1, 13], tf.float32)})
    if ckpt:
        m.load_weights(str(paths.MODELS / ckpt / "ckpt")).expect_partial()
    return m, pfb


class Serve:
    """tf.Module with a fixed signature: ids int32 [B, 39], dense float32 [B, 13] -> p [B]."""

    def __init__(self, keras_model):
        import tensorflow as tf
        self.mod = tf.Module()
        self.mod.model = keras_model

        @tf.function(input_signature=[tf.TensorSpec([None, 39], tf.int32, name="ids"),
                                      tf.TensorSpec([None, 13], tf.float32, name="dense")])
        def predict(ids, dense):
            return {"p": tf.sigmoid(keras_model({"ids": ids, "dense": dense}, training=False))}

        self.mod.predict = predict


def dir_bytes(p: Path):
    return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())


def export_all(keras_model, name):
    import tensorflow as tf
    import tf2onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    out = EXPORT / name
    out.mkdir(parents=True, exist_ok=True)
    s = Serve(keras_model)
    tf.saved_model.save(s.mod, str(out / "saved_model"),
                        signatures={"serving_default": s.mod.predict})
    spec = (tf.TensorSpec([None, 39], tf.int32, name="ids"),
            tf.TensorSpec([None, 13], tf.float32, name="dense"))
    tf2onnx.convert.from_function(s.mod.predict, input_signature=spec, opset=17,
                                  output_path=str(out / "model.onnx"))
    quantize_dynamic(str(out / "model.onnx"), str(out / "model_int8.onnx"),
                     weight_type=QuantType.QInt8)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="deepfm")
    ap.add_argument("--name", default=None)
    ap.add_argument("--dim", type=int, default=16)
    args = ap.parse_args()
    name = args.name or args.model
    import onnxruntime as ort
    import tensorflow as tf
    m, pfb = build_and_load(args.model, args.ckpt, dim=args.dim)
    out = export_all(m, name)
    test = D.load_day(D.TEST_DAY, dense=True)
    D.apply_buckets(test.ids, pfb)
    info = {"name": name, "ckpt": args.ckpt,
            "bytes_saved_model": dir_bytes(out / "saved_model"),
            "bytes_onnx": (out / "model.onnx").stat().st_size,
            "bytes_onnx_int8": (out / "model_int8.onnx").stat().st_size,
            "n_params": int(sum(np.prod(v.shape) for v in m.trainable_variables))}
    preds = {}
    sm = tf.saved_model.load(str(out / "saved_model")).signatures["serving_default"]
    preds["keras"] = np.concatenate([tf.sigmoid(m({"ids": test.ids[i:i + 65536],
                                                   "dense": test.dense[i:i + 65536]})).numpy()
                                     for i in range(0, len(test), 65536)])
    preds["saved_model"] = np.concatenate([sm(ids=tf.constant(test.ids[i:i + 65536]),
                                              dense=tf.constant(test.dense[i:i + 65536]))["p"].numpy()
                                           for i in range(0, len(test), 65536)])
    for k, f in (("onnx_fp32", "model.onnx"), ("onnx_int8", "model_int8.onnx")):
        sess = ort.InferenceSession(str(out / f), providers=["CPUExecutionProvider"])
        preds[k] = np.concatenate([sess.run(None, {"ids": test.ids[i:i + 65536],
                                                   "dense": test.dense[i:i + 65536]})[0]
                                   for i in range(0, len(test), 65536)])
    y = test.y.astype(np.float64)
    for k, p in preds.items():
        e = M.evaluate(y, p)
        info[f"test_{k}"] = {"auc": e["auc"], "logloss": e["logloss"], "ece": e["ece"],
                             "calib": e["calib"],
                             "max_abs_diff_vs_keras": float(np.abs(p - preds["keras"]).max())}
        print(k, info[f"test_{k}"], flush=True)
    info["date"] = time.strftime("%Y-%m-%d %H:%M")
    (paths.TABLES / f"p6_export_{name}.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

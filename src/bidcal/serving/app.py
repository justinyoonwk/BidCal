"""Minimal CTR serving API (FastAPI + ONNX Runtime, CPU).

POST /predict  {"rows": [{"I1": 3, ..., "C26": "e1be5ef2"}, ...]}  -> {"p": [...]}
The request carries raw Criteo fields; the same criteo_spec.transform_row used by the Beam
pipeline turns them into model ids, so serving and the batch pipeline share one code path.

  BIDCAL_MODEL=deepfm uvicorn bidcal.serving.app:app --host 127.0.0.1 --port 8008
"""
import os

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from pydantic import BaseModel

from bidcal import paths
from bidcal.data import criteo as D
from bidcal.features import criteo_spec as S
from bidcal.pipeline.beam_features import load_vocab

MODEL = os.environ.get("BIDCAL_MODEL", "deepfm")
FILE = os.environ.get("BIDCAL_ONNX", "model.onnx")
THREADS = int(os.environ.get("BIDCAL_ORT_THREADS", "1"))

so = ort.SessionOptions()
so.intra_op_num_threads = THREADS
SESSION = ort.InferenceSession(str(paths.MODELS / "export" / MODEL / FILE), so,
                               providers=["CPUExecutionProvider"])
VOCAB = load_vocab()
_, PER_FIELD_B = D.field_dims(1 << 18)

app = FastAPI()


class Req(BaseModel):
    rows: list[dict]


@app.post("/predict")
def predict(req: Req):
    feats = [S.transform_row(r, VOCAB) for r in req.rows]
    ids = np.asarray([f["cat_ids"] for f in feats], np.int32)
    D.apply_buckets(ids, PER_FIELD_B)
    dense = np.asarray([f["dense"] for f in feats], np.float32)
    p = SESSION.run(None, {"ids": ids, "dense": dense})[0]
    return {"p": p.astype(float).tolist()}


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL, "file": FILE}

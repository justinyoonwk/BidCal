"""Phase 6 freshness experiments on Criteo days 0-6 (DeepFM, seed 0, 1 epoch per update).

A. Staleness: train on a fixed 3-day window ending at day k (k = 2..5), evaluate on every
   later day d > k. staleness = d - k. Fixed window size separates "model age" from
   "amount of data". Retraining policies follow from the curve:
     daily retrain -> staleness 1, every 2 days -> 1,2,1,2..., frozen -> 1,2,3,4.
B. Incremental: base model on days 0-2, then for each new day d = 3,4,5:
     warm      : continue the previous model on day d only (1 epoch, Adam state kept)
     scratch   : new model on days 0..d (expanding window)
     scratch3  : new model on days d-2..d (sliding window)
   Each is evaluated on day d+1. Training seconds are recorded as the cost.

Caveat: the categorical vocabulary was built from days 0-4, so values first seen on days 3-4
already have hash ids when an older model is evaluated (they still have untrained embeddings).

  python -m bidcal.train.freshness
"""
import json
import time

import numpy as np
import pandas as pd

from bidcal import paths
from bidcal.data import criteo as D
from bidcal.metrics import core as M
from bidcal.train.ctr_train import Trainer, parse


def sub(all_split, days):
    m = np.isin(all_split.day, days)
    return np.nonzero(m)[0]


def new_trainer(lr, seed=0):
    args = parse(["--model", "deepfm", "--tag", "fresh", "--lr", str(lr)])
    args.seed = seed
    dims, _ = D.field_dims(args.buckets)
    return Trainer(args, dims, 0)


def evaluate(tr, full, day):
    idx = sub(full, [day])
    s = full.take(idx)
    p = tr.predict(s)
    return M.evaluate(s.y, p)


def main(lr=1e-3):
    _, pfb = D.field_dims(1 << 18)
    t0 = time.time()
    full = D.load_days(list(range(7)), dense=False)
    D.apply_buckets(full.ids, pfb)
    print(f"loaded {len(full)} rows in {time.time() - t0:.0f}s", flush=True)
    rows_a, rows_b = [], []

    # A. staleness
    for k in (2, 3, 4, 5):
        tr = new_trainer(lr)
        fit = tr.fit(full, sub(full, [k - 2, k - 1, k]))
        for d in range(k + 1, 7):
            e = evaluate(tr, full, d)
            rows_a.append({"train_window": f"{k - 2}-{k}", "eval_day": d, "staleness": d - k,
                           "auc": e["auc"], "logloss": e["logloss"], "ne": e["ne"],
                           "ece": e["ece"], "calib": e["calib"],
                           "train_seconds": fit["train_seconds"]})
            print("A", rows_a[-1], flush=True)
        del tr
    pd.DataFrame(rows_a).to_csv(paths.TABLES / "p6_staleness.csv", index=False)

    # B. incremental vs from scratch
    warm = new_trainer(lr)
    warm.fit(full, sub(full, [0, 1, 2]))
    for d in (3, 4, 5):
        fit_w = warm.fit(full, sub(full, [d]), epoch_offset=d)
        e = evaluate(warm, full, d + 1)
        rows_b.append({"new_day": d, "eval_day": d + 1, "method": "warm-start (day d only)",
                       "train_rows": int(len(sub(full, [d]))), **_m(e),
                       "train_seconds": fit_w["train_seconds"]})
        for name, days in (("scratch, days 0..d", list(range(d + 1))),
                           ("scratch, days d-2..d", [d - 2, d - 1, d])):
            tr = new_trainer(lr)
            fit = tr.fit(full, sub(full, days))
            e = evaluate(tr, full, d + 1)
            rows_b.append({"new_day": d, "eval_day": d + 1, "method": name,
                           "train_rows": int(len(sub(full, days))), **_m(e),
                           "train_seconds": fit["train_seconds"]})
            del tr
        for r in rows_b[-3:]:
            print("B", r, flush=True)
    pd.DataFrame(rows_b).to_csv(paths.TABLES / "p6_incremental.csv", index=False)
    (paths.TABLES / "p6_freshness_meta.json").write_text(json.dumps(
        {"model": "deepfm dim16", "lr": lr, "seed": 0, "date": time.strftime("%Y-%m-%d %H:%M"),
         "seconds": round(time.time() - t0, 1)}, indent=1))


def _m(e):
    return {k: e[k] for k in ("auc", "logloss", "ne", "ece", "calib")}


if __name__ == "__main__":
    main()

"""Phase 4: naive CVR vs ESMM-style entire-space multi-task training on Ali-CCP.

Example:
  python -m bidcal.train.mtl_train --arch shared_emb --objective entire --tag p4_esmm --seeds 0,1,2
Metrics on test (all computed by bidcal.metrics.core):
  ctr      : pCTR vs click, all impressions
  cvr_clk  : pCVR vs purchase, clicked impressions only (the standard CVR evaluation)
  ctcvr    : pCTR*pCVR vs click&purchase, all impressions (what bidding on conversions uses)
Diagnostics: mean pCVR on clicked vs non-clicked impressions.
"""
from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import pyarrow.parquet as pq

from bidcal import paths
from bidcal.metrics import core as M

RUNS = paths.RESULTS / "runs"
STATS = paths.TABLES / "aliccp_stats.json"


def load(split, frac=1.0, seed=0):
    """Read one column at a time into preallocated arrays.

    The first version read the whole arrow table and then copied it to numpy, peaking near
    11GB for the train split; together with Windows commit limits this coincided with two WSL
    VM crashes (SIGBUS in init). Column-wise reads keep the peak near the final array size.
    """
    f = pq.ParquetFile(paths.DATA / "aliccp" / f"{split}.parquet")
    names = f.schema_arrow.names
    cat = [c for c in names if c.startswith("c_")]
    den = [c for c in names if c.startswith("d_")]
    n = f.metadata.num_rows
    idx = None
    if frac < 1.0:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, int(n * frac), replace=False))
    m = n if idx is None else len(idx)

    def col(c, dtype):
        a = f.read(columns=[c]).column(0).to_numpy().astype(dtype, copy=False)
        return a if idx is None else a[idx]

    ids = np.empty((m, len(cat)), dtype=np.int32)
    for j, c in enumerate(cat):
        ids[:, j] = col(c, np.int32)
    dense = np.empty((m, len(den)), dtype=np.float32)
    for j, c in enumerate(den):
        dense[:, j] = col(c, np.float32)
    return ids, dense, col("click", np.float32), col("purchase", np.float32)


def field_dims():
    s = json.loads(STATS.read_text())
    return [max(s["max_id"][sp][c] for sp in ("train", "val", "test")) + 1
            for c in s["categorical"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="shared_emb",
                    choices=["separate", "shared_emb", "shared_bottom", "mmoe"])
    ap.add_argument("--objective", default="entire", choices=["clicked", "entire"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--eval", default="val,test")
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args(argv)
    if args.skip_existing:
        todo = [x for x in args.seeds.split(",") if not (RUNS / args.tag / f"seed{x}.json").exists()]
        if not todo:
            print(f"[{args.tag}] all seeds exist, skipping", flush=True)
            return
        args.seeds = ",".join(todo)

    import tensorflow as tf
    from bidcal.models.mtl import MultiTask, loss_fn

    t0 = time.time()
    tr = load("train", args.train_frac, seed=123)
    evals = {s: load(s) for s in args.eval.split(",")}
    print(f"loaded train={len(tr[2])} in {time.time() - t0:.0f}s", flush=True)
    dims = field_dims()
    out_dir = RUNS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    for seed in [int(s) for s in args.seeds.split(",")]:
        tf.keras.utils.set_random_seed(seed)
        model = MultiTask(dims, tr[1].shape[1], arch=args.arch, dim=args.dim)
        opt = tf.keras.optimizers.Adam(args.lr)
        lf = loss_fn(args.objective)

        @tf.function(reduce_retracing=True)
        def step(ids, dense, click, buy):
            with tf.GradientTape() as tape:
                a, b = model({"ids": ids, "dense": dense}, training=True)
                loss = lf(click, buy, a, b)
            g = tape.gradient(loss, model.trainable_variables)
            opt.apply_gradients(zip(g, model.trainable_variables))
            return loss

        @tf.function(reduce_retracing=True)
        def pred(ids, dense):
            a, b = model({"ids": ids, "dense": dense}, training=False)
            return tf.sigmoid(a), tf.sigmoid(b)

        ids, dense, click, buy = tr
        n = len(click)
        nb = n // args.batch
        t1 = time.time()
        for ep in range(args.epochs):
            perm = np.random.default_rng(seed * 100 + ep).permutation(n)

            def gen():
                for k in range(nb):
                    j = np.sort(perm[k * args.batch:(k + 1) * args.batch])
                    yield ids[j], dense[j], click[j], buy[j]

            sig = (tf.TensorSpec([args.batch, ids.shape[1]], tf.int32),
                   tf.TensorSpec([args.batch, dense.shape[1]], tf.float32),
                   tf.TensorSpec([args.batch], tf.float32), tf.TensorSpec([args.batch], tf.float32))
            ds = tf.data.Dataset.from_generator(gen, output_signature=sig).prefetch(16)
            for k, (a, b, c, d) in enumerate(ds):
                loss = step(a, b, c, d)
                if (k + 1) % 2000 == 0:
                    print(f"  step {k + 1}/{nb} loss {float(loss):.5f}", flush=True)
        t_train = time.time() - t1
        res = {"tag": args.tag, "seed": seed, "args": vars(args),
               "train_seconds": round(t_train, 1),
               "samples_per_sec": round(nb * args.batch * args.epochs / t_train, 1),
               "n_params": int(sum(np.prod(v.shape) for v in model.trainable_variables)),
               "env": {"host": platform.node(), "date": time.strftime("%Y-%m-%d %H:%M")},
               "eval": {}}
        for name, (eids, edense, eclick, ebuy) in evals.items():
            pc = np.empty(len(eclick), np.float32)
            pv = np.empty(len(eclick), np.float32)
            for s in range(0, len(eclick), 65536):
                a, b = pred(eids[s:s + 65536], edense[s:s + 65536])
                pc[s:s + 65536], pv[s:s + 65536] = a.numpy(), b.numpy()
            m = eclick == 1
            r = {"ctr": M.evaluate(eclick, pc),
                 "cvr_clk": M.evaluate(ebuy[m], pv[m]),
                 "ctcvr": M.evaluate(eclick * ebuy, pc * pv),
                 "mean_pcvr_clicked": float(pv[m].mean()),
                 "mean_pcvr_unclicked": float(pv[~m].mean()),
                 "true_cvr_clicked": float(ebuy[m].mean())}
            res["eval"][name] = r
            if args.save_preds:
                d = paths.DATA / "preds" / args.tag
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"seed{seed}_{name}_pctr.npy", pc)
                np.save(d / f"seed{seed}_{name}_pcvr.npy", pv)
            print(f"[{args.tag} seed{seed} {name}] ctr auc {r['ctr']['auc']:.4f} | "
                  f"cvr(clicked) auc {r['cvr_clk']['auc']:.4f} calib {r['cvr_clk']['calib']:.3f} | "
                  f"ctcvr auc {r['ctcvr']['auc']:.4f} ll {r['ctcvr']['logloss']:.6f} "
                  f"calib {r['ctcvr']['calib']:.3f} | pCVR clicked {r['mean_pcvr_clicked']:.4f} "
                  f"unclicked {r['mean_pcvr_unclicked']:.4f}", flush=True)
        (out_dir / f"seed{seed}.json").write_text(json.dumps(res, indent=1))
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()

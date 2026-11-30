"""Train/evaluate a CTR model on the Criteo time split. Used by Phases 2, 3 and 6.

Example:
  python -m bidcal.train.ctr_train --model deepfm --seeds 0,1,2 --tag p2_deepfm
Writes results/runs/<tag>/seed<k>.json and (optionally) data/preds/<tag>/seed<k>_<split>.npy
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np

from bidcal import paths
from bidcal.data import criteo as D
from bidcal.metrics import core as M

RUNS = paths.RESULTS / "runs"
PREDS = paths.DATA / "preds"


def gpu_name():
    try:
        return subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                       text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def negative_downsample(y, rate, seed):
    """Keep all positives and each negative with probability `rate`. Returns kept indices."""
    if rate >= 1.0:
        return np.arange(len(y))
    rng = np.random.default_rng(10_000 + seed)
    keep = (y == 1) | (rng.random(len(y)) < rate)
    return np.nonzero(keep)[0]


def downsample_correct(p, rate):
    """q = p / (p + (1 - p) / w): undo negative downsampling at rate w."""
    p = np.asarray(p, dtype=np.float64)
    return p / (p + (1.0 - p) / rate)


class Trainer:
    def __init__(self, args, field_dims, n_dense):
        import tensorflow as tf
        from bidcal.models import ctr as C
        self.tf, self.args = tf, args
        for g in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except RuntimeError:
                pass
        tf.keras.utils.set_random_seed(args.seed)
        self.model = C.build(args.model, field_dims, n_dense, dim=args.dim,
                             n_cross=args.n_cross, hidden=tuple(args.hidden), l2=args.l2,
                             dropout=args.dropout)
        self.loss_fn = C.make_loss(args.loss, pos_weight=args.pos_weight, gamma=args.gamma,
                                   alpha=args.alpha)
        # legacy Adam: the TF 2.15 Keras Adam (jit_compile) recompiles per step on sparse grads
        self.opt = tf.keras.optimizers.legacy.Adam(learning_rate=args.lr)
        self.n_dense = n_dense

        @tf.function(reduce_retracing=True)
        def train_step(ids, dense, y):
            with tf.GradientTape() as tape:
                logits = self.model({"ids": ids, "dense": dense}, training=True)
                loss = self.loss_fn(y, logits)
                if self.model.losses:
                    loss += tf.add_n(self.model.losses)
            grads = tape.gradient(loss, self.model.trainable_variables)
            self.opt.apply_gradients(zip(grads, self.model.trainable_variables))
            return loss

        @tf.function(reduce_retracing=True)
        def predict_step(ids, dense):
            return tf.sigmoid(self.model({"ids": ids, "dense": dense}, training=False))

        self.train_step, self.predict_step = train_step, predict_step

    def fit(self, split, idx, epochs=1, log_every=1000, epoch_offset=0):
        """Plain Python loop; each batch is gathered from host numpy arrays.

        Measured on real batches (DCN-v2, batch 4096, RTX 3090): tf.data.from_generator
        54k samples/s; GPU-resident int32 ids 33k (TF keeps int32 GPU tensors in host memory);
        new Keras Adam (jit_compile=True) recompiles each step because the number of unique
        embedding rows changes (~70 ms/step); legacy Adam with this loop 13.6 ms/step.
        """
        a = self.args
        log_every = int(getattr(a, "log_every", log_every))
        n_seen, t_train, step, losses = 0, 0.0, 0, []
        for ep in range(epochs):
            rng = np.random.default_rng(a.seed * 100 + ep + epoch_offset)
            perm = idx[rng.permutation(len(idx))]
            nb = len(perm) // a.batch  # drop remainder
            t0 = time.time()
            for b in range(nb):
                j = np.sort(perm[b * a.batch:(b + 1) * a.batch])
                loss = self.train_step(split.ids[j], split.dense[j], split.y[j])
                step += 1
                if step % log_every == 0:
                    losses.append(float(loss))
                    print(f"  ep{ep} step {step}/{nb * epochs} loss {float(loss):.5f} "
                          f"{(b + 1) * a.batch / (time.time() - t0):.0f} samples/s", flush=True)
            float(loss)  # wait for the last step
            t_train += time.time() - t0
            n_seen += nb * a.batch
        return {"train_seconds": round(t_train, 1), "train_samples": int(n_seen),
                "samples_per_sec": round(n_seen / t_train, 1), "steps": step,
                "loss_trace": losses}

    def predict(self, split, batch=65536):
        out = np.empty(len(split), dtype=np.float32)
        for s in range(0, len(split), batch):
            e = min(s + batch, len(split))
            out[s:e] = self.predict_step(split.ids[s:e], split.dense[s:e]).numpy()
        return out


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepfm", choices=["lr", "deepfm", "dcnv2"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--dim", type=int, default=16)
    ap.add_argument("--n-cross", type=int, default=3)
    ap.add_argument("--hidden", type=int, nargs="+", default=[400, 400, 400])
    ap.add_argument("--buckets", type=int, default=1 << 18)
    ap.add_argument("--loss", default="bce", choices=["bce", "wbce", "focal"])
    ap.add_argument("--pos-weight", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--l2", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--train-days", default="0,1,2,3,4")
    ap.add_argument("--eval-days", default="5,6")
    ap.add_argument("--train-frac", type=float, default=1.0)
    ap.add_argument("--neg-rate", type=float, default=1.0)
    ap.add_argument("--save-preds", action="store_true")
    ap.add_argument("--save-model", default=None)
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--n-boot", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--skip-existing", action="store_true")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.skip_existing:
        seeds = [x for x in seeds if not (RUNS / args.tag / f"seed{x}.json").exists()]
        if not seeds:
            print(f"[{args.tag}] all seeds exist, skipping", flush=True)
            return
        args.seeds = ",".join(map(str, seeds))
    train_days = [int(d) for d in args.train_days.split(",")]
    eval_days = [int(d) for d in args.eval_days.split(",")]
    use_dense = not args.no_dense and args.model in ("lr", "dcnv2")
    field_dims, per_field_b = D.field_dims(args.buckets)

    t0 = time.time()
    train = D.load_days(train_days, dense=use_dense, frac=args.train_frac, seed=0)
    D.apply_buckets(train.ids, per_field_b)
    evals = {}
    for d in eval_days:
        s = D.load_day(d, dense=use_dense)
        D.apply_buckets(s.ids, per_field_b)
        evals[d] = s
    t_load = time.time() - t0
    print(f"loaded train={len(train)} eval={[len(s) for s in evals.values()]} in {t_load:.0f}s",
          flush=True)

    out_dir = RUNS / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for seed in [int(s) for s in args.seeds.split(",")]:
        args.seed = seed
        idx = negative_downsample(train.y, args.neg_rate, seed)
        tr = Trainer(args, field_dims, train.dense.shape[1])
        fit = tr.fit(train, idx, epochs=args.epochs)
        n_params = int(sum(np.prod(v.shape) for v in tr.model.trainable_variables))
        res = {"tag": args.tag, "seed": seed, "args": vars(args), "fit": fit,
               "n_params": n_params, "train_rows": int(len(idx)),
               "train_pos_rate": float(train.y[idx].mean()),
               "env": {"gpu": gpu_name(), "host": platform.node(),
                       "data_snapshot": D.manifest()["snapshot_id"],
                       "date": time.strftime("%Y-%m-%d %H:%M"), "load_seconds": round(t_load, 1)},
               "eval": {}}
        for d, s in evals.items():
            p = tr.predict(s)
            name = {D.VALID_DAY: "valid", D.TEST_DAY: "test"}.get(d, f"day{d}")
            res["eval"][name] = M.evaluate(s.y, p)
            if args.neg_rate < 1.0:
                res["eval"][name + "_corrected"] = M.evaluate(s.y,
                                                             downsample_correct(p, args.neg_rate))
            if args.save_preds:
                (PREDS / args.tag).mkdir(parents=True, exist_ok=True)
                np.save(PREDS / args.tag / f"seed{seed}_{name}.npy", p)
            if args.n_boot and name == "test":
                b = M.bootstrap(s.y, {"m": p}, n_boot=args.n_boot)["m"]
                res["eval"]["test_ci"] = {k: v for k, v in b.items() if k.endswith("_ci")}
        if args.save_model:
            tr.model.save_weights(str(paths.MODELS / args.save_model / f"seed{seed}" / "ckpt"))
        (out_dir / f"seed{seed}.json").write_text(json.dumps(res, indent=1))
        ev = res["eval"]
        print(f"[{args.tag} seed{seed}] " + " | ".join(
            f"{k}: auc {v['auc']:.4f} ll {v['logloss']:.4f} ne {v['ne']:.4f} ece {v['ece']:.4f} "
            f"calib {v['calib']:.3f}" for k, v in ev.items() if "auc" in v)
            + f" | {fit['samples_per_sec']:.0f} samples/s", flush=True)
        del tr
        import tensorflow as tf
        tf.keras.backend.clear_session()


if __name__ == "__main__":
    main()

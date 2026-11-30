"""Phase 3 analysis: downsampling, post-hoc calibration, segment calibration.

Reads predictions saved by ctr_train (--save-preds) and writes tables + figures.
  python -m bidcal.calibration.analysis
"""
from __future__ import annotations

import json
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from bidcal import paths  # noqa: E402
from bidcal.calibration import methods as CM  # noqa: E402
from bidcal.data import criteo as D  # noqa: E402
from bidcal.features import criteo_spec as S  # noqa: E402
from bidcal.metrics import core as M  # noqa: E402

PREDS = paths.DATA / "preds"
RUNS = paths.RESULTS / "runs"
OUT = paths.TABLES
FIG = paths.FIGURES
RATES = [1.0, 0.5, 0.1, 0.03]


def rate_tag(r):
    return "p2_main_deepfm" if r == 1.0 else f"p3_ds_{r:g}"


def load_pred(tag, seed, split):
    return np.load(PREDS / tag / f"seed{seed}_{split}.npy").astype(np.float64)


def downsampling_table(y_test):
    rows = []
    for r in RATES:
        tag = rate_tag(r)
        for f in sorted((RUNS / tag).glob("seed*.json")):
            res = json.loads(f.read_text())
            seed = res["seed"]
            p = load_pred(tag, seed, "test")
            q = CM.downsample_correct(p, r)
            raw, cor = M.evaluate(y_test, p), M.evaluate(y_test, q)
            rows.append({"neg_rate": r, "seed": seed, "train_rows": res["train_rows"],
                         "train_pos_rate": res["train_pos_rate"],
                         "train_seconds": res["fit"]["train_seconds"],
                         "samples_per_sec": res["fit"]["samples_per_sec"],
                         "auc": raw["auc"], "logloss_raw": raw["logloss"],
                         "logloss_corr": cor["logloss"], "ne_corr": cor["ne"],
                         "ece_raw": raw["ece"], "ece_corr": cor["ece"],
                         "calib_raw": raw["calib"], "calib_corr": cor["calib"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "p3_downsampling_runs.csv", index=False)
    agg = df.groupby("neg_rate", sort=False).agg(["mean", "std"])
    cols = ["train_rows", "train_seconds", "auc", "logloss_raw", "logloss_corr", "ne_corr",
            "ece_raw", "ece_corr", "calib_raw", "calib_corr"]
    lines = ["| neg rate w | seeds | train rows | train s | AUC | logloss raw | logloss corrected "
             "| NE corrected | ECE raw | ECE corrected | calib raw | calib corrected |",
             "|" + "---|" * 12]
    for r in RATES:
        if r not in agg.index:
            continue
        a = agg.loc[r]
        n = int((df.neg_rate == r).sum())

        def f(c, nd=4):
            sd = a[(c, "std")]
            return f"{a[(c, 'mean')]:.{nd}f}" + (f" ± {sd:.{nd}f}" if n > 1 and sd == sd else "")
        lines.append(f"| {r:g} | {n} | {a[('train_rows', 'mean')]:,.0f} | "
                     f"{a[('train_seconds', 'mean')]:.0f} | {f('auc')} | {f('logloss_raw')} | "
                     f"{f('logloss_corr')} | {f('ne_corr')} | {f('ece_raw')} | {f('ece_corr')} | "
                     f"{f('calib_raw', 3)} | {f('calib_corr', 3)} |")
    return "\n".join(lines) + "\n", df


def calibrator_table(y_valid, y_test, n_boot=50):
    """Fit each calibrator on valid, evaluate on test, for several base predictors."""
    bases = {"DeepFM BCE": ("p2_main_deepfm", None),
             "DeepFM BCE, neg rate 0.1 (uncorrected)": ("p3_ds_0.1", 0.1),
             "DeepFM weighted BCE (pos x5)": ("p2_loss_wbce5", 1 / 5),
             "DeepFM weighted BCE (pos x30)": ("p2_loss_wbce30", 1 / 30),
             "DeepFM focal (gamma 2)": ("p2_loss_focal2", None)}
    rows, curves = [], {}
    for name, (tag, rate) in bases.items():
        if not (PREDS / tag / "seed0_valid.npy").exists():
            continue
        pv, pt = load_pred(tag, 0, "valid"), load_pred(tag, 0, "test")
        variants = {"none": pt}
        if rate is not None:
            # positive weight k == negative rate 1/k in expectation, so the same formula applies
            variants["downsample formula"] = CM.downsample_correct(pt, rate)
        for mname, cls in CM.METHODS.items():
            variants[mname] = cls().fit(pv, y_valid)(pt)
        boot = M.bootstrap(y_test, variants, n_boot=n_boot, seed=1) if n_boot else None
        for vname, p in variants.items():
            if boot is None:
                curves[(name, vname)] = M.reliability(y_test, p, n_bins=20)
                continue
            b = boot[vname]
            e = b["point"]
            rows.append({"base model": name, "calibration": vname,
                         "AUC": f"{e['auc']:.4f}", "logloss": f"{e['logloss']:.5f}",
                         "ECE": f"{e['ece']:.5f} [{b['ece_ci'][0]:.5f}, {b['ece_ci'][1]:.5f}]",
                         "calib (pred/actual)": f"{e['calib']:.3f}"})
            curves[(name, vname)] = M.reliability(y_test, p, n_bins=20)
    return pd.DataFrame(rows), curves


def seed_variance_table(y_valid, y_test):
    """Calibration of the 3 DeepFM seeds before and after valid-fitted calibrators."""
    rows = []
    for seed in (0, 1, 2):
        try:
            pv, pt = load_pred("p2_main_deepfm", seed, "valid"), load_pred("p2_main_deepfm", seed, "test")
        except FileNotFoundError:
            continue
        r = {"seed": seed}
        for name, p in [("raw", pt)] + [(m, cls().fit(pv, y_valid)(pt)) for m, cls in CM.METHODS.items()]:
            e = M.evaluate(y_test, p)
            r[f"calib_{name}"] = e["calib"]
            r[f"ece_{name}"] = e["ece"]
            r[f"logloss_{name}"] = e["logloss"]
            r[f"auc_{name}"] = e["auc"]
        rows.append(r)
    return pd.DataFrame(rows)


def reliability_figure(curves):
    keys = [k for k in curves if k[1] in ("none", "platt", "isotonic", "downsample formula")]
    bases = list(dict.fromkeys(k[0] for k in keys))
    fig, axes = plt.subplots(1, len(bases), figsize=(4.2 * len(bases), 4.2), squeeze=False)
    for ax, b in zip(axes[0], bases):
        mx = 0
        for (bn, vn), (mp, my, cnt) in curves.items():
            if bn != b or vn not in ("none", "platt", "isotonic", "downsample formula"):
                continue
            ax.plot(mp, my, marker="o", ms=3, label=vn)
            mx = max(mx, mp.max(), my.max())
        ax.plot([0, mx], [0, mx], "k--", lw=0.8)
        ax.set_title(b, fontsize=9)
        ax.set_xlabel("mean predicted CTR (20 equal-mass bins)")
        ax.set_ylabel("observed CTR")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "p3_reliability.png", dpi=130)


def raw_value_map(field):
    """hashed id -> raw categorical string for frequent values (for readable segment names)."""
    t = pq.read_table(str(paths.ARRAYS / "criteo" / "vocab_parquet"))
    out = {}
    for f, v in zip(t.column("field").to_pylist(), t.column("value").to_pylist()):
        if f == field:
            out[S.RESERVED + zlib.crc32(f"{f}:{v}".encode()) % S.HASH_SPACE] = v
    return out


def load_cols(day, fields):
    """[n, len(fields)] int32 ids for categorical fields, rows in the same order as load_day."""
    files = D.manifest()["days"][str(day)]["files"]
    cols = [f"f{len(S.NUM_FIELDS) + S.CAT_FIELDS.index(f)}" for f in fields]
    ts = [pq.read_table(p, columns=["row_key"] + cols) for p in files]
    order = np.argsort(np.concatenate([t.column("row_key").to_numpy() for t in ts]), kind="stable")
    return np.stack([np.concatenate([t.column(c).to_numpy() for t in ts])[order] for c in cols], 1)


def segment_table(y_valid, y_test, top_k=5, min_n=20000):
    pv, pt = load_pred("p2_main_deepfm", 0, "valid"), load_pred("p2_main_deepfm", 0, "test")
    platt = CM.Platt().fit(pv, y_valid)
    pt_global = platt(pt)
    fields = ["C6", "C9", "C13", "C14", "C16", "C17", "C19", "C20", "C25", "C26"]
    # read only the 10 needed id columns (full 39-column loads of two days, run next to a GPU
    # job, contributed to a WSL VM crash from memory pressure)
    valid_ids = load_cols(D.VALID_DAY, fields)
    test_ids = load_cols(D.TEST_DAY, fields)
    rows = []
    for f in fields:
        j = fields.index(f)
        vmap = raw_value_map(f)
        vals, cnt = np.unique(test_ids[:, j], return_counts=True)
        for v in vals[np.argsort(-cnt)][:top_k]:
            m = test_ids[:, j] == v
            if m.sum() < min_n:
                continue
            mv = valid_ids[:, j] == v
            seg_platt = CM.Platt().fit(pv[mv], y_valid[mv]) if mv.sum() > 1000 else None
            name = {0: "<missing>", 1: "<rare>"}.get(int(v), vmap.get(int(v), str(v)))
            yt = y_test[m]
            rows.append({"segment": f"{f}={name}", "test_n": int(m.sum()),
                         "share": float(m.mean()), "ctr": float(yt.mean()),
                         "auc_in_segment": M.auc(yt, pt[m]),
                         "calib_raw": M.calib_ratio(yt, pt[m]),
                         "calib_global_platt": M.calib_ratio(yt, pt_global[m]),
                         "calib_segment_platt": (M.calib_ratio(yt, seg_platt(pt[m]))
                                                 if seg_platt else np.nan),
                         "ece_raw": M.ece(yt, pt[m], n_bins=10),
                         "ece_global_platt": M.ece(yt, pt_global[m], n_bins=10),
                         "ece_segment_platt": (M.ece(yt, seg_platt(pt[m]), n_bins=10)
                                               if seg_platt else np.nan)})
    df = pd.DataFrame(rows)
    df["abs_log_calib"] = np.abs(np.log(df["calib_raw"]))
    df = df.sort_values("abs_log_calib", ascending=False)
    df.to_csv(OUT / "p3_segments.csv", index=False)
    return df


def main():
    y_valid = D.load_day(D.VALID_DAY, dense=False).y.astype(np.float64)
    y_test = D.load_day(D.TEST_DAY, dense=False).y.astype(np.float64)
    md = ["# Phase 3: calibration and negative downsampling\n",
          "All numbers: Criteo test day 6 (7,204,072 rows), models trained on days 0-4, "
          "calibrators fitted on valid day 5. DeepFM, 1 epoch.\n"]
    ds_md, _ = downsampling_table(y_test)
    md += ["## Negative downsampling (mean ± std over seeds)\n",
           "corrected = q = p / (p + (1 - p) / w)\n", ds_md]
    if (OUT / "p3_calibrators.csv").exists() and (OUT / "p3_calibrators.csv").stat().st_size > 0:
        # bootstrap table already computed; only rebuild the reliability curves
        _, curves = calibrator_table(y_valid, y_test, n_boot=0)
        cal = pd.read_csv(OUT / "p3_calibrators.csv")
    else:
        cal, curves = calibrator_table(y_valid, y_test)
        cal.to_csv(OUT / "p3_calibrators.csv", index=False)
    cols = list(cal.columns)
    md += ["\n## Post-hoc calibration (fit on valid, test metrics; ECE 95% CI from 50 "
           "Poisson bootstrap replicates; seed 0)\n",
           "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in cal.iterrows()]
    reliability_figure(curves)
    sv = seed_variance_table(y_valid, y_test)
    sv.to_csv(OUT / "p3_seed_variance.csv", index=False)
    md += ["\n\n## Seed variance of calibration (DeepFM BCE, 3 seeds, test; calibrators "
           "fitted on each seed's valid predictions)\n",
           "| seed | " + " | ".join(f"calib {m}" for m in ["raw"] + list(CM.METHODS)) +
           " | " + " | ".join(f"ECE {m}" for m in ["raw"] + list(CM.METHODS)) + " | AUC raw | AUC isotonic |",
           "|" + "---|" * (3 + 2 * (1 + len(CM.METHODS)))]
    for _, r in sv.iterrows():
        md.append(f"| {int(r['seed'])} | " + " | ".join(f"{r['calib_' + m]:.3f}" for m in ["raw"] + list(CM.METHODS))
                  + " | " + " | ".join(f"{r['ece_' + m]:.5f}" for m in ["raw"] + list(CM.METHODS))
                  + f" | {r['auc_raw']:.4f} | {r['auc_isotonic']:.4f} |")
    if len(sv) > 1:
        md.append("| std | " + " | ".join(f"{sv['calib_' + m].std(ddof=1):.3f}" for m in ["raw"] + list(CM.METHODS))
                  + " | " + " | ".join(f"{sv['ece_' + m].std(ddof=1):.5f}" for m in ["raw"] + list(CM.METHODS)) + " | | |")
    seg = segment_table(y_valid, y_test)
    md += ["\n\n## Segment calibration (DeepFM BCE seed 0, test; top values of selected fields; "
           "sorted by |log calib|)\n",
           "| segment | test n | CTR | AUC in seg | calib raw | calib global Platt | "
           "calib segment Platt | ECE raw | ECE global Platt | ECE segment Platt |",
           "|" + "---|" * 10]
    for _, r in seg.head(15).iterrows():
        md.append(f"| {r['segment']} | {r['test_n']:,} | {r['ctr']:.4f} | "
                  f"{r['auc_in_segment']:.4f} | {r['calib_raw']:.3f} | "
                  f"{r['calib_global_platt']:.3f} | {r['calib_segment_platt']:.3f} | "
                  f"{r['ece_raw']:.4f} | {r['ece_global_platt']:.4f} | "
                  f"{r['ece_segment_platt']:.4f} |")
    (OUT / "p3_calibration.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()

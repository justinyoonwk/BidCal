"""Build markdown result tables from the JSON/CSV outputs. All README numbers come from here.
Usage: python scripts/make_tables.py [p1 p2 p4 ...]  -> results/tables/*.md"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
T = ROOT / "results" / "tables"
RUNS = ROOT / "results" / "runs"
NL = "\n"


def md(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return NL.join(out) + NL


def load_runs(prefix):
    out = {}
    for d in sorted(RUNS.glob(prefix + "*")):
        rs = [json.loads(f.read_text()) for f in sorted(d.glob("seed*.json"))]
        if rs:
            out[d.name] = rs
    return out


def fmt_ms(vals, nd=4):
    v = np.array(vals, dtype=float)
    return f"{v.mean():.{nd}f}" + (f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else "")


def p1():
    p = json.loads((T / "pipeline_criteo.json").read_text())
    rows = [{"stage": f"spark {k}", "rows": f"{v['rows']:,}", "seconds": v["seconds"],
             "rows/s": f"{v['rows_per_sec']:,.0f}"} for k, v in p.items() if k != "env"]
    bpath = T / "pipeline_beam.json"
    for k, v in (json.loads(bpath.read_text()) if bpath.exists() else {}).items():
        rows.append({"stage": f"beam features ({v['runner']}, {v['workers']} workers, {k})",
                     "rows": f"{v['rows']:,}", "seconds": v["seconds"],
                     "rows/s": f"{v['rows_per_sec']:,.0f}"})
    sk = json.loads((T / "skew_check.json").read_text())
    s = "## Phase 1 pipeline (local Spark local[12], WSL2, data on /mnt/c)" + NL + NL
    s += md(rows, ["stage", "rows", "seconds", "rows/s"])
    s += (NL + f"Skew check (Spark vs Beam, {sk['sample']}): joined {sk['joined']:,} rows, "
          f"id mismatches {sk['id_mismatch_total']}, label mismatches {sk['label_mismatch']}, "
          f"max |dense diff| {sk['dense_max_abs_diff']}, rows fully equal "
          f"{sk['rows_fully_equal']:,}" + NL)
    (T / "p1_pipeline.md").write_text(s)
    print(s)


def p2():
    from bidcal.data import criteo as D
    from bidcal.metrics import core as M
    out = ["# Phase 2: CTR models on Criteo (train days 0-4, valid day 5, test day 6)" + NL]
    tune = load_runs("p2_tune")
    out.append("## Learning-rate check (seed 0, valid day 5 only; test not used)" + NL)
    rows = [{"run": k, "valid AUC": f"{v[0]['eval']['valid']['auc']:.4f}",
             "valid logloss": f"{v[0]['eval']['valid']['logloss']:.5f}"} for k, v in tune.items()]
    out.append(md(rows, ["run", "valid AUC", "valid logloss"]))

    main = load_runs("p2_main")
    rows = []
    for k, rs in main.items():
        t = [r["eval"]["test"] for r in rs]
        ci = rs[0]["eval"].get("test_ci", {})
        rows.append({"model": k.replace("p2_main_", ""), "seeds": len(rs),
                     "params": f"{rs[0]['n_params']:,}",
                     "train samples/s": f"{np.mean([r['fit']['samples_per_sec'] for r in rs]):,.0f}",
                     "train s": f"{np.mean([r['fit']['train_seconds'] for r in rs]):.0f}",
                     "test AUC": fmt_ms([x["auc"] for x in t]),
                     "AUC 95% CI (seed 0)": (f"[{ci['auc_ci'][0]:.4f}, {ci['auc_ci'][1]:.4f}]"
                                             if ci else ""),
                     "logloss": fmt_ms([x["logloss"] for x in t], 5),
                     "NE": fmt_ms([x["ne"] for x in t]),
                     "ECE": fmt_ms([x["ece"] for x in t], 5),
                     "calib": fmt_ms([x["calib"] for x in t], 3)})
    if rows:
        out.append(NL + "## Main comparison (mean ± std over seeds; CI = 200 Poisson bootstrap "
                   "reps of the test day, seed 0)" + NL)
        out.append(md(rows, list(rows[0].keys())))

    y = D.load_day(D.TEST_DAY, dense=False).y.astype(np.float64)
    preds = {}
    for name in ("lr", "deepfm", "dcnv2"):
        f = ROOT / "data" / "preds" / f"p2_main_{name}" / "seed0_test.npy"
        if f.exists():
            preds[name] = np.load(f).astype(np.float64)
    if "lr" in preds and len(preds) > 1:
        b = M.bootstrap(y, preds, n_boot=200, seed=7, baseline="lr")
        rows = []
        for k in preds:
            if k == "lr":
                continue
            r = b[k]
            rows.append({"comparison": f"{k} - lr",
                         "dAUC 95% CI": "[{:.4f}, {:.4f}]".format(*r["d_auc_vs_lr_ci"]),
                         "dlogloss 95% CI": "[{:.5f}, {:.5f}]".format(*r["d_logloss_vs_lr_ci"])})
        if "dcnv2" in preds and "deepfm" in preds:
            b2 = M.bootstrap(y, {"deepfm": preds["deepfm"], "dcnv2": preds["dcnv2"]},
                             n_boot=200, seed=7, baseline="deepfm")["dcnv2"]
            rows.append({"comparison": "dcnv2 - deepfm",
                         "dAUC 95% CI": "[{:.4f}, {:.4f}]".format(*b2["d_auc_vs_deepfm_ci"]),
                         "dlogloss 95% CI": "[{:.5f}, {:.5f}]".format(
                             *b2["d_logloss_vs_deepfm_ci"])})
        out.append(NL + "## Paired bootstrap differences (seed 0 predictions, same resampled "
                   "rows, 200 reps)" + NL)
        out.append(md(rows, ["comparison", "dAUC 95% CI", "dlogloss 95% CI"]))

    abl = load_runs("p2_abl")

    def abl_rows(prefix, key, label):
        rr = []
        items = [(k, rs) for k, rs in abl.items() if k.startswith(prefix)]
        for k, rs in sorted(items, key=lambda kv: kv[1][0]["args"][key]):
            r = rs[0]
            t = r["eval"]["test"]
            v = r["args"][key]
            rr.append({label: (f"2^{int(np.log2(v))}" if key == "buckets" else v),
                       "params": f"{r['n_params']:,}",
                       "valid AUC": f"{r['eval']['valid']['auc']:.4f}",
                       "test AUC": f"{t['auc']:.4f}", "test logloss": f"{t['logloss']:.5f}",
                       "test ECE": f"{t['ece']:.5f}",
                       "train samples/s": f"{r['fit']['samples_per_sec']:,.0f}"})
        return rr

    out.append(NL + "## Ablations (50% of train days 0-4, single seed 0)" + NL)
    for prefix, key, label, title in (
            ("p2_abl_dim", "dim", "embedding dim", "DeepFM embedding size"),
            ("p2_abl_cross", "n_cross", "cross layers", "DCN-v2 cross layers"),
            ("p2_abl_hash", "buckets", "hash bucket cap B", "DeepFM hash buckets")):
        rr = abl_rows(prefix, key, label)
        if rr:
            out.append(NL + f"### {title}" + NL)
            out.append(md(rr, list(rr[0].keys())))

    loss = load_runs("p2_loss")
    rows = []
    base = main.get("p2_main_deepfm", [None])[0]
    if base:
        t = base["eval"]["test"]
        rows.append({"loss": "BCE (p2_main_deepfm seed 0)", "test AUC": f"{t['auc']:.4f}",
                     "logloss": f"{t['logloss']:.5f}", "ECE": f"{t['ece']:.5f}",
                     "calib": f"{t['calib']:.3f}"})
    for k, rs in loss.items():
        t = rs[0]["eval"]["test"]
        rows.append({"loss": k.replace("p2_loss_", ""), "test AUC": f"{t['auc']:.4f}",
                     "logloss": f"{t['logloss']:.5f}", "ECE": f"{t['ece']:.5f}",
                     "calib": f"{t['calib']:.3f}"})
    if rows:
        out.append(NL + "## Loss design (DeepFM, full train, seed 0)" + NL)
        out.append(md(rows, ["loss", "test AUC", "logloss", "ECE", "calib"]))
    text = NL.join(out)
    (T / "p2_ctr.md").write_text(text)
    print(text)


def p4():
    runs = load_runs("p4_")
    out = ["# Phase 4: CVR and multi-task on Ali-CCP (provided train/test split; test only)" + NL,
           "cvr(clicked) = pCVR vs purchase on clicked test impressions; ctcvr = pCTR x pCVR vs "
           "click&purchase on all test impressions. mean ± std over seeds." + NL]
    rows = []
    for k, rs in runs.items():
        a = rs[0]["args"]
        t = [r["eval"]["test"] for r in rs]
        rows.append({"run": k, "arch": a["arch"], "CVR objective": a["objective"],
                     "train frac": a["train_frac"], "seeds": len(rs),
                     "CTR AUC": fmt_ms([x["ctr"]["auc"] for x in t]),
                     "CVR AUC (clicked)": fmt_ms([x["cvr_clk"]["auc"] for x in t]),
                     "CTCVR AUC": fmt_ms([x["ctcvr"]["auc"] for x in t]),
                     "CTCVR logloss": fmt_ms([x["ctcvr"]["logloss"] for x in t], 6),
                     "CTCVR calib": fmt_ms([x["ctcvr"]["calib"] for x in t], 3),
                     "CVR calib (clicked)": fmt_ms([x["cvr_clk"]["calib"] for x in t], 3),
                     "mean pCVR clicked / unclicked": "{:.4f} / {:.4f}".format(
                         np.mean([x["mean_pcvr_clicked"] for x in t]),
                         np.mean([x["mean_pcvr_unclicked"] for x in t])),
                     "samples/s": f"{np.mean([r['samples_per_sec'] for r in rs]):,.0f}"})
    text = NL.join(out) + NL + (md(rows, list(rows[0].keys())) if rows else "")
    (T / "p4_mtl.md").write_text(text)
    print(text)



def p5():
    import pandas as pd
    out = ["# Phase 5: bidding simulation on iPinYou season 2 (offline replay, simulation)" + NL,
           "Second-price replay on logged winning impressions: win if bid > logged paying price, "
           "pay the logged price. Budgets are fractions of the test period's total logged cost. "
           "Strategy parameters are tuned on the valid day (06-12) and applied to test "
           "(06-13..15). Prices in CNY (CPM fen / 1000 per impression). Single seed." + NL]
    for d in sorted(T.glob("p5_*")):
        # *_v1_uncalibrated_baseline: first design (raw pCTR as baseline), kept for the record
        if not d.is_dir() or "_v1_" in d.name:
            continue
        s = json.loads((d / "summary.json").read_text())
        ch = s["chosen_model"]
        e = s[f"ctr_{ch}"]["test"]
        out.append(NL + f"## Advertiser {s['advertiser']}" + NL)
        out.append(f"rows train/valid/test = {s['rows']['train']:,} / {s['rows']['valid']:,} / "
                   f"{s['rows']['test']:,}; clicks = {s['clicks']['train']:,} / "
                   f"{s['clicks']['valid']:,} / {s['clicks']['test']:,}. CTR model chosen on valid "
                   f"logloss: {ch} (test AUC {e['auc']:.4f}, calib {e['calib']:.3f}); "
                   f"LR test AUC {s['ctr_lr']['test']['auc']:.4f}, DeepFM test AUC "
                   f"{s['ctr_deepfm']['test']['auc']:.4f}." + NL)
        st = pd.read_csv(d / "strategies.csv")
        out.append(NL + "### Strategies" + NL)
        out.append(md(st.to_dict("records"), list(st.columns)))
        inj = pd.read_csv(d / "injection.csv")
        cols = ["budget", "injection", "calib_ratio", "auc", "linear_clicks", "linear_ecpc",
                "linear_exhausted_at", "paced_clicks", "paced_ecpc", "paced_exhausted_at"]
        out.append(NL + f"### Calibration error injection (segment = {s['injection_segment']})" + NL)
        out.append(md(inj[cols].to_dict("records"), cols))
        c = pd.read_csv(d / "censoring_ctr.csv")
        out.append(NL + "### Censoring: CTR model trained on won auctions only" + NL)
        out.append(f"Logging policy: bid ~ U[0, 2 x median price], win rate "
                   f"{s['censoring']['logging_win_rate']:.3f}; CTR among won "
                   f"{s['censoring']['ctr_won']:.5f} vs lost {s['censoring']['ctr_lost']:.5f}; "
                   f"mean price won {s['censoring']['mean_price_won']:.1f} vs all "
                   f"{s['censoring']['mean_price_all']:.1f}" + NL + NL)
        out.append(md(c.to_dict("records"), list(c.columns)))
        cdf = pd.read_csv(d / "censoring_price_cdf.csv")
        cdf = cdf[cdf.price.isin([25, 50, 75, 100, 150, 200, 250, 300])]
        out.append(NL + "### Win-rate curve P(market price < bid): full log vs wins-only vs "
                   "Kaplan-Meier" + NL)
        out.append(md(cdf.round(4).to_dict("records"), list(cdf.columns)))
    text = NL.join(out)
    (T / "p5_bidding.md").write_text(text)
    print(text)


def p6():
    import pandas as pd
    out = ["# Phase 6: freshness and serving" + NL]
    f = T / "p6_staleness.csv"
    if f.exists():
        st = pd.read_csv(f)
        # same eval day, different model age: delta vs the freshest model for that day
        fresh = st.loc[st.groupby("eval_day").staleness.idxmin()].set_index("eval_day")
        st["dAUC_vs_freshest"] = st.apply(lambda r: r.auc - fresh.loc[r.eval_day, "auc"], 1)
        st["dlogloss_vs_freshest"] = st.apply(lambda r: r.logloss - fresh.loc[r.eval_day, "logloss"], 1)
        out.append("## Staleness (DeepFM, 3-day training window, seed 0)" + NL)
        cols = ["train_window", "eval_day", "staleness", "auc", "logloss", "ece", "calib",
                "dAUC_vs_freshest", "dlogloss_vs_freshest"]
        out.append(md(st[cols].round(5).to_dict("records"), cols))
        agg = st.groupby("staleness")[["auc", "logloss", "calib", "dAUC_vs_freshest",
                                       "dlogloss_vs_freshest"]].mean().round(5).reset_index()
        out.append(NL + "Mean over eval days by staleness (eval days differ per row, so compare "
                   "the delta columns):" + NL)
        out.append(md(agg.to_dict("records"), list(agg.columns)))
    f = T / "p6_incremental.csv"
    if f.exists():
        inc = pd.read_csv(f)
        cols = ["new_day", "eval_day", "method", "train_rows", "train_seconds", "auc", "logloss",
                "ece", "calib"]
        out.append(NL + "## Warm-start vs retrain from scratch (DeepFM, seed 0, 1 epoch)" + NL)
        out.append(md(inc[cols].round(5).to_dict("records"), cols))
    for name in ("deepfm", "dcnv2", "lr"):
        f = T / f"p6_export_{name}.json"
        if f.exists():
            e = json.loads(f.read_text())
            rows = [{"format": k.replace("test_", ""), "test AUC": f"{v['auc']:.5f}",
                     "logloss": f"{v['logloss']:.5f}", "calib": f"{v['calib']:.4f}",
                     "max |p - keras|": f"{v['max_abs_diff_vs_keras']:.2e}"}
                    for k, v in e.items() if k.startswith("test_")]
            out.append(NL + f"## Export parity: {name} (SavedModel {e['bytes_saved_model'] / 1e6:.1f} MB, "
                       f"ONNX {e['bytes_onnx'] / 1e6:.1f} MB, ONNX int8 {e['bytes_onnx_int8'] / 1e6:.1f} MB)" + NL)
            out.append(md(rows, list(rows[0].keys())))
    f = T / "p6_latency_backends.csv"
    if f.exists():
        lb = pd.read_csv(f).round(3)
        cols = ["backend", "batch", "p50_ms", "p99_ms", "mean_ms", "rows_per_sec"]
        out.append(NL + "## CPU inference latency (single process, WSL2, 16 logical CPUs)" + NL)
        out.append(md(lb[cols].to_dict("records"), cols))
    f = T / "p6_loadtest.json"
    if f.exists():
        for tag, v in json.loads(f.read_text()).items():
            rows = []
            for r in v["levels"]:
                r = {k: (round(x, 2) if isinstance(x, float) else x) for k, x in r.items()}
                if r["errors"] > 0 or r["achieved_qps"] < 0.5 * r["target_qps"]:
                    # saturated: requests queue until client timeout, percentiles meaningless
                    for k in ("p50_ms", "p90_ms", "p99_ms"):
                        r[k] = "saturated"
                rows.append(r)
            out.append(NL + f"## Load test {tag} ({v['seconds_per_level']}s per level, "
                       f"{v['client']}, 127.0.0.1)" + NL)
            out.append(md(rows, list(rows[0].keys())))
    f = T / "p6_cost_curve.csv"
    if f.exists():
        cv = pd.read_csv(f).round(4)
        cols = ["tag", "model", "dim", "n_cross", "buckets", "train_frac", "n_params", "onnx_mb",
                "test_auc", "p50_ms_b1", "p99_ms_b1", "p50_ms_b256", "p99_ms_b256"]
        out.append(NL + "## Cost vs AUC (ONNX Runtime CPU latency; AUC from each run's test "
                   "result; train_frac 0.5 rows are ablation runs)" + NL)
        out.append(md(cv[cols].to_dict("records"), cols))
    text = NL.join(out)
    (T / "p6_freshness_serving.md").write_text(text)
    print(text)


if __name__ == "__main__":
    for w in sys.argv[1:] or ["p1"]:
        globals()[w]()

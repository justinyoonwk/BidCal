"""Figures for README (generated from results/tables). Usage: python scripts/make_figures.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
F = ROOT / "results" / "figures"
F.mkdir(parents=True, exist_ok=True)
ADVS = [1458, 3386, 3358]


def injection_curves():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=False)
    for ax, a in zip(axes, ADVS):
        d = T / f"p5_{a}"
        if not (d / "injection.csv").exists():
            continue
        inj = pd.read_csv(d / "injection.csv")
        inj = inj[inj.budget == "1/8"]
        s = json.loads((d / "summary.json").read_text())
        g = inj[inj.injection.str.startswith("global") | (inj.injection == "calibrated (none)")].copy()
        g["mult"] = g.injection.map(lambda x: 1.0 if "none" in x else float(x.split("x")[1]))
        g = g.sort_values("mult")
        ax.plot(g.mult, g.linear_clicks, "o-", label="linear (static)")
        ax.plot(g.mult, g.paced_clicks, "s-", label="linear + pacing")
        orc = s.get("oracle_linear", {}).get("1/8")
        if orc:
            ax.axhline(orc["clicks"], color="gray", ls="--", lw=1, label="hindsight-best static base")
        ax.set_xscale("log", base=2)
        ax.set_xticks([0.25, 0.5, 1, 2, 4])
        ax.set_xticklabels(["x0.25", "x0.5", "x1", "x2", "x4"])
        ax.set_title(f"advertiser {a}, budget 1/8 (test calib before injection "
                     f"{s['bid_pctr_test']['calib']:.2f})", fontsize=9)
        ax.set_xlabel("global pCTR multiplier injected")
        ax.set_ylabel("clicks on test days")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(F / "p5_injection_clicks.png", dpi=130)


def censoring_cdf():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, a in zip(axes, ADVS):
        f = T / f"p5_{a}" / "censoring_price_cdf.csv"
        if not f.exists():
            continue
        c = pd.read_csv(f)
        ax.plot(c.price, c.truth_full_log, "k-", label="full log (reference)")
        ax.plot(c.price, c.naive_wins_only, "r--", label="wins only (naive)")
        ax.plot(c.price, c.kaplan_meier, "b:", lw=2, label="Kaplan-Meier (censored)")
        ax.set_title(f"advertiser {a}: P(market price < bid)", fontsize=9)
        ax.set_xlabel("bid (CPM, fen)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(F / "p5_censoring_price_cdf.png", dpi=130)


def staleness():
    f = T / "p6_staleness.csv"
    if not f.exists():
        return
    st = pd.read_csv(f)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for d, g in st.groupby("eval_day"):
        g = g.sort_values("staleness")
        ax.plot(g.staleness, g.auc - g.auc.iloc[0], "o-", label=f"eval day {d}")
    ax.set_xlabel("model age (days since end of 3-day training window)")
    ax.set_ylabel("AUC minus freshest model's AUC (same eval day)")
    ax.set_xticks([1, 2, 3, 4])
    ax.legend(fontsize=8)
    ax.set_title("Staleness (DeepFM, seed 0)", fontsize=9)
    fig.tight_layout()
    fig.savefig(F / "p6_staleness.png", dpi=130)


def cost_curve():
    f = T / "p6_cost_curve.csv"
    if not f.exists():
        return
    cv = pd.read_csv(f)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, x, lab in ((axes[0], "p50_ms_b256", "p50 latency, batch 256 (ms, ONNX Runtime CPU)"),
                       (axes[1], "n_params", "parameters")):
        for (m, frac), g in cv.groupby(["model", "train_frac"]):
            ax.scatter(g[x], g.test_auc, label=f"{m} (train frac {frac})")
            for _, r in g.iterrows():
                ax.annotate(r.tag.replace("p2_", "").replace("abl_", ""), (r[x], r.test_auc),
                            fontsize=6)
        ax.set_xlabel(lab)
        ax.set_ylabel("test AUC")
        if x == "n_params":
            ax.set_xscale("log")
    axes[0].legend(fontsize=7)
    fig.suptitle("Cost vs AUC (Criteo test day)", fontsize=10)
    fig.tight_layout()
    fig.savefig(F / "p6_cost_curve.png", dpi=130)


if __name__ == "__main__":
    injection_curves()
    censoring_cdf()
    staleness()
    cost_curve()
    print(sorted(p.name for p in F.glob("*.png")))

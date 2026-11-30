"""Phase 5 experiments on iPinYou season 2 (simulation, not a live system).

  python -m bidcal.bidding.experiments --advertiser 1458 --tag p5_1458

1. CTR model (hashed LR and DeepFM, early stopping on the valid day) -> pCTR for valid/test.
2. Strategies tuned on the valid day, evaluated on the test days at budget ratios of the
   test period's total logged cost: constant, linear (bid = base * pCTR / avgCTR),
   linear + budget pacing.
3. Calibration error injection on test with the tuned parameters fixed: global scaling and
   segment-wise bias -> clicks, eCPC, spend, time of budget exhaustion.
4. Censoring: a randomized logging policy only observes auctions it wins. Compare (a) market
   price distribution estimated naively from wins vs Kaplan-Meier with censoring vs the full
   log, (b) a CTR model trained on won impressions vs on all impressions.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from bidcal import paths
from bidcal.bidding import auction as A
from bidcal.bidding import data as BD
from bidcal.metrics import core as M
from bidcal.train.ctr_train import Trainer, parse

BUDGET_RATIOS = [1 / 2, 1 / 4, 1 / 8, 1 / 16]


def train_ctr(train, valid, model="lr", seed=0, max_epochs=6, idx=None, lr=None):
    import tensorflow as tf
    args = parse(["--model", model, "--tag", "x", "--batch", "1024",
                  "--lr", str(lr or (2e-3 if model == "lr" else 1e-3))])
    args.seed = seed
    tr = Trainer(args, BD.field_dims(), 0)
    idx = np.arange(len(train)) if idx is None else idx
    best = (np.inf, None, 0)
    for ep in range(max_epochs):
        tr.fit(train, idx, epochs=1, log_every=10 ** 9, epoch_offset=ep)
        ll = M.logloss(valid.y, tr.predict(valid))
        if ll < best[0]:
            best = (ll, tr.model.get_weights(), ep + 1)
        elif ep - best[2] >= 1:
            break
    tr.model.set_weights(best[1])
    return tr, {"valid_logloss": best[0], "epochs": best[2]}


def hourly_share(train_df, test_df):
    """Planned cumulative spend share per test slot from the training hour-of-day profile."""
    prof = train_df.groupby("hour").size()
    prof = prof / prof.sum()
    slots = test_df["day"].astype(np.int64) * 100 + test_df["hour"].astype(np.int64)
    uniq = np.unique(slots.values)
    w = np.array([prof.get(u % 100, 0.0) for u in uniq])
    return slots.values, np.cumsum(w) / w.sum()


def strategy_table(p_valid, p_test, valid, test, train_df, avg_ctr, budget_ratios):
    rows = []
    slot, share = hourly_share(train_df, test)
    tprice, tclick = test.payprice.values.astype(float), test.click.values
    vprice, vclick = valid.payprice.values.astype(float), valid.click.values
    tuned = {}
    for r in budget_ratios:
        vb, tb = r * vprice.sum() / 1000, r * tprice.sum() / 1000
        c, _ = A.tune(range(2, 400, 2), lambda c: np.full(len(vprice), c, float), vprice, vclick, vb)
        base, _ = A.tune(range(2, 800, 4), lambda b: b * p_valid / avg_ctr, vprice, vclick, vb)
        tuned[r] = {"const": c, "linear_base": base}
        res = {"const": A.replay(np.full(len(tprice), c, float), tprice, tclick, tb),
               "linear": A.replay(base * p_test / avg_ctr, tprice, tclick, tb),
               "linear+pacing": A.replay_paced(base * p_test / avg_ctr, tprice, tclick, slot, tb,
                                               share)}
        for k, v in res.items():
            rows.append({"budget": f"1/{int(round(1 / r))}", "strategy": k, **v.as_dict()})
    return pd.DataFrame(rows), tuned, (slot, share)


def injection_table(p_test, test, seg_mask, avg_ctr, base, budget, slot, share):
    tprice, tclick = test.payprice.values.astype(float), test.click.values
    cases = {"calibrated (none)": p_test}
    for s in (0.25, 0.5, 0.67, 0.8, 1.25, 1.5, 2.0, 4.0):
        cases[f"global x{s}"] = np.clip(p_test * s, 0, 1)
    for hi, lo in ((1.5, 1 / 1.5), (2.0, 0.5)):
        f = np.where(seg_mask, hi, lo)
        cases[f"segment x{hi:g}/x{lo:.2f}"] = np.clip(p_test * f, 0, 1)
    rows = []
    for name, p in cases.items():
        r1 = A.replay(base * p / avg_ctr, tprice, tclick, budget)
        r2 = A.replay_paced(base * p / avg_ctr, tprice, tclick, slot, budget, share)
        rows.append({"injection": name, "calib_ratio": round(M.calib_ratio(test.click.values, p), 3),
                     "auc": round(M.auc(test.click.values.astype(float), p), 4),
                     **{f"linear_{k}": v for k, v in r1.as_dict().items()},
                     **{f"paced_{k}": v for k, v in r2.as_dict().items()}})
    return pd.DataFrame(rows)


def kaplan_meier(price_obs, censored_at, won, grid):
    """Survival S(x) = P(market price > x) with right censoring.

    For won auctions we observe the market price exactly (event at price). For lost auctions
    we only know price >= our bid (censored at bid). Returns P(price < x) = 1 - S(x) on grid.
    """
    t = np.where(won, price_obs, censored_at).astype(float)
    order = np.argsort(t, kind="stable")
    t, e = t[order], won[order]
    uniq, start = np.unique(t, return_index=True)
    counts_event = np.add.reduceat(e.astype(float), start)
    n_at_risk = len(t) - start
    s = np.cumprod(1.0 - counts_event / n_at_risk)
    idx = np.searchsorted(uniq, grid, side="left") - 1  # S just before x
    surv = np.where(idx >= 0, s[np.clip(idx, 0, None)], 1.0)
    return 1.0 - surv


def censoring_experiment(train_df, valid_df, test_df, train, valid, test, seed=0):
    rng = np.random.default_rng(seed)
    price = train_df.payprice.values.astype(float)
    # randomized logging policy: bid ~ U[0, 2 * median price]
    log_bid = rng.uniform(0, 2 * np.median(price), size=len(price))
    won = log_bid > price
    grid = np.arange(0, 301, 5)
    truth = np.array([(price < x).mean() for x in grid])
    obs = price[won]
    naive = np.array([(obs < x).mean() for x in grid])
    km = kaplan_meier(price, log_bid, won, grid)
    curves = pd.DataFrame({"price": grid, "truth_full_log": truth, "naive_wins_only": naive,
                           "kaplan_meier": km})
    # CTR model trained on won impressions only vs all
    m_all, _ = train_ctr(train, valid, "lr", seed=seed)
    p_all = m_all.predict(test)
    idx_won = np.nonzero(won)[0]
    m_won, _ = train_ctr(train, valid, "lr", seed=seed, idx=idx_won)
    p_won = m_won.predict(test)
    y = test.y.astype(float)
    tp = test_df.payprice.values
    buckets = pd.qcut(tp, 4, labels=["q1 cheap", "q2", "q3", "q4 expensive"])
    rows = []
    for name, p in (("all impressions", p_all), ("won impressions only", p_won)):
        e = M.evaluate(y, p)
        row = {"train_set": name, "train_rows": int(len(train) if name.startswith("all") else len(idx_won)),
               "train_ctr": float(train.y.mean() if name.startswith("all") else train.y[idx_won].mean()),
               "test_auc": round(e["auc"], 4), "test_logloss": round(e["logloss"], 5),
               "test_calib": round(e["calib"], 3)}
        for b in buckets.categories:
            m = np.asarray(buckets == b)
            row[f"calib_{b}"] = round(M.calib_ratio(y[m], p[m]), 3)
        rows.append(row)
    info = {"logging_win_rate": float(won.mean()),
            "ctr_won": float(train_df.click.values[won].mean()),
            "ctr_lost": float(train_df.click.values[~won].mean()),
            "mean_price_won": float(price[won].mean()), "mean_price_all": float(price.mean())}
    return curves, pd.DataFrame(rows), info, (p_all, p_won)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--advertiser", type=int, default=1458)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tag = args.tag or f"p5_{args.advertiser}"
    out = paths.TABLES / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train_df, valid_df, test_df = BD.load(args.advertiser)
    train, valid, test = BD.featurize(train_df), BD.featurize(valid_df), BD.featurize(test_df)
    summary = {"advertiser": args.advertiser, "seed": args.seed,
               "rows": {"train": len(train), "valid": len(valid), "test": len(test)},
               "clicks": {"train": int(train.y.sum()), "valid": int(valid.y.sum()),
                          "test": int(test.y.sum())}}
    print(json.dumps(summary), flush=True)

    models = {}
    cache = paths.DATA / "preds" / tag
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("lr", "deepfm"):
        if (cache / f"{name}_info.json").exists():  # reuse predictions of an earlier run
            pv, pt = np.load(cache / f"{name}_valid.npy"), np.load(cache / f"{name}_test.npy")
            info = json.loads((cache / f"{name}_info.json").read_text())
        else:
            tr, info = train_ctr(train, valid, name, seed=args.seed)
            pv, pt = tr.predict(valid), tr.predict(test)
            np.save(cache / f"{name}_valid.npy", pv)
            np.save(cache / f"{name}_test.npy", pt)
            (cache / f"{name}_info.json").write_text(json.dumps(info, default=float))
        models[name] = (pv, pt, info)
        summary[f"ctr_{name}"] = {"train_info": info,
                                  "valid": M.evaluate(valid.y, pv), "test": M.evaluate(test.y, pt)}
        print(name, json.dumps(summary[f"ctr_{name}"]["test"]), flush=True)
    chosen = min(models, key=lambda k: models[k][2]["valid_logloss"])
    summary["chosen_model"] = chosen
    # Bidding uses Platt-calibrated pCTR (fitted on the valid day) so that the reference point
    # of the error-injection experiment is a calibrated model, not the raw network output.
    from bidcal.calibration.methods import Platt
    platt = Platt().fit(models[chosen][0], valid.y)
    p_valid, p_test = platt(models[chosen][0]), platt(models[chosen][1])
    summary["bid_pctr_test"] = M.evaluate(test.y, p_test)
    summary["bid_pctr_valid"] = M.evaluate(valid.y, p_valid)
    avg_ctr = float(train.y.mean())

    strat, tuned, (slot, share) = strategy_table(p_valid, p_test, valid_df, test_df, train_df,
                                                 avg_ctr, BUDGET_RATIOS)
    strat.to_csv(out / "strategies.csv", index=False)
    summary["tuned"] = {str(k): v for k, v in tuned.items()}
    print(strat.to_string(), flush=True)

    # segment for biased injection: the ad exchange with most traffic vs the rest
    top_ex = test_df.adexchange.value_counts().idxmax()
    seg = (test_df.adexchange.values == top_ex)
    summary["injection_segment"] = f"adexchange == {top_ex} ({seg.mean():.2%} of test)"
    inj_tables = []
    for r in (1 / 4, 1 / 8):
        tb = r * test_df.payprice.values.sum() / 1000
        t = injection_table(p_test, test_df, seg, avg_ctr, tuned[r]["linear_base"], tb, slot, share)
        t.insert(0, "budget", f"1/{int(round(1 / r))}")
        # hindsight reference: best static linear base on the test period itself (not usable live)
        ob, orr = A.tune(range(2, 800, 4), lambda b: b * p_test / avg_ctr,
                         test_df.payprice.values.astype(float), test_df.click.values, tb)
        summary.setdefault("oracle_linear", {})[f"1/{int(round(1 / r))}"] = {
            "base": ob, "valid_tuned_base": tuned[r]["linear_base"], **orr.as_dict()}
        inj_tables.append(t)
    inj = pd.concat(inj_tables)
    inj.to_csv(out / "injection.csv", index=False)
    print(inj.to_string(), flush=True)

    curves, cens, cinfo, _ = censoring_experiment(train_df, valid_df, test_df, train, valid, test,
                                                  args.seed)
    curves.to_csv(out / "censoring_price_cdf.csv", index=False)
    cens.to_csv(out / "censoring_ctr.csv", index=False)
    summary["censoring"] = cinfo
    print(cens.to_string(), json.dumps(cinfo), flush=True)
    summary["seconds"] = round(time.time() - t0, 1)
    summary["date"] = time.strftime("%Y-%m-%d %H:%M")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))


if __name__ == "__main__":
    main()

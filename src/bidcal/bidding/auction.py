"""Offline second-price auction replay on logged iPinYou impressions.

Simplifying assumptions (stated in README limitations):
  * The logged paying price is the market price (highest competing bid). We win when our
    bid > market price and then pay the market price (second-price).
  * Only impressions that iPinYou actually won with its fixed high bid are in the log, so
    auctions where the market price exceeded that bid are missing (left out of the replay).
  * Our bidding does not change competitors' behaviour or the click outcome.
Prices are CPM in RMB fen; per-impression cost = payprice / 1000.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Result:
    clicks: int
    spend: float
    wins: int
    n: int
    exhausted_at: float   # fraction of the period elapsed when budget ran out (1.0 = never)

    @property
    def ecpc(self):
        return self.spend / self.clicks if self.clicks else float("inf")

    @property
    def win_rate(self):
        return self.wins / self.n

    def as_dict(self):
        return {"clicks": self.clicks, "spend": round(self.spend, 2), "wins": self.wins,
                "win_rate": round(self.win_rate, 4), "ecpc": round(self.ecpc, 3),
                "exhausted_at": round(self.exhausted_at, 4)}


def replay(bids, price, click, budget, slot=None) -> Result:
    """Static bids (no feedback). Stops at the impression where spend would exceed budget."""
    win = bids > price
    cost = np.where(win, price / 1000.0, 0.0)
    cum = np.cumsum(cost)
    stop = np.searchsorted(cum, budget, side="right")  # first index whose cum > budget
    k = min(stop, len(bids))
    return Result(int(click[:k][win[:k]].sum()), float(cum[k - 1]) if k else 0.0,
                  int(win[:k].sum()), len(bids), k / len(bids) if k < len(bids) else 1.0)


def replay_paced(base_bids, price, click, slot, budget, target_share, gain=0.5,
                 lam_bounds=(0.05, 20.0)):
    """Linear bidding with multiplicative budget pacing.

    bids in slot t = lam_t * base_bids. After each slot, lam is updated toward spending the
    planned amount: lam *= (planned_cum / actual_cum)^gain, where planned_cum follows
    `target_share` (cumulative traffic share per slot, forecast from training days).
    """
    lam, spent, clicks, wins, lams = 1.0, 0.0, 0, 0, []
    n = len(price)
    slots = np.unique(slot)
    exhausted_at = 1.0
    for i, s in enumerate(slots):
        m = np.nonzero(slot == s)[0]
        b = lam * base_bids[m]
        win = b > price[m]
        cost = np.where(win, price[m] / 1000.0, 0.0)
        cum = spent + np.cumsum(cost)
        stop = np.searchsorted(cum, budget, side="right")
        k = min(stop, len(m))
        clicks += int(click[m][:k][win[:k]].sum())
        wins += int(win[:k].sum())
        spent = float(cum[k - 1]) if k else spent
        lams.append(lam)
        if k < len(m):
            exhausted_at = (m[0] + k) / n
            break
        planned = budget * target_share[i]
        if spent > 0:
            lam *= float(np.clip((planned / spent) ** gain, 0.5, 2.0))
        else:
            lam *= 2.0
        lam = float(np.clip(lam, *lam_bounds))
    r = Result(clicks, spent, wins, n, exhausted_at)
    r.lams = lams
    return r


def tune(param_grid, make_bids, price, click, budget):
    """Pick the parameter that maximises clicks on the tuning (validation) data."""
    best = None
    for p in param_grid:
        r = replay(make_bids(p), price, click, budget)
        key = (r.clicks, -r.spend)
        if best is None or key > best[0]:
            best = (key, p, r)
    return best[1], best[2]

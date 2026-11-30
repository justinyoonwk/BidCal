"""iPinYou season 2 logs -> parquet (impressions joined with clicks/conversions).

train: training2nd/imp.2013060[6-9], 0610-0612 (+ clk/conv joined on BidID)
test : testing2nd/leaderboard.test.data.20130613_15 (clicks/conv given as last two columns)
Prices are CPM in RMB fen (bidprice = iPinYou's fixed high bid, payprice = second price).
"""
import bz2
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/raw/ipinyou/ipinyou.contest.dataset"
OUT = ROOT / "data/ipinyou"
COLS = ["bidid", "timestamp", "logtype", "ipinyouid", "useragent", "ip", "region", "city",
        "adexchange", "domain", "url", "urlid", "slotid", "slotwidth", "slotheight",
        "slotvisibility", "slotformat", "slotprice", "creative", "bidprice", "payprice",
        "keypage", "advertiser", "usertag"]
INT_COLS = {"region", "city", "adexchange", "slotwidth", "slotheight", "slotprice",
            "bidprice", "payprice", "advertiser"}


def ua_coarse(ua):
    u = ua.lower()
    os_ = next((k for k in ("windows", "mac", "linux", "android", "iphone", "ipad") if k in u),
               "other")
    br = next((k for k in ("chrome", "firefox", "safari", "msie", "opera", "maxthon",
                           "theworld", "360") if k in u), "other")
    return f"{os_}_{br}"


def read_ids(pattern):
    ids = set()
    for f in glob.glob(str(SRC / pattern)):
        with bz2.open(f, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                ids.add(line.split("\t", 1)[0])
    return ids


def parse_file(args):
    path, is_test, clicks, convs = args
    rows = {c: [] for c in COLS if c not in ("logtype", "ipinyouid", "useragent")}
    rows.update({"ua": [], "click": [], "conv": [], "day": [], "hour": [], "weekday": []})
    with bz2.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            rec = dict(zip(COLS, p[:24]))
            for c in rows:
                if c in rec:
                    v = rec[c]
                    if c in INT_COLS:
                        v = int(v) if v not in ("", "null") else -1
                    rows[c].append(v)
            ts = rec["timestamp"]
            rows["ua"].append(ua_coarse(rec["useragent"]))
            rows["day"].append(int(ts[:8]))
            rows["hour"].append(int(ts[8:10]))
            import datetime
            rows["weekday"].append(datetime.date(int(ts[:4]), int(ts[4:6]), int(ts[6:8])).weekday())
            if is_test:
                rows["click"].append(min(int(p[24]), 1))
                rows["conv"].append(int(p[25]))
            else:
                rows["click"].append(1 if rec["bidid"] in clicks else 0)
                rows["conv"].append(1 if rec["bidid"] in convs else 0)
    return pa.table(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    clicks = read_ids("training2nd/clk.*.bz2")
    convs = read_ids("training2nd/conv.*.bz2")
    print("clicks", len(clicks), "convs", len(convs), round(time.time() - t0), "s", flush=True)
    train_files = sorted(glob.glob(str(SRC / "training2nd/imp.*.bz2")))
    test_files = sorted(glob.glob(str(SRC / "testing2nd/*.bz2")))
    jobs = [(f, False, clicks, convs) for f in train_files] + [(f, True, None, None)
                                                              for f in test_files]
    with ProcessPoolExecutor(max_workers=4) as ex:
        tables = list(ex.map(parse_file, jobs))
    train = pa.concat_tables(tables[:len(train_files)])
    test = pa.concat_tables(tables[len(train_files):])
    pq.write_table(train, OUT / "season2_train.parquet", compression="zstd")
    pq.write_table(test, OUT / "season2_test.parquet", compression="zstd")
    stats = {}
    for name, t in (("train", train), ("test", test)):
        df = t.select(["advertiser", "click", "conv", "payprice", "bidprice", "day"]).to_pandas()
        g = df.groupby("advertiser").agg(imps=("click", "size"), clicks=("click", "sum"),
                                         convs=("conv", "sum"), mean_pay=("payprice", "mean"),
                                         mean_bid=("bidprice", "mean"),
                                         days=("day", lambda s: sorted(set(s))))
        g["ctr"] = g["clicks"] / g["imps"]
        stats[name] = json.loads(g.to_json(orient="index"))
        print(name, len(df), "\n", g.drop(columns="days"), flush=True)
    stats["seconds"] = round(time.time() - t0, 1)
    (ROOT / "results/tables/ipinyou_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    sys.exit(main())

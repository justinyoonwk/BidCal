"""Download a chronological sample of Criteo 1TB Click Logs from the official HF repo.

Source: https://huggingface.co/datasets/criteo/CriteoClickLogs (CC-BY-NC-SA-4.0, not gated).
Each day is stored as ~250 snappy parquet parts. We take N evenly spaced parts per day for
7 consecutive days, which keeps the day boundary exact (needed for time-ordered splits and
the freshness experiment) while matching the Kaggle DAC scale (~45M rows).

stdlib only, so it can run before the ML environment exists.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

REPO = "criteo/CriteoClickLogs"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/data/day={{day}}"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main/{{path}}"
DAYS = ["2015-02-15", "2015-02-16", "2015-02-17", "2015-02-18",
        "2015-02-19", "2015-02-20", "2015-02-21"]


def list_parts(day):
    with urllib.request.urlopen(API.format(day=day), timeout=60) as r:
        items = json.load(r)
    return sorted([(x["path"], x["size"]) for x in items if x["path"].endswith(".parquet")])


def fetch(url, dst, size, retries=4):
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return 0.0
    for attempt in range(retries):
        try:
            t0 = time.time()
            tmp = dst + ".part"
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    buf = r.read(1 << 20)
                    if not buf:
                        break
                    f.write(buf)
            if os.path.getsize(tmp) != size:
                raise IOError(f"size mismatch {os.path.getsize(tmp)} != {size}")
            os.replace(tmp, dst)
            return time.time() - t0
        except Exception as e:  # noqa: BLE001
            print(f"  retry {attempt + 1}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed: {url}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/criteo")
    ap.add_argument("--parts-per-day", type=int, default=8)
    args = ap.parse_args()
    manifest = {"source": REPO, "days": {}, "parts_per_day": args.parts_per_day}
    total = 0
    for d_idx, day in enumerate(DAYS):
        parts = list_parts(day)
        step = len(parts) / args.parts_per_day
        chosen = [parts[int(i * step)] for i in range(args.parts_per_day)]
        out_dir = os.path.join(args.out, f"day={d_idx}")
        os.makedirs(out_dir, exist_ok=True)
        manifest["days"][day] = {"day_index": d_idx, "n_parts_available": len(parts),
                                 "chosen": [p for p, _ in chosen]}
        for path, size in chosen:
            dst = os.path.join(out_dir, os.path.basename(path))
            dt = fetch(RESOLVE.format(path=path), dst, size)
            total += size
            print(f"{day} {os.path.basename(path)} {size / 1e6:.1f}MB {dt:.1f}s "
                  f"total={total / 1e9:.2f}GB", flush=True)
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    sys.exit(main())

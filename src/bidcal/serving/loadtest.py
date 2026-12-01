"""Open-loop load test of the serving API: Poisson arrivals at fixed QPS, latency per level.

  CUDA_VISIBLE_DEVICES=-1 python -m bidcal.serving.loadtest --workers 1 --qps 50,100,200,400,800
Client and server share the same machine (WSL2, 16 logical CPUs); the client is a single
asyncio process, so the highest levels may be limited by the client itself (achieved QPS is
reported next to the target). Uses 127.0.0.1 (not localhost) to avoid name-resolution delay.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
import time

import httpx
import numpy as np

from bidcal import paths
from bidcal.serving.latency import raw_rows

URL = "http://127.0.0.1:8008"


def clean(r):
    return {k: (None if isinstance(v, float) and v != v else v) for k, v in r.items()
            if k[0] in "IC" or k == "label"}


async def level(client, rows, qps, seconds, timeout, batch):
    rng = np.random.default_rng(qps)
    n = int(qps * seconds)
    gaps = rng.exponential(1.0 / qps, n)
    lat, errors = [], 0
    tasks = []
    t_start = time.perf_counter()

    async def one(i):
        nonlocal errors
        body = {"rows": [rows[(i * batch + j) % len(rows)] for j in range(batch)]}
        t0 = time.perf_counter()
        try:
            r = await client.post(URL + "/predict", json=body, timeout=timeout)
            r.raise_for_status()
            lat.append(time.perf_counter() - t0)
        except Exception:  # noqa: BLE001
            errors += 1

    t_next = t_start
    for i in range(n):
        t_next += gaps[i]
        delay = t_next - time.perf_counter()
        if delay > 0:
            await asyncio.sleep(delay)
        tasks.append(asyncio.create_task(one(i)))
    await asyncio.gather(*tasks)
    wall = time.perf_counter() - t_start
    a = np.array(lat) * 1e3 if lat else np.array([np.nan])
    return {"target_qps": qps, "batch": batch, "sent": n, "ok": len(lat), "errors": errors,
            "achieved_qps": len(lat) / wall, "p50_ms": float(np.percentile(a, 50)),
            "p90_ms": float(np.percentile(a, 90)), "p99_ms": float(np.percentile(a, 99))}


def save(tag, res, seconds):
    out = paths.TABLES / "p6_loadtest.json"
    log = json.loads(out.read_text()) if out.exists() else {}
    log[tag] = {"levels": res, "seconds_per_level": seconds,
                "date": time.strftime("%Y-%m-%d %H:%M"), "client": "single asyncio process"}
    out.write_text(json.dumps(log, indent=1))


async def run(levels, seconds, timeout, batch, tag):
    rows = [clean(r) for r in raw_rows(5000)]
    limits = httpx.Limits(max_connections=512, max_keepalive_connections=512)
    async with httpx.AsyncClient(limits=limits) as client:
        for _ in range(200):  # warm-up
            await client.post(URL + "/predict", json={"rows": rows[:batch]})
        out = []
        for q in levels:
            r = await level(client, rows, q, seconds, timeout, batch)
            print(r, flush=True)
            out.append(r)
            save(tag, out, seconds)  # after every level, so a hung high-load level loses nothing
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--qps", default="50,100,200,400,800,1600")
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--onnx", default="model.onnx")
    ap.add_argument("--nodelay", action="store_true",
                    help="server sets TCP_NODELAY (see bidcal.serving.nodelay)")
    args = ap.parse_args()
    tag = (f"w{args.workers}_b{args.batch}_{args.onnx.replace('.onnx', '')}"
           + ("_nodelay" if args.nodelay else ""))
    env = dict(os.environ, BIDCAL_ONNX=args.onnx, CUDA_VISIBLE_DEVICES="-1")
    srv = subprocess.Popen([sys.executable, "-m", "bidcal.serving.run_server", "--workers",
                            str(args.workers)] + (["--nodelay"] if args.nodelay else []), env=env)
    try:
        for _ in range(120):
            try:
                if httpx.get(URL + "/health", timeout=1).status_code == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(1)
        asyncio.run(run([int(q) for q in args.qps.split(",")], args.seconds,
                        args.timeout, args.batch, tag))
    finally:
        srv.terminate()
        srv.wait(30)


if __name__ == "__main__":
    main()

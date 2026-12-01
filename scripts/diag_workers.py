"""Diagnose the ~44ms latency floor seen with `uvicorn --workers 4` (vs ~2ms with 1 worker).

Sequential requests (no concurrency) against a server started with N workers, timing
(a) the full request, with two client settings: a fresh connection per request, and a
keep-alive connection. Prints p50 per setting. CPU only.
"""
import json
import os
import subprocess
import sys
import time

import httpx
import numpy as np

from bidcal.serving.latency import raw_rows
from bidcal import paths
from bidcal.serving.loadtest import URL, clean


def serve(workers):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "bidcal.serving.app:app", "--host",
                          "127.0.0.1", "--port", "8008", "--workers", str(workers),
                          "--log-level", "warning"], env=env)
    for _ in range(120):
        try:
            if httpx.get(URL + "/health", timeout=1).status_code == 200:
                return p
        except Exception:  # noqa: BLE001
            time.sleep(1)
    raise RuntimeError("server did not start")


def main():
    rows = [clean(r) for r in raw_rows(300)]
    out = {}
    for w in (1, 2, 4):
        p = serve(w)
        try:
            with httpx.Client() as c:  # keep-alive
                lat = []
                for i in range(300):
                    t0 = time.perf_counter()
                    c.post(URL + "/predict", json={"rows": [rows[i]]})
                    lat.append(time.perf_counter() - t0)
            ka = np.percentile(np.array(lat[50:]) * 1e3, 50)
            lat = []
            for i in range(150):
                t0 = time.perf_counter()
                httpx.post(URL + "/predict", json={"rows": [rows[i]]})
                lat.append(time.perf_counter() - t0)
            fresh = np.percentile(np.array(lat[20:]) * 1e3, 50)
            out[w] = (ka, fresh)
            print(f"workers={w}: keep-alive p50 {ka:.2f} ms, new connection p50 {fresh:.2f} ms",
                  flush=True)
        finally:
            p.terminate()
            p.wait(30)
            time.sleep(2)
    (paths.TABLES / "p6_worker_diag.json").write_text(json.dumps(
        {"date": time.strftime("%Y-%m-%d %H:%M"), "sequential_single_row_p50_ms": {
            f"workers{w}": {"keep_alive": round(a, 3), "new_connection": round(b, 3)}
            for w, (a, b) in out.items()}}, indent=1))


if __name__ == "__main__":
    main()

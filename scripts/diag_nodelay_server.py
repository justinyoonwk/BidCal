"""Check the server-side TCP_NODELAY fix (bidcal.serving.nodelay) and the socket proto seen by workers."""
import json
import os
import subprocess
import sys
import time

import httpx
import numpy as np

from bidcal import paths
from bidcal.serving.latency import raw_rows
from bidcal.serving.loadtest import URL, clean


def serve(workers, extra):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    p = subprocess.Popen([sys.executable, "-m", "bidcal.serving.run_server",
                          "--workers", str(workers), *extra], env=env)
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
    for w in (1, 4):
        for name, extra in (("default", []), ("server_nodelay", ["--nodelay"])):
            p = serve(w, extra)
            try:
                with httpx.Client() as c:
                    lat = []
                    for i in range(300):
                        t0 = time.perf_counter()
                        c.post(URL + "/predict", json={"rows": [rows[i]]})
                        lat.append(time.perf_counter() - t0)
                v = round(float(np.percentile(np.array(lat[50:]) * 1e3, 50)), 3)
                out[f"workers{w}_{name}"] = v
                print(w, name, v, flush=True)
            finally:
                p.terminate()
                p.wait(30)
                time.sleep(2)
    (paths.TABLES / "p6_worker_diag_nodelay.json").write_text(json.dumps(
        {"date": time.strftime("%Y-%m-%d %H:%M"),
         "note": "sequential keep-alive single-row p50 ms; client TCP_NODELAY alone did not change it "
                 "(workers4 44.0 ms with and without)",
         "keep_alive_p50_ms": out}, indent=1))


if __name__ == "__main__":
    main()

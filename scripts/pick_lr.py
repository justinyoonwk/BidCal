"""Print the learning rate whose run has the lower VALID logloss (seed 0). Test is never read.
Usage: python scripts/pick_lr.py <tagA> <tagB> <lrA> <lrB>"""
import json
import sys
from pathlib import Path

runs = Path(__file__).resolve().parents[1] / "results" / "runs"
a, b, la, lb = sys.argv[1:5]
ll = {}
for tag, lr in ((a, la), (b, lb)):
    try:
        ll[lr] = json.loads((runs / tag / "seed0.json").read_text())["eval"]["valid"]["logloss"]
    except FileNotFoundError:
        ll[lr] = float("inf")
print(min(ll, key=ll.get))

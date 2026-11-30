"""Build markdown result tables from the JSON/CSV outputs. All README numbers come from here.
Usage: python scripts/make_tables.py  -> results/tables/*.md"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
T = ROOT / "results" / "tables"
RUNS = ROOT / "results" / "runs"


def md(rows, cols):
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out) + "\n"


def p1():
    p = json.loads((T / "pipeline_criteo.json").read_text())
    rows = [{"stage": k, "rows": f"{v['rows']:,}", "seconds": v["seconds"],
             "rows/s": f"{v['rows_per_sec']:,.0f}"} for k, v in p.items() if k != "env"]
    sk = json.loads((T / "skew_check.json").read_text())
    rows.append({"stage": "beam (DirectRunner, skew sample)", "rows": f"{sk['beam_rows']:,}",
                 "seconds": sk["beam_seconds"], "rows/s": f"{sk['beam_rows_per_sec']:,.0f}"})
    s = "## Phase 1 pipeline (local Spark local[12], WSL2, data on /mnt/c)\n\n"
    s += md(rows, ["stage", "rows", "seconds", "rows/s"])
    s += (f"\nSkew check (Spark vs Beam, {sk['sample']}): joined {sk['joined']:,} rows, "
          f"id mismatches {sk['id_mismatch_total']}, label mismatches {sk['label_mismatch']}, "
          f"max |dense diff| {sk['dense_max_abs_diff']}, rows fully equal {sk['rows_fully_equal']:,}\n")
    (T / "p1_pipeline.md").write_text(s)
    print(s)


def load_runs(prefix):
    out = {}
    for d in sorted(RUNS.glob(prefix + "*")):
        out[d.name] = [json.loads(f.read_text()) for f in sorted(d.glob("seed*.json"))]
    return out


def fmt_ms(vals, nd=4):
    v = np.array(vals)
    return f"{v.mean():.{nd}f}" + (f" ± {v.std(ddof=1):.{nd}f}" if len(v) > 1 else "")


if __name__ == "__main__":
    which = sys.argv[1:] or ["p1"]
    for w in which:
        globals()[w]()

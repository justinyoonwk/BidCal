"""Stream Ali-CCP CSVs out of the downloaded zip into typed parquet (no full extraction).

Input : data/raw/aliccp/ali_ccp.zip  (HF mirror Jia-py/ERASE_Dataset; train/val/test CSV)
Output: data/aliccp/{train,val,test}.parquet with int32 categorical ids, float32 dense,
        int8 click/purchase. Also writes results/tables/aliccp_stats.json.
"""
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bidcal import paths  # noqa: E402

ZIP = paths.RAW / "aliccp" / "ali_ccp.zip"
OUT = paths.DATA / "aliccp"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(ZIP)
    stats = {"source": "huggingface.co/datasets/Jia-py/ERASE_Dataset ali_ccp.zip"}
    for split in ["train", "val", "test"]:
        t0 = time.time()
        with z.open(f"ali_ccp_{split}.csv") as fh:
            reader = pacsv.open_csv(fh, read_options=pacsv.ReadOptions(block_size=64 << 20))
            names = reader.schema.names
            dense = [c for c in names if c.startswith("D")]
            cats = [c for c in names if c not in dense and c not in ("click", "purchase")]
            schema = pa.schema([("click", pa.int8()), ("purchase", pa.int8())] +
                               [(f"c_{c}", pa.int32()) for c in cats] +
                               [(f"d_{c}", pa.float32()) for c in dense])
            writer = pq.ParquetWriter(OUT / f"{split}.parquet", schema, compression="zstd")
            n, clicks, buys, buys_no_click, maxid = 0, 0, 0, 0, {c: 0 for c in cats}
            for batch in reader:
                cols = [batch.column("click").cast(pa.int8()), batch.column("purchase").cast(pa.int8())]
                for c in cats:
                    a = batch.column(c).cast(pa.int32())
                    maxid[c] = max(maxid[c], int(np.max(a.to_numpy(zero_copy_only=False))))
                    cols.append(a)
                cols += [batch.column(c).cast(pa.float32()) for c in dense]
                writer.write_table(pa.Table.from_arrays(cols, schema=schema))
                cl = batch.column("click").to_numpy(zero_copy_only=False)
                pu = batch.column("purchase").to_numpy(zero_copy_only=False)
                n += len(cl); clicks += int(cl.sum()); buys += int(pu.sum())
                buys_no_click += int(((pu == 1) & (cl == 0)).sum())
            writer.close()
        stats[split] = {"rows": n, "clicks": clicks, "purchases": buys, "ctr": clicks / n,
                        "cvr_given_click": buys / max(clicks, 1), "ctcvr": buys / n,
                        "purchase_without_click": buys_no_click,
                        "seconds": round(time.time() - t0, 1)}
        stats.setdefault("max_id", {})[split] = maxid
        print(split, json.dumps(stats[split]), flush=True)
    stats["categorical"] = cats
    stats["dense"] = dense
    (paths.TABLES / "aliccp_stats.json").write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()

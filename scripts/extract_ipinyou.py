"""Extract only season 2 and 3 impression/click/conversion logs and test files from the
iPinYou 7z (bid logs are skipped: they have no market price or click and need ~10GB)."""
import re
import sys
import time
from pathlib import Path

import py7zr

ROOT = Path(__file__).resolve().parents[1]
ARCH = ROOT / "data/raw/ipinyou/ipinyou.contest.dataset.7z"
OUT = ROOT / "data/raw/ipinyou"
pat = re.compile(r"(training|testing)(2nd|3rd)/(imp|clk|conv|leaderboard)|"
                 r"/(README|files\.md5|known\.data\.bugs\.txt|region\.en\.txt|city\.en\.txt)$")
t0 = time.time()
with py7zr.SevenZipFile(ARCH) as z:
    names = [n for n in z.getnames() if pat.search(n)]
    print(len(names), "files", flush=True)
with py7zr.SevenZipFile(ARCH) as z:
    z.extract(path=OUT, targets=names)
print("done", round(time.time() - t0), "s", flush=True)

"""Sample size for an online CTR A/B test (two-proportion z-test), using this project's numbers.

n per arm = (z_{1-a/2} sqrt(2 p(1-p)) + z_{1-b} sqrt(p1(1-p1) + p2(1-p2)))^2 / (p2 - p1)^2
Base CTR = Criteo test-day CTR. Output: results/tables/ab_power.md
"""
import json
from pathlib import Path

from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
days = json.loads((ROOT / "data/arrays/criteo/manifest.json").read_text())["days"]
p1 = days["6"]["ctr"]
rows = ["| relative CTR lift | n per arm (alpha 0.05 two-sided, power 0.8) | test-day rows for comparison |",
        "|---|---|---|"]
za, zb = norm.ppf(0.975), norm.ppf(0.8)
for lift in (0.001, 0.005, 0.01, 0.02, 0.05):
    p2 = p1 * (1 + lift)
    pb = (p1 + p2) / 2
    n = (za * (2 * pb * (1 - pb)) ** 0.5 + zb * (p1 * (1 - p1) + p2 * (1 - p2)) ** 0.5) ** 2 / (p2 - p1) ** 2
    rows.append(f"| {lift:.1%} | {n:,.0f} | {days['6']['rows']:,} |")
text = f"Base CTR (Criteo test day 6) = {p1:.5f}\n\n" + "\n".join(rows) + "\n"
(ROOT / "results/tables/ab_power.md").write_text(text)
print(text)

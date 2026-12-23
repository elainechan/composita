"""Week 6 leaderboard entry (haiku vote x5) against the single-model frontier.

Free: reads the leaderboard run's export and results/seqqa_cases.csv. Costs use one price
table for both sides (default Dec 13). The frontier is the hull of the seven single models'
mean accuracy and cost per question; the gain CI resamples questions (paired).

    python analysis/leaderboard_check.py
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

from method import SHORT, hull, hull_acc, prices

ROOT = Path(__file__).resolve().parent.parent
LB = ROOT / "exports" / "20261220-012227_inspect-lab_bench_seqqa_haiku_vote_5.json"


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--prices", type=Path, default=ROOT / "configs" / "prices_2026-12-13.json")
    a.add_argument("--splits", type=int, default=2000)
    o = a.parse_args()
    P = prices(o.prices)

    acc, cost = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader((ROOT / "results" / "seqqa_cases.csv").open()):
        p, c = P[SHORT[r["model"].rsplit("/", 1)[-1]]], int(r["case_id"])
        acc[r["model"]][c].append(int(r["correct"]))
        cost[r["model"]][c].append((int(r["tokens_in"]) * p["in_per_m"]
                                    + int(r["tokens_out"]) * p["out_per_m"]) / 1e6)
    A = {m: {c: sum(v) / len(v) for c, v in d.items()} for m, d in acc.items()}
    C = {m: {c: sum(v) / len(v) for c, v in d.items()} for m, d in cost.items()}

    run = json.loads(LB.read_text())
    lb = {k["case_id"]: int(k["status"] == "scored" and ((k.get("grade") or {}).get("score") or 0) > 0)
          for k in run["candidates"][0]["cases"]}
    u = run["usage"]
    lb_cost = (u["input_tokens"] * P["haiku"]["in_per_m"] + u["output_tokens"] * P["haiku"]["out_per_m"]) / 1e6 / len(lb)
    cases = sorted(lb)

    def gain(ids: list[int]) -> float:
        pts = [(sum(C[m][c] for c in ids) / len(ids), sum(A[m][c] for c in ids) / len(ids)) for m in A]
        return sum(lb[c] for c in ids) / len(ids) - hull_acc(hull(pts), lb_cost)

    random.seed(1)
    bs = sorted(gain(random.choices(cases, k=len(cases))) for _ in range(o.splits))
    lo, hi = bs[int(0.025 * o.splits)], bs[int(0.975 * o.splits) - 1]
    print(f"leaderboard haiku vote x5: {sum(lb.values())}/{len(lb)} = {sum(lb.values())/len(lb):.4f}"
          f" at ${lb_cost:.5f}/question ({o.prices.name}; SF billed ${float(u['cost_usd']):.2f})")
    print(f"gain over single-model frontier: {gain(cases)*100:+.1f} points,"
          f" 95% CI [{lo*100:+.1f}, {hi*100:+.1f}], P(gain <= 0) = {sum(b <= 0 for b in bs)/len(bs):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

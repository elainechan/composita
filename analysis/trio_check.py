"""Why does the trio vote score 0.884 in method.py but 0.863 on the leaderboard? Free, offline.

Rebuilds the leaderboard Fusion (cheap_trio_vote, Nov 23) from its member outputs, using SF's
combine spec: last "ANSWER: X" per member, mode vote, ties -> first member holding a top
letter (first_holder; order flash, luna, haiku). Compares with the study samples (seqqa_cases.csv).

    python analysis/trio_check.py
"""

from __future__ import annotations

import csv
import itertools
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LB = ROOT / "exports" / "20261123-010936_inspect-lab_bench_seqqa_cheap_trio_vote.json"
ORDER = ["flash", "luna", "haiku"]
OPS = {"op_model_1": "flash", "op_model_2": "luna", "op_model_3": "haiku"}
PAT = re.compile(r"ANSWER:\s*[(*$]*([A-Z])")


def sf_vote(letters: list) -> str | None:
    """mode@1 + first_holder@1: top count; ties go to the earliest member holding a top letter."""
    cnt = Counter(x for x in letters if x)
    if not cnt:
        return None
    best = max(cnt.values())
    return next(x for x in letters if x and cnt[x] == best)


def main() -> int:
    # study samples: letter per model x seed x case, and truth per case x letter
    S = defaultdict(lambda: defaultdict(dict))
    truth = defaultdict(dict)
    for r in csv.DictReader((ROOT / "results" / "seqqa_cases.csv").open()):
        m = next((x for x in ORDER if x in r["model"]), None)
        if not m:
            continue
        c = int(r["case_id"])
        letter = (r["answer"] or None) if r["verdict"] in ("C", "I", "N") else None
        if letter:
            truth[c][letter] = r["verdict"] == "C"
        S[m][r["seed"]][c] = letter

    # leaderboard: per-member letters, Fusion output letter, official grade
    lb = json.loads(LB.read_text())["candidates"][0]
    L, fused, graded = defaultdict(dict), {}, {}
    for k in lb["cases"]:
        c = k["case_id"]
        for op in k["operations"]:
            if op["operation_id"] in OPS:
                hits = PAT.findall(op.get("output") or "")
                L[OPS[op["operation_id"]]][c] = hits[-1] if hits else None
        graded[c] = (k.get("grade") or {}).get("score", 0) > 0
        ev = (((k.get("grade") or {}).get("checks") or [{}])[0].get("evidence") or [{}])[0]
        fused[c] = (ev.get("metadata") or {}).get("answer")
    # truth from the leaderboard grades too (letter the Fusion gave, graded C/I)
    for c in graded:
        if fused[c]:
            truth[c].setdefault(fused[c], graded[c])
    cases = sorted(graded)
    ok = lambda c, x: truth[c].get(x, False)

    print(f"leaderboard official: {sum(graded.values())}/600 = {sum(graded.values())/600:.4f}")
    rebuilt = {c: sf_vote([L[m][c] for m in ORDER]) for c in cases}
    agree = sum(rebuilt[c] == fused[c] for c in cases)
    print(f"rebuilt SF vote from member outputs: {sum(ok(c, rebuilt[c]) for c in cases)/600:.4f}"
          f"  (same letter as Fusion on {agree}/600)")
    unknown = sum(1 for m in ORDER for c in cases if L[m][c] and L[m][c] not in truth[c])
    print(f"member letters with unknown truth (counted wrong): {unknown}")

    print("\nper member, accuracy: leaderboard call vs study samples (mean, min-max over 5 seeds)")
    for m in ORDER:
        lbacc = sum(ok(c, L[m][c]) for c in cases) / 600
        accs = [sum(ok(c, S[m][s][c]) for c in cases) / 600 for s in sorted(S[m])]
        none_lb = sum(L[m][c] is None for c in cases)
        none_st = st.mean(sum(S[m][s][c] is None for c in cases) for s in S[m])
        print(f"  {m:6} LB {lbacc:.4f} (no letter {none_lb:3})   study {st.mean(accs):.4f}"
              f" [{min(accs):.4f}, {max(accs):.4f}] (no letter {none_st:5.1f})")

    combos = list(itertools.product(*(sorted(S[m]) for m in ORDER)))
    trio = [sum(ok(c, sf_vote([S[m][s][c] for m, s in zip(ORDER, cb)])) for c in cases) / 600
            for cb in combos]
    q = sorted(trio)
    below = sum(x <= 0.8633 for x in trio)
    print(f"\nstudy trio, SF vote rule, {len(combos)} seed combos: mean {st.mean(trio):.4f}"
          f"  min {q[0]:.4f}  p2.5 {q[3]:.4f}  p97.5 {q[-4]:.4f}  max {q[-1]:.4f}")
    print(f"combos at or below the leaderboard 0.8633: {below}/{len(combos)}")
    s0 = sum(ok(c, sf_vote([S[m]["0"][c] for m in ORDER])) for c in cases) / 600
    print(f"study trio, seed 0 of each (same seeds as the leaderboard config): {s0:.4f}")

    # where do the leaderboard and study s0 trios differ?
    diff = Counter()
    for c in cases:
        a, b = ok(c, rebuilt[c]), ok(c, sf_vote([S[m]["0"][c] for m in ORDER]))
        diff[(a, b)] += 1
    print(f"cases (LB correct, study-s0 correct): {dict(diff)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

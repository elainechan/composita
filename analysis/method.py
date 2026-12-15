"""Method v1: does composition pay on SeqQA? Offline, from results/seqqa_cases.csv. Free.

Cost = tokens x one price table (default configs/prices_2026-12-13.json, the most recent;
billed costs mix two price levels for argon and sol). Accuracy = correct / 600: a refusal,
"insufficient information" or failed call is not a correct answer. In votes, "insufficient
information" is a letter like any other (as in SF's Fusion vote); only failed calls abstain. Single-model accuracy
excluding refusals is also reported.

Methods
- single: each model alone (cheap models: mean over their 5 samples).
- vote: plurality over k samples of one cheap model (k=1..5, mean over all seed subsets).
- cascade: k cheap samples; answer if the top letter holds >= t of the k votes (no tie),
  else ask the expensive model. Thresholds picked on the select half of each held-out split
  (cheapest t whose select accuracy >= the expensive model's), scored on the report half.
- cascade v2 (cost-aware): also escalate when the top letter is the "Insufficient information"
  option (every SeqQA case has one, never correct; visible in the question, and identical to
  verdict N: checked 0 mismatches over 11,400 rows). (k, t) are picked jointly on the select
  half to maximise gain over the single-model frontier (which prices in cost), scored on the
  report half against the report half's frontier.
- trio: plurality of flash, luna, haiku (1 sample each, mean over all 125 seed combos);
  tie -> flash. trio>X: trio, and on any disagreement ask model X.
- frontier vote: sol, argon, opus; tie -> sol.
A method "pays" if its accuracy is above the single-model cost-accuracy frontier (upper
hull of single models; mixing two models gives any point on the line between them).

    python analysis/method.py [--prices configs/prices_2026-11-15.json] [--out results/method_v1]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASES = range(1, 601)
SHORT = {"claude-haiku-5.5": "haiku", "claude-opus-5.5": "opus", "gemini-3.8-flash": "flash",
         "gemini-4-argon": "argon", "gpt-5.6-luna": "luna", "gpt-5.6-sol": "sol",
         "gpt-5.6-terra": "terra"}
PAIRS = [("flash", "argon"), ("luna", "terra"), ("haiku", "opus")]


def prices(path: Path) -> dict:
    d = json.loads(path.read_text())
    flat = d.get("routes") or {k: v for k, v in d.items() if isinstance(v, dict) and "in_per_m" in v}
    return {SHORT[r.rsplit("/", 1)[-1]]: v for r, v in flat.items() if r.rsplit("/", 1)[-1] in SHORT}


def load(price: dict):
    """S[model][seed][case] = (letter or None, correct, cost, picked "insufficient information").
    truth[case][letter] = bool."""
    S = defaultdict(lambda: defaultdict(dict))
    truth = defaultdict(dict)
    refused = defaultdict(set)
    for r in csv.DictReader((ROOT / "results" / "seqqa_cases.csv").open()):
        m = SHORT[r["model"].rsplit("/", 1)[-1]]
        p = price[m]
        cost = (int(r["tokens_in"]) * p["in_per_m"] + int(r["tokens_out"]) * p["out_per_m"]) / 1e6
        c = int(r["case_id"])
        # N = picked the "Insufficient information" option: a wrong vote, not an abstention
        letter = (r["answer"] or None) if r["verdict"] in ("C", "I", "N") else None   # failed = abstain
        if letter:
            truth[c][letter] = r["verdict"] == "C"
        if r["refused"] == "1":
            refused[(m, r["seed"])].add(c)
        S[m][r["seed"]][c] = (letter, r["correct"] == "1", cost, r["verdict"] == "N")
    return S, truth, refused


def plural(letters: list) -> tuple[str | None, int, bool]:
    """Top letter, its count, and whether the top is tied."""
    cnt = Counter(x for x in letters if x)
    if not cnt:
        return None, 0, False
    top = cnt.most_common()
    return top[0][0], top[0][1], len(top) > 1 and top[1][1] == top[0][1]


class Outcomes:
    """Per-case (correct, cost) of one method configuration, averaged over seed subsets."""

    def __init__(self, acc: dict, cost: dict, esc: dict | None = None):
        self.acc, self.cost, self.esc = acc, cost, esc or {}

    def on(self, ids) -> tuple[float, float]:
        ids = list(ids)
        return sum(self.acc[c] for c in ids) / len(ids), sum(self.cost[c] for c in ids) / len(ids)


def single(S, m) -> Outcomes:
    seeds = sorted(S[m])
    return Outcomes({c: st.mean(S[m][s][c][1] for s in seeds) for c in CASES},
                    {c: st.mean(S[m][s][c][2] for s in seeds) for c in CASES})


def vote(S, truth, m, k) -> Outcomes:
    acc, cost = defaultdict(float), defaultdict(float)
    subsets = list(itertools.combinations(sorted(S[m]), k))
    for sub in subsets:
        for c in CASES:
            letter, _, _ = plural([S[m][s][c][0] for s in sub])
            acc[c] += truth[c].get(letter, False) / len(subsets)
            cost[c] += sum(S[m][s][c][2] for s in sub) / len(subsets)
    return Outcomes(acc, cost)


def cascade(S, truth, cheap, exp, k, t, ii: bool = False) -> Outcomes:
    """t = minimum votes for the top letter to answer without escalating (k+1 = always ask).
    ii: also escalate when the top letter is the "Insufficient information" option (v2)."""
    e = S[exp]["0"]
    acc, cost, esc = defaultdict(float), defaultdict(float), defaultdict(float)
    subsets = list(itertools.combinations(sorted(S[cheap]), k))
    for sub in subsets:
        for c in CASES:
            letter, n, tie = plural([S[cheap][s][c][0] for s in sub])
            spend = sum(S[cheap][s][c][2] for s in sub)
            top_ii = ii and any(S[cheap][s][c][0] == letter and S[cheap][s][c][3] for s in sub)
            if n >= t and not tie and letter and not top_ii:
                ok = truth[c].get(letter, False)
            else:
                ok, spend = e[c][1], spend + e[c][2]
                esc[c] += 1 / len(subsets)
            acc[c] += ok / len(subsets)
            cost[c] += spend / len(subsets)
    return Outcomes(acc, cost, esc)


def trio(S, truth, escalate_to: str | None = None) -> Outcomes:
    acc, cost, esc = defaultdict(float), defaultdict(float), defaultdict(float)
    combos = list(itertools.product(sorted(S["flash"]), sorted(S["luna"]), sorted(S["haiku"])))
    for sf_, sl, sh in combos:
        for c in CASES:
            xs = [S["flash"][sf_][c], S["luna"][sl][c], S["haiku"][sh][c]]
            letters = [x[0] for x in xs]
            spend = sum(x[2] for x in xs)
            letter, n, tie = plural(letters)
            if escalate_to and not (n == 3):
                e = S[escalate_to]["0"][c]
                ok, spend = e[1], spend + e[2]
                esc[c] += 1 / len(combos)
            else:
                if tie or n < 2:
                    letter = letters[0] or letter
                ok = truth[c].get(letter, False)
            acc[c] += ok / len(combos)
            cost[c] += spend / len(combos)
    return Outcomes(acc, cost, esc)


def frontier_vote(S, truth) -> Outcomes:
    acc, cost = {}, {}
    for c in CASES:
        xs = [S[m]["0"][c] for m in ("sol", "argon", "opus")]
        letter, n, tie = plural([x[0] for x in xs])
        if tie or n < 2:
            letter = xs[0][0] or letter
        acc[c], cost[c] = truth[c].get(letter, False), sum(x[2] for x in xs)
    return Outcomes(acc, cost)


def hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Upper-left frontier: cheapest first, accuracy increasing, concave (mixtures)."""
    pts = sorted(points)
    h = []
    for p in pts:
        if h and p[1] <= h[-1][1]:
            continue
        while len(h) >= 2 and (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= (p[1] - h[-2][1]) * (h[-1][0] - h[-2][0]):
            h.pop()
        h.append(p)
    return h


def hull_acc(h, cost) -> float:
    if cost <= h[0][0]:
        return h[0][1] if cost == h[0][0] else float("nan")
    for (c0, a0), (c1, a1) in zip(h, h[1:]):
        if c0 <= cost <= c1:
            return a0 + (a1 - a0) * (cost - c0) / (c1 - c0)
    return h[-1][1]


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--prices", type=Path, default=ROOT / "configs" / "prices_2026-12-13.json")
    a.add_argument("--out", type=Path, default=ROOT / "results" / "method_v1")
    a.add_argument("--splits", type=int, default=1000)
    a.add_argument("--boot", type=int, default=1000)
    o = a.parse_args()
    S, truth, refused = load(prices(o.prices))

    methods: dict[str, Outcomes] = {}
    for m in ("haiku", "luna", "flash", "terra", "argon", "opus", "sol"):
        methods[f"single {m}"] = single(S, m)
    for m in ("haiku", "luna", "flash"):
        for k in (3, 5):
            methods[f"vote {m} k={k}"] = vote(S, truth, m, k)
    methods["trio vote"] = trio(S, truth)
    for x in ("terra", "argon", "sol"):
        methods[f"trio>{x}"] = trio(S, truth, x)
    methods["frontier vote"] = frontier_vote(S, truth)
    casc, casc2 = {}, {}
    for cheap, exp in PAIRS:
        for k in range(1, 6):
            for t in range(1, k + 2):
                casc[(cheap, exp, k, t)] = cascade(S, truth, cheap, exp, k, t)
                casc2[(cheap, exp, k, t)] = cascade(S, truth, cheap, exp, k, t, ii=True)

    singles = [methods[f"single {m}"].on(CASES)[::-1] for m in ("haiku", "luna", "flash", "terra", "argon", "opus", "sol")]
    H = hull(singles)

    # held-out cascades
    sp = json.loads((ROOT / "configs" / "splits_seqqa.json").read_text())["select"][: o.splits]
    held = []
    for cheap, exp in PAIRS:
        for k in range(1, 6):
            rows = []
            for sel in sp:
                sel = set(sel)
                rep = [c for c in CASES if c not in sel]
                target = methods[f"single {exp}"].on(sel)[0]
                opts = [(casc[(cheap, exp, k, t)].on(sel), t) for t in range(1, k + 2)]
                ok = [(cst, t) for (acc, cst), t in opts if acc >= target]
                t = min(ok)[1] if ok else max(opts)[1]
                ra, rc = casc[(cheap, exp, k, t)].on(rep)
                ea, ec = methods[f"single {exp}"].on(rep)
                re_ = sum(casc[(cheap, exp, k, t)].esc.get(c, 0) for c in rep) / len(rep)
                rows.append((ra, rc, ea, ec, re_, t))
            q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
            d = [r[0] - r[2] for r in rows]
            held.append({"pair": f"{cheap}>{exp}", "k": k,
                         "acc": round(st.mean(r[0] for r in rows), 4),
                         "acc_expensive": round(st.mean(r[2] for r in rows), 4),
                         "acc_diff": round(st.mean(d), 4), "acc_diff_p2.5": round(q(d, .025), 4),
                         "acc_diff_p97.5": round(q(d, .975), 4),
                         "cost_per_q": round(st.mean(r[1] for r in rows), 5),
                         "cost_vs_expensive": round(st.mean(r[1] / r[3] for r in rows), 3),
                         "escalation_rate": round(st.mean(r[4] for r in rows), 3),
                         "t_mode": Counter(r[5] for r in rows).most_common(1)[0][0]})

    # held-out cascades v2: (k, t) chosen on the select half by gain over the frontier
    SINGLES = ("haiku", "luna", "flash", "terra", "argon", "opus", "sol")
    held2 = []
    for cheap, exp in PAIRS:
        rows = []
        for sel in sp:
            sel = set(sel)
            rep = [c for c in CASES if c not in sel]
            hs = hull([methods[f"single {m}"].on(sel)[::-1] for m in SINGLES])
            hr = hull([methods[f"single {m}"].on(rep)[::-1] for m in SINGLES])

            def gain(key, ids, h):
                a, cst = casc2[key].on(ids)
                g = a - hull_acc(h, cst)
                return g if g == g else -1.0   # cheaper than the frontier's start: not comparable

            key = max((kk for kk in casc2 if kk[:2] == (cheap, exp)), key=lambda kk: gain(kk, sel, hs))
            ra, rc = casc2[key].on(rep)
            ea, ec = methods[f"single {exp}"].on(rep)
            re_ = sum(casc2[key].esc.get(c, 0) for c in rep) / len(rep)
            rows.append((ra, rc, ea, ec, re_, key[2:], gain(key, rep, hr)))
        q = lambda xs, p: sorted(xs)[int(p * (len(xs) - 1))]
        d = [r[0] - r[2] for r in rows]
        g = [r[6] for r in rows]
        held2.append({"pair": f"{cheap}>{exp}",
                      "kt_mode": "k=%d t=%d" % Counter(r[5] for r in rows).most_common(1)[0][0],
                      "acc": round(st.mean(r[0] for r in rows), 4),
                      "acc_expensive": round(st.mean(r[2] for r in rows), 4),
                      "acc_diff": round(st.mean(d), 4), "acc_diff_p2.5": round(q(d, .025), 4),
                      "acc_diff_p97.5": round(q(d, .975), 4),
                      "gain_over_frontier": round(st.mean(g), 4), "gain_p2.5": round(q(g, .025), 4),
                      "gain_p97.5": round(q(g, .975), 4),
                      "cost_per_q": round(st.mean(r[1] for r in rows), 5),
                      "cost_vs_expensive": round(st.mean(r[1] / r[3] for r in rows), 3),
                      "escalation_rate": round(st.mean(r[4] for r in rows), 3)})

    # bootstrap gain over the single-model frontier (full 600, case resampling)
    rng = random.Random(20261213)
    names = list(methods)
    gains = defaultdict(list)
    for _ in range(o.boot):
        ids = [rng.choice(list(CASES)) for _ in CASES]
        hb = hull([methods[f"single {m}"].on(ids)[::-1] for m in ("haiku", "luna", "flash", "terra", "argon", "opus", "sol")])
        for n in names:
            acc, cst = methods[n].on(ids)
            gains[n].append(acc - hull_acc(hb, cst))

    o.out.parent.mkdir(parents=True, exist_ok=True)
    pts = []
    for n in names:
        acc, cst = methods[n].on(CASES)
        g = [x for x in gains[n] if x == x]
        row = {"method": n, "acc": round(acc, 4), "cost_per_q": round(cst, 5),
               "gain_over_frontier": round(acc - hull_acc(H, cst), 4) if hull_acc(H, cst) == hull_acc(H, cst) else "",
               "gain_p2.5": round(sorted(g)[int(.025 * (len(g) - 1))], 4) if g else "",
               "gain_p97.5": round(sorted(g)[int(.975 * (len(g) - 1))], 4) if g else ""}
        if n.startswith("single "):
            m = n.split()[1]
            ref = st.mean(len(refused[(m, s)]) for s in S[m])
            row["acc_excl_refusals"] = round(acc * 600 / (600 - ref), 4)
        pts.append(row)
    for tag, cc in (("cascade", casc), ("cascade2", casc2)):
        for (cheap, exp, k, t), oc in cc.items():
            acc, cst = oc.on(CASES)
            h = hull_acc(H, cst)
            pts.append({"method": f"{tag} {cheap}>{exp} k={k} t={t}", "acc": round(acc, 4),
                        "cost_per_q": round(cst, 5),
                        "gain_over_frontier": round(acc - h, 4) if h == h else "",
                        "escalation_rate": round(sum(oc.esc.values()) / 600, 3)})
    fields = ["method", "acc", "acc_excl_refusals", "cost_per_q", "gain_over_frontier",
              "gain_p2.5", "gain_p97.5", "escalation_rate"]
    for path, rows, fl in ((o.out.with_name(o.out.name + "_points.csv"), pts, fields),
                           (o.out.with_name(o.out.name + "_cascades_heldout.csv"), held, list(held[0])),
                           (o.out.with_name(o.out.name + "_cascades_v2_heldout.csv"), held2, list(held2[0]))):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fl, lineterminator="\n", restval="")
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {path}")

    print(f"\nprices: {o.prices.name}\nsingle-model frontier: " +
          ", ".join(f"${c:.4f}->{a:.3f}" for c, a in H))
    print(f"\n{'method':26} {'acc':>6} {'$/q':>8} {'gain vs frontier [95% CI]':>28}")
    for r in pts[: len(names)]:
        ci = f"[{r['gain_p2.5']}, {r['gain_p97.5']}]" if r["gain_p2.5"] != "" else ""
        print(f"{r['method']:26} {r['acc']:6.3f} {r['cost_per_q']:8.4f} {str(r['gain_over_frontier']):>9} {ci}")
    print(f"\nheld-out cascades (threshold picked on select half; report half; {len(sp)} splits)")
    print(f"{'pair':13} k  acc   vs exp  diff [2.5,97.5]      cost/exp esc  t")
    for h in held:
        print(f"{h['pair']:13} {h['k']} {h['acc']:.3f} {h['acc_expensive']:.3f} {h['acc_diff']:+.3f} "
              f"[{h['acc_diff_p2.5']:+.3f},{h['acc_diff_p97.5']:+.3f}]  {h['cost_vs_expensive']:.2f}  "
              f"{h['escalation_rate']:.2f} {h['t_mode']}")
    print(f"\nheld-out cascades v2 ((k, t) picked on select half by gain over the frontier;"
          f" also escalate on 'Insufficient information')")
    print(f"{'pair':13} {'k,t':9} acc   vs exp  diff [2.5,97.5]      gain [2.5,97.5]      cost/exp esc")
    for h in held2:
        print(f"{h['pair']:13} {h['kt_mode']:9} {h['acc']:.3f} {h['acc_expensive']:.3f} {h['acc_diff']:+.3f} "
              f"[{h['acc_diff_p2.5']:+.3f},{h['acc_diff_p97.5']:+.3f}]  {h['gain_over_frontier']:+.3f} "
              f"[{h['gain_p2.5']:+.3f},{h['gain_p97.5']:+.3f}]  {h['cost_vs_expensive']:.2f}  "
              f"{h['escalation_rate']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

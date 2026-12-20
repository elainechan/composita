"""Load SeqQA exports into one table: one row per model x sample x case.

Free: reads local exports only. Sources: the Day 6 pilot (cases 1-50, listed in
results/day6_pilot_runs.csv) and run_full.py chunks (cases 51-600, exports/seqqa_full/).
Every export must have a valid .version.json, and every row of a model must come from one
canonical_slug (never mix versions). Duplicate (sample, case) rows are an error.

    python analysis/load.py --out results/seqqa_cases.csv     # also prints coverage per model
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXPORTS = ROOT / "exports"
PILOT_RUNS = ROOT / "results" / "day6_pilot_runs.csv"
FIELDS = ["model", "canonical_slug", "sample", "seed", "case_id", "answer", "verdict", "correct",
          "refused", "token_cap", "provider_error", "failure_codes", "cost_usd", "tokens_in",
          "tokens_out", "reasoning_tokens", "latency_s", "export"]


def sources() -> list[Path]:
    pilot = sorted({EXPORTS / r["export"] for r in csv.DictReader(PILOT_RUNS.open())})
    full = sorted(p for p in (EXPORTS / "seqqa_full").glob("*_c*.json")
                  if not p.name.endswith(".version.json"))
    return pilot + full


def rows(path: Path) -> list[dict]:
    side = json.loads(path.with_suffix(".version.json").read_text())
    if not side["valid"]:
        raise SystemExit(f"{path.name}: version check failed; not combinable")
    slug = side["after"]["fingerprint"]["canonical_slug"]
    out = []
    for cand in json.loads(path.read_text())["candidates"]:
        for c in cand["cases"]:
            codes = sorted({f["code"] for f in c.get("failures") or []})
            ev = (((c.get("grade") or {}).get("checks") or [{}])[0].get("evidence") or [{}])[0]
            meta = ev.get("metadata") or {}
            acc = [op.get("accounting") or {} for op in c.get("operations") or []]
            use = [a.get("usage") or {} for a in acc]
            out.append({
                "model": side["model"], "canonical_slug": slug, "sample": cand["name"],
                "seed": cand["name"].rsplit("-s", 1)[-1], "case_id": c["case_id"],
                "answer": meta.get("answer") or "", "verdict": meta.get("value") or "",
                "correct": int(c["status"] == "scored" and ((c.get("grade") or {}).get("score") or 0) > 0),
                "refused": int("provider_refusal" in codes),
                "token_cap": int("model_token_cap" in codes),
                "provider_error": int(bool(set(codes) & {"provider_error", "upstream_error"})),
                "failure_codes": ";".join(codes),
                "cost_usd": round(sum(float(u.get("cost_usd") or 0) for u in use), 7),
                "tokens_in": sum(u.get("input_tokens") or 0 for u in use),
                "tokens_out": sum(u.get("output_tokens") or 0 for u in use),
                "reasoning_tokens": sum(u.get("reasoning_tokens") or 0 for u in use),
                "latency_s": round(sum(a.get("provider_latency_ms") or 0 for a in acc) / 1000, 1),
                "export": str(path.relative_to(EXPORTS)),
            })
    return out


def load() -> list[dict]:
    table = [r for p in sources() for r in rows(p)]
    dup = [k for k, n in Counter((r["sample"], r["case_id"]) for r in table).items() if n > 1]
    if dup:
        raise SystemExit(f"duplicate sample x case rows: {dup[:5]}")
    slugs = {}
    for r in table:
        slugs.setdefault(r["model"], set()).add(r["canonical_slug"])
    mixed = {m: s for m, s in slugs.items() if len(s) > 1}
    if mixed:
        raise SystemExit(f"mixed model versions: {mixed}")
    return table


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--out", type=Path)
    o = a.parse_args()
    table = load()
    per = {}
    for r in table:
        d = per.setdefault((r["model"], r["sample"]), {"cases": set(), "correct": 0, "cost": 0.0})
        d["cases"].add(r["case_id"]); d["correct"] += r["correct"]; d["cost"] += r["cost_usd"]
    for (m, s), d in sorted(per.items()):
        missing = sorted(set(range(1, 601)) - d["cases"])
        print(f"{s:24} cases {len(d['cases']):3}/600  correct {d['correct']:3}  ${d['cost']:7.3f}"
              f"  missing {len(missing)}" + (f" (first {missing[:3]})" if missing else ""))
    if o.out:
        with o.out.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(sorted(table, key=lambda r: (r["model"], r["sample"], r["case_id"])))
        print(f"wrote {o.out} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

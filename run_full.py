"""Run SeqQA cases 51-600 for every study model, in chunks, resumable.

Cases 1-50 come from the Day 6 pilot (same configs, same pinned versions). Each chunk is one
run_eval.run() call: version check before and after, capture on, cache off, run timeout.
A chunk is done when its export and a valid .version.json exist, so re-running the same
command only does the missing chunks.

Lanes: start up to 3 processes (shared 8-slot SF pool), each with its own lane number.
Each process logs in once (one Cloudflare tab) and works through its share of the chunks.

    python run_full.py --plan                                   # free: chunks, status, estimate
    caffeinate -i python run_full.py --lane 0 --lanes 3 --max-usd 150   # spends credit
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import run_eval

ROOT = Path(__file__).parent
OUT = ROOT / "exports" / "seqqa_full"
BENCHMARK = json.loads((ROOT / "configs" / "benchmarks.json").read_text())["seqqa"]["sf_id"]
FIRST, LAST, CHUNK = 51, 600, 110   # 5 chunks per model; pilot latency -> ~30-55 min each
PILOT = ROOT / "results" / "day6_pilot_seqqa50.csv"
MAX_FAILS = 2                        # attempts per chunk per process before skipping it

log = logging.getLogger("run_full")


def models() -> list[str]:
    m = json.loads((ROOT / "configs" / "models.json").read_text())
    out = []
    for p in m["cascade_pairs"]:
        out += [p["cheap"], p["expensive"]]
    return out + [r for r in m["frontier_ensemble"] if r not in out]


def chunks() -> list[tuple[str, int, int]]:
    """All (model, first, last) chunks, interleaved so each lane gets a mix of models."""
    starts = range(FIRST, LAST + 1, CHUNK)
    return [(m, lo, min(lo + CHUNK - 1, LAST)) for lo in starts for m in models()]


def path(model: str, lo: int, hi: int) -> Path:
    return OUT / f"{model.rsplit('/', 1)[-1]}_c{lo:03d}-{hi:03d}.json"


def done(p: Path) -> bool:
    side = p.with_suffix(".version.json")
    return p.exists() and side.exists() and json.loads(side.read_text())["valid"]


def spent() -> float:
    """Reported cost of finished chunks. Partial cost of failed attempts is not included."""
    return sum(float(json.loads(p.read_text())["usage"]["cost_usd"])
               for p in OUT.glob("*_c*.json") if not p.name.endswith(".version.json") and done(p))


def estimate(model: str, n: int) -> float:
    """Pilot cost per case x n."""
    for r in csv.DictReader(PILOT.open()):
        if r["model"] == model:
            return float(r["cost_usd"]) / 50 * n
    raise KeyError(model)


def plan() -> int:
    todo = 0.0
    for m, lo, hi in chunks():
        p = path(m, lo, hi)
        status = "done" if done(p) else "todo"
        if status == "todo":
            todo += estimate(m, hi - lo + 1)
        print(f"{status:5} {p.name:45} est ${estimate(m, hi - lo + 1):6.2f}")
    print(f"\nspent (finished chunks) ${spent():.2f}; remaining estimate ${todo:.2f}")
    return 0


def lane(i: int, n: int, max_usd: float, run_timeout: int) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    run_eval.setup_logging(OUT / f"lane{i}_{datetime.now():%Y%m%d-%H%M%S}.log")
    try:
        run_eval.preflight()
    except run_eval.Deadline:
        log.error("login not completed; nothing submitted")
        return 3
    mine = [c for j, c in enumerate(chunks()) if j % n == i]
    for m, lo, hi in mine:
        p = path(m, lo, hi)
        for attempt in range(1, MAX_FAILS + 1):
            if done(p):
                break
            if spent() + estimate(m, hi - lo + 1) > max_usd:
                log.error("budget cap $%.0f would be exceeded (spent $%.2f); lane stops",
                          max_usd, spent())
                return 6
            log.info("chunk %s cases %d-%d attempt %d", m, lo, hi, attempt)
            try:
                run_eval.run(m, BENCHMARK, cases=list(range(lo, hi + 1)), export=p,
                             capture=True, use_cache=False, run_timeout_s=run_timeout)
            except run_eval.VersionMismatch as exc:
                log.error("%s -- lane stops; never mix versions", exc)
                return 4
            except run_eval.Deadline as exc:
                if str(exc) == "SIGTERM":
                    log.error("SIGTERM: stop sent for the current chunk; lane stops")
                    return 2
                log.error("chunk %s %d-%d: %s", m, lo, hi, exc)
            except Exception as exc:  # lost stream, SF error
                log.error("chunk %s %d-%d failed: %r", m, lo, hi, exc)
    left = [path(*c).name for c in mine if not done(path(*c))]
    log.info("lane %d finished; spent $%.2f; not done: %s", i, spent(), left or "none")
    return 1 if left else 0


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--plan", action="store_true", help="free: list chunks and estimate")
    a.add_argument("--lane", type=int)
    a.add_argument("--lanes", type=int, default=3)
    a.add_argument("--max-usd", type=float, help="stop starting chunks past this total")
    a.add_argument("--run-timeout", type=int, default=7200)
    o = a.parse_args()
    if o.plan:
        return plan()
    if o.lane is None or o.max_usd is None:
        a.error("--lane and --max-usd are required to run (or use --plan)")
    return lane(o.lane, o.lanes, o.max_usd, o.run_timeout)


if __name__ == "__main__":
    sys.exit(main())

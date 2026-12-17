"""Cost-accuracy plot for method v1: single models, their frontier, compositions. Free, offline.

Reads results/<prefix>_points.csv and <prefix>_cascades_v2_heldout.csv (from method.py).
Accuracy is on all 600 SeqQA cases; cost is tokens x one price table. Cascades v2 are held-out
means (report halves of 1,000 splits); everything else is on all 600 cases.

Needs matplotlib (tested 3.11.2): uv pip install --python .venv/bin/python matplotlib

    python analysis/plot.py                                   # Dec 13 prices
    python analysis/plot.py --prefix results/method_v1_nov15prices --title "Nov 15 prices"
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SINGLE, COMP, CASC = "#8a8984", "#2a78d6", "#eb6834"   # neutral, series 1 blue, series 2 orange
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
SHOW = ["vote haiku k=3", "vote haiku k=5", "vote luna k=5", "vote flash k=5", "trio vote",
        "trio>terra", "trio>argon", "trio>sol", "frontier vote"]
LABEL = {"vote haiku k=3": "haiku vote ×3", "vote haiku k=5": "haiku vote ×5",
         "vote luna k=5": "luna vote ×5", "vote flash k=5": "flash vote ×5", "trio vote": "trio vote",
         "trio>terra": "trio → terra", "trio>argon": "trio → argon", "trio>sol": "trio → sol",
         "frontier vote": "sol+argon+opus vote"}
YMIN, YMAX = 0.78, 0.915
# label offsets (dx, dy, align) per figure; points move with the price table
OFFSETS = {
    "Dec 13 prices": {"trio>argon": (-6, 5, "right"), "trio>sol": (6, -11, "left"),
                      "vote luna k=5": (6, -11, "left")},
    "Nov 15 prices": {"trio>argon": (-6, 5, "right"), "trio>sol": (0, 8, "center"),
                      "vote luna k=5": (-6, 3, "right"), "trio vote": (6, 7, "left")},
}


def hull(pts):
    pts, h = sorted(pts), []
    for p in pts:
        if h and p[1] <= h[-1][1]:
            continue
        while len(h) >= 2 and (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= (p[1] - h[-2][1]) * (h[-1][0] - h[-2][0]):
            h.pop()
        h.append(p)
    return h


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--prefix", type=Path, default=ROOT / "results" / "method_v1")
    a.add_argument("--title", default="Dec 13 prices")
    o = a.parse_args()
    pts = {r["method"]: r for r in csv.DictReader(o.prefix.with_name(o.prefix.name + "_points.csv").open())}
    v2 = list(csv.DictReader(o.prefix.with_name(o.prefix.name + "_cascades_v2_heldout.csv").open()))

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})
    fig, ax = plt.subplots(figsize=(8, 5.2), dpi=200)
    ax.set_xscale("log")
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    singles = {m.split()[1]: (float(r["cost_per_q"]), float(r["acc"])) for m, r in pts.items()
               if m.startswith("single ")}
    h = hull(list(singles.values()))
    # frontier: straight lines in cost (mixing two models), drawn densely so they bend on a log axis
    xs, ys = [], []
    for (c0, a0), (c1, a1) in zip(h, h[1:]):
        for i in range(51):
            c = c0 + (c1 - c0) * i / 50
            xs.append(c); ys.append(a0 + (a1 - a0) * (c - c0) / (c1 - c0))
    xs.append(0.2); ys.append(h[-1][1])   # beyond the most expensive single model: flat
    ax.plot(xs, ys, color=SINGLE, lw=2, zorder=1, label="single-model frontier")

    for m, (c, acc) in singles.items():
        if acc < YMIN:
            ax.annotate(f"{m} {acc:.3f} at ${c:.3f}/q (off scale: refuses 34%)",
                        xy=(0.985, 0.02), xycoords="axes fraction", ha="right", color=INK2, fontsize=8)
            continue
        ax.scatter(c, acc, s=36, color=SINGLE, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(m, (c, acc), xytext=(5, -10), textcoords="offset points", color=INK2, fontsize=8)
    ax.scatter([], [], s=36, color=SINGLE, label="single model")

    for m in SHOW:
        r = pts[m]
        c, acc = float(r["cost_per_q"]), float(r["acc"])
        pays = r["gain_p2.5"] != "" and float(r["gain_p2.5"]) > 0
        kw = dict(facecolor=COMP, edgecolor="white") if pays else dict(facecolor="white", edgecolor=COMP)
        ax.scatter(c, acc, s=48, zorder=4, lw=1.5, **kw)
        dx, dy, ha = OFFSETS.get(o.title, {}).get(m, (6, 3, "left"))
        ax.annotate(LABEL[m], (c, acc), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    color=INK, fontsize=8)

    for r in v2:
        c, acc = float(r["cost_per_q"]), float(r["acc"])
        pays = float(r["gain_p2.5"]) > 0
        kw = dict(facecolor=CASC, edgecolor="white") if pays else dict(facecolor="white", edgecolor=CASC)
        ax.scatter(c, acc, s=56, marker="D", zorder=5, lw=1.5, **kw)
        lab = r["pair"].replace(">", " → ") + f" ({r['kt_mode'].split()[0].replace('k=', '×')})"
        ax.annotate(lab, (c, acc), xytext=(6, -11), textcoords="offset points", color=INK, fontsize=8)

    ax.scatter([], [], s=48, color=COMP, edgecolor="white", label="composition, 95% CI above frontier")
    ax.scatter([], [], s=48, facecolor="white", edgecolor=COMP, lw=1.5, label="composition, CI includes frontier")
    ax.scatter([], [], s=56, marker="D", color=CASC, edgecolor="white", label="cascade v2 (held-out), CI above")
    ax.scatter([], [], s=56, marker="D", facecolor="white", edgecolor=CASC, lw=1.5,
               label="cascade v2 (held-out), CI includes")
    ax.set_ylim(YMIN, YMAX)
    ax.set_xlim(0.0012, 0.2)
    ax.set_xticks([0.002, 0.005, 0.01, 0.02, 0.05, 0.1])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel("cost per question (USD, log scale)")
    ax.set_ylabel("accuracy (correct / 600)")
    ax.set_title(f"SeqQA: does composition pay? ({o.title})", loc="left", color=INK, fontsize=11)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.06), frameon=False, fontsize=8, labelcolor=INK2)
    fig.tight_layout()
    out = o.prefix.with_name(o.prefix.name + "_frontier.png")
    fig.savefig(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

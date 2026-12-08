"""Per-type active-learning efficiency (exploratory, added 2026-12-08 after all results; not pre-registered).

    python scripts/per_type.py

For each entity type (Property left out: 5 test spans), from the AL result files that already exist:
  - share of training words needed to reach 90/95/98% of that type's own full-data F1 (random, 100%),
    read off the mean curve over seeds 1-10 with the same interpolation as compare_all.py
  - AULC over 5-60% of the words per seed, uncertainty/hybrid minus random, exact two-sided Wilcoxon
    signed-rank test over seeds (same as scipy's exact test when there are no ties or zero differences)
Writes results/per_type.json and results/figures/7_per_type_budget.png. Nothing is retrained.
"""
import itertools, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

_trapz = getattr(np, "trapezoid", None) or np.trapz
ROOT = Path(__file__).resolve().parent.parent
FR = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 0.80, 1.00]
NAMES = ["random", "uncertainty", "hybrid"]
TYPES = ["PhysicalObject", "State", "Process", "Activity"]
SUPPORT = {"PhysicalObject": 401, "State": 74, "Process": 25, "Activity": 177}
TARGETS = (0.90, 0.95, 0.98)


def wilcoxon_exact(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.abs(d))) + 1
    w = min(ranks[d > 0].sum(), ranks[d < 0].sum())
    count = sum(1 for s in itertools.product((0, 1), repeat=n) if sum(r for r, x in zip(range(1, n + 1), s) if x) <= w)
    return min(1.0, 2 * count / 2 ** n)


def load(run_dir):
    tab = {}
    for n in NAMES:
        d = defaultdict(dict)
        for line in open(ROOT / run_dir / f"{n}.jsonl"):
            r = json.loads(line)
            d[r["seed"]][r["frac"]] = (r["budget"], {t: r["test_per_entity"][t]["f1"] for t in TYPES})
        tab[n] = d
    return tab


def analyse(run_dir):
    T = load(run_dir)
    R = T["random"]
    seeds = sorted(set.intersection(*[set(T[n]) for n in NAMES]))

    def curve(n, s, t):
        xs, ys = [], []
        for f in FR:
            src = R if (n != "random" and f in (0.05, 1.00)) else T[n]
            b, v = src[s][f]
            xs.append(b)
            ys.append(v[t])
        return np.array(xs, float), np.array(ys, float)

    def aulc(x, y):
        k = [i for i, f in enumerate(FR) if f <= 0.60]
        return float(_trapz(y[k], x[k]) / (x[k][-1] - x[k][0]))

    def reach(xs, ys, target):
        for i in range(len(xs)):
            if ys[i] >= target:
                if i == 0:
                    return 100 * xs[0] / xs[-1]
                fr = (target - ys[i - 1]) / (ys[i] - ys[i - 1])
                return 100 * (xs[i - 1] + fr * (xs[i] - xs[i - 1])) / xs[-1]
        return None

    out = {"seeds": seeds, "types": {}}
    for t in TYPES:
        cs = {n: [curve(n, s, t) for s in seeds] for n in NAMES}
        mean = {n: (np.mean([c[0] for c in cs[n]], 0), np.mean([c[1] for c in cs[n]], 0)) for n in NAMES}
        ref = float(mean["random"][1][-1])
        A = {n: [aulc(*c) for c in cs[n]] for n in NAMES}
        res = {"support": SUPPORT[t], "full_data_f1": ref,
               "mean_f1": {n: dict(zip([str(f) for f in FR[:-1]], map(float, mean[n][1][:-1]))) for n in NAMES},
               "reach": {str(p): {n: reach(*mean[n], p * ref) for n in NAMES} for p in TARGETS},
               "aulc": A, "tests": {}}
        for a, b in (("uncertainty", "random"), ("hybrid", "random"), ("hybrid", "uncertainty")):
            d = np.array(A[a]) - np.array(A[b])
            res["tests"][f"{a}-{b}"] = {"diff": float(d.mean()), "better": int((d > 0).sum()), "n": len(d),
                                        "p": wilcoxon_exact(A[a], A[b])}
        out["types"][t] = res
    return out


def figure(mac, gpu, path):
    SURF, INK, INK2, GRID = "#fcfcfb", "#1f1f1e", "#6b6a63", "#e6e5e0"
    COL = {"random": "#1f77b4", "uncertainty": "#ff7f0e", "hybrid": "#2ca02c"}   # as in compare_all_curve.png
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(TYPES))[::-1]
    h = 0.26
    for k, n in enumerate(NAMES):
        v = [mac["types"][t]["reach"]["0.95"][n] for t in TYPES]
        bars = a1.barh(y + (1 - k) * h, v, height=h - 0.03, color=COL[n], label=n)
        for b, val in zip(bars, v):
            a1.text(val + 0.5, b.get_y() + b.get_height() / 2, f"{val:.0f}%", va="center", fontsize=8, color=INK2)
    a1.set_yticks(y, [f"{t}\n({SUPPORT[t]} test spans)" for t in TYPES])
    a1.set_xlabel("share of training words needed (%)")
    a1.set_title("Words needed to reach 95% of each type's full-data F1", fontsize=10.5, loc="left")
    a1.xaxis.grid(True, color=GRID)
    a1.set_axisbelow(True)
    a1.legend(frameon=False, fontsize=8.5, loc="lower right")

    for k, n in enumerate(("uncertainty", "hybrid")):
        off = 0.14 if k == 0 else -0.14
        for i, t in enumerate(TYPES):
            d = np.array(mac["types"][t]["aulc"][n]) - np.array(mac["types"][t]["aulc"]["random"])
            a2.scatter(d, np.full(len(d), y[i] + off), s=12, color=COL[n], alpha=0.35, lw=0)
            a2.scatter([d.mean()], [y[i] + off], s=60, color=COL[n], edgecolor="white", lw=1.2, zorder=3,
                       label=f"{n} - random (Mac, mean)" if i == 0 else None)
            g = gpu["types"][t]["tests"][f"{n}-random"]["diff"]
            a2.scatter([g], [y[i] + off], s=55, marker="D", facecolor="none", edgecolor=COL[n], lw=1.3, zorder=3,
                       label=f"{n} - random (GPU, mean)" if i == 0 else None)
            p = mac["types"][t]["tests"][f"{n}-random"]["p"]
            a2.text(0.075, y[i] + off, f"p={p:.3f}", va="center", fontsize=7.5, color=INK2)
    a2.axvline(0, color=INK2, lw=0.8)
    a2.set_yticks(y, TYPES)
    a2.set_xlim(-0.03, 0.09)
    a2.set_xlabel("AULC gain over random (5-60% of words); small dots = seeds")
    a2.set_title("Gain from active learning, per type", fontsize=10.5, loc="left")
    a2.xaxis.grid(True, color=GRID)
    a2.set_axisbelow(True)
    a2.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    a2.text(0.075, y[0] + 0.45, "Mac p", fontsize=7.5, color=INK2, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    mac, gpu = analyse("results"), analyse("results/gpu")
    json.dump({"note": __doc__.strip().splitlines()[0], "mac": mac, "gpu": gpu},
              open(ROOT / "results/per_type.json", "w"), indent=1)
    figure(mac, gpu, ROOT / "results/figures/7_per_type_budget.png")
    for name, res in (("Mac", mac), ("GPU", gpu)):
        print(f"== {name}")
        for t in TYPES:
            r = res["types"][t]
            r95 = " / ".join(f"{r['reach']['0.95'][n]:.1f}%" for n in NAMES)
            u = r["tests"]["uncertainty-random"]
            print(f"{t:15s} full {r['full_data_f1']:.3f}  95%: {r95}  unc-rand AULC {u['diff']:+.4f} "
                  f"({u['better']}/{u['n']}, p={u['p']:.3f})")
    print("wrote results/per_type.json, results/figures/7_per_type_budget.png")

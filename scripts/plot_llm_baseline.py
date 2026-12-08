"""Few-shot LLM baseline against the NER learning curves (descriptive, added 2026-12-08; no new analysis).

    python scripts/plot_llm_baseline.py

Reads results/llm/rq3.json (human-label curves, GPU, mean of seeds 1-10) and results/llm/rq1.json
(LLM span F1 on the 758 train_pool records). The LLMs never saw the test set, so their scores come from
different records than the NER curves: the crossing points are approximate.
Writes results/figures/8_llm_baseline.png and prints where each curve crosses each LLM's F1.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
LLMS = [("gemini-4-carbon", "gemini-4-carbon"), ("claude-opus-5-5", "Claude Opus 5.5"), ("qwen3.8-27b", "qwen3.8-27b")]
curves = json.load(open(ROOT / "results/llm/rq3.json"))["mean_curves"]["human"]
llm = json.load(open(ROOT / "results/llm/rq1.json"))["overall"]


def crossing(frac, f1, target):
    for i in range(1, len(frac)):
        if f1[i] >= target > f1[i - 1]:
            return 100 * (frac[i - 1] + (target - f1[i - 1]) / (f1[i] - f1[i - 1]) * (frac[i] - frac[i - 1]))
    return None


SURF, INK, INK2, GRID = "#fcfcfb", "#1f1f1e", "#6b6a63", "#e6e5e0"
COL = {"random": "#1f77b4", "uncertainty": "#ff7f0e"}
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": GRID, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(8, 4.6))
for key, label in LLMS:
    f, (lo, hi) = llm[key]["f1"], llm[key]["ci95"]
    ax.axhspan(lo, hi, color="#c8702a", alpha=0.10, lw=0)
    ax.axhline(f, color="#c8702a", lw=1.2, ls="--")
    ax.text(101, f, f"{label} (few-shot) {f:.3f}", va="center", fontsize=8.5, color="#8a4a18")
for n in ("random", "uncertainty"):
    fr, f1 = np.array(curves[n]["frac"]), np.array(curves[n]["f1"])
    ax.plot(100 * fr, f1, marker="o", ms=4, lw=2, color=COL[n], label=f"trained NER, {n}")
ax.set_xlim(0, 100)
ax.set_ylim(0.68, 0.90)
ax.set_xlabel("labelled text used to train the NER model (% of training words)")
ax.set_ylabel("micro-F1")
ax.set_title("Few-shot LLMs (no training) vs. the trained NER model", fontsize=11, loc="left")
ax.yaxis.grid(True, color=GRID)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.text(0.01, -0.02, "NER: test set, GPU runs, mean of 10 seeds. LLMs: 758 training-pool records (the test set was never "
         "sent to an LLM), shaded band = 95% CI.", fontsize=7.5, color=INK2)
fig.savefig(ROOT / "results/figures/8_llm_baseline.png", dpi=150, bbox_inches="tight")
for key, label in LLMS:
    f = llm[key]["f1"]
    out = []
    for n in ("random", "uncertainty"):
        c = crossing(curves[n]["frac"], curves[n]["f1"], f)
        out.append(f"{n} {'below first point' if c is None and curves[n]['f1'][0] >= f else ('%.1f%%' % c if c else 'never')}")
    print(f"{label:16s} F1 {f:.3f}: NER overtakes at " + ", ".join(out))
print("wrote results/figures/8_llm_baseline.png")

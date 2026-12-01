"""M against cutoff L: CMU ARCTIC alone (10 speakers) vs pooled with L2-ARCTIC (34 speakers), both models,
all cues transplanted, with the global-statistics probe as the leak reference. Regenerate:
uv run --locked python figs/pooled_vs_arctic.py"""
import csv
from pathlib import Path
from orx_figstyle import BASELINE, PALETTE, WIDE, figure_grid, panel_labels, save, use_style

HERE = Path(__file__).parent
L_GRID = [0.0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
LABELS = ["full", "0.1", "0.2", "0.4", "0.8", "1.6", "3.2"]

def load(path):
    with open(path) as f:
        return {(r["scorer"], r["cues"], float(r["L"])): tuple(float(r[k]) for k in ("mean", "lo", "hi"))
                for r in csv.DictReader(f) if r["variable"] == "M"}

arctic = {"resnet34": load(HERE / "data/resnet34_summary.csv"), "w2vbert": load(HERE / "data/w2vbert_summary.csv")}
pooled = load(HERE / "data/pooled_summary.csv")
use_style()
fig, axes = figure_grid(1, 2, width=WIDE, ratio=0.42, sharey=True)
x = list(range(len(L_GRID)))
for ax, (model, title) in zip(axes, [("resnet34", "ResNet34"), ("w2vbert", "w2v-BERT 2.0")]):
    for data, label, color, marker in [(arctic[model], "CMU ARCTIC, 10 speakers", PALETTE["blue"], "o"),
                                       (pooled, "+ L2-ARCTIC, 34 speakers", PALETTE["orange"], "s")]:
        m = [data[(model, "all", L)] for L in L_GRID]
        ax.plot(x, [v[0] for v in m], marker=marker, ms=3, color=color, label=label)
        ax.fill_between(x, [v[1] for v in m], [v[2] for v in m], color=color, alpha=0.18, lw=0)
    g = [pooled[("global statistics", "all", L)][0] for L in L_GRID]
    ax.plot(x, g, ls="--", color=BASELINE, lw=1, label="global-statistics probe (pooled)")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(x, LABELS)
    ax.set_xlabel(f"cutoff L (s), {title}")
axes[0].set_ylabel("M, all cues (cosine)")
axes[1].legend(fontsize=6, frameon=False, loc="upper right")
panel_labels(axes)
save(fig, str(HERE / "pooled_vs_arctic"))

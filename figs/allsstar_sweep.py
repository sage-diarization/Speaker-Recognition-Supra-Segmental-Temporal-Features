"""ALLSSTAR dense run (131 talkers, 10 donors x 18 sentences per target): donor-direction index M
against cutoff L, compared with the pooled 34-speaker run, plus the probes and the F0-only
corrected index. Intervals are the crossed bootstrap over target speakers and sentences from
dense_analysis.py. Regenerate: uv run --locked python figs/allsstar_sweep.py"""

import csv
from pathlib import Path

from orx_figstyle import BASELINE, PALETTE, WIDE, figure_grid, panel_labels, save, use_style

HERE = Path(__file__).parent
L_GRID = [0.0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
LABELS = ["full", "0.1", "0.2", "0.4", "0.8", "1.6", "3.2"]
MODELS = [("resnet34", "ResNet34", PALETTE["blue"], "o"), ("w2vbert", "w2v-BERT 2.0", PALETTE["orange"], "s")]
PROBES = [("prosody, all timescales", "probe: all timescales", PALETTE["green"], "o"),
          ("prosody, fast (≤0.4 s)", "probe: fast (≤ 0.4 s)", PALETTE["cyan"], "^"),
          ("prosody, slow (≥0.8 s)", "probe: slow (≥ 0.8 s)", PALETTE["purple"], "v"),
          ("global statistics", "probe: global statistics", BASELINE, "D")]


def load_dense():
    """{(scorer, cues, stat, L): (mean, lo, hi)} from the ALLSSTAR dense analysis."""
    out = {}
    with open(HERE / "data/allsstar_dense_results.csv") as f:
        for r in csv.DictReader(f):
            out[(r["scorer"], r["cues"], r["stat"], float(r["L"]))] = tuple(float(r[k]) for k in ("mean", "lo", "hi"))
    return out


def load_pooled():
    """{(scorer, cues, L): (mean, lo, hi)} for the M rows of the pooled 34-speaker run."""
    out = {}
    with open(HERE / "data/pooled_summary.csv") as f:
        for r in csv.DictReader(f):
            if r["variable"] == "M":
                out[(r["scorer"], r["cues"], float(r["L"]))] = tuple(float(r[k]) for k in ("mean", "lo", "hi"))
    return out


dense = load_dense()
pooled = load_pooled()
use_style()
fig, axes = figure_grid(2, 2, width=WIDE, ratio=0.72, sharex=True)
x = list(range(len(L_GRID)))

# top row: both models, all cues transplanted; ALLSSTAR M and similarity-corrected M_exact, pooled M,
# and the global-statistics probe as the leak floor
for ax, (model, name, color, marker) in zip(axes[0], MODELS):
    for stat, ls, lw, alpha, lab in [("M", "-", 1.4, 0.18, "ALLSSTAR, 131 talkers (M)"),
                                      ("M_exact", "--", 1.1, 0.10, r"ALLSSTAR, corrected ($M_{\mathrm{exact}}$)")]:
        v = [dense[(model, "all", stat, L)] for L in L_GRID]
        ax.plot(x, [t[0] for t in v], ls=ls, lw=lw, color=color, marker=marker, ms=3, label=lab)
        ax.fill_between(x, [t[1] for t in v], [t[2] for t in v], color=color, alpha=alpha, lw=0)
    v = [pooled[(model, "all", L)] for L in L_GRID]
    ax.plot(x, [t[0] for t in v], ls=":", lw=1.1, color=color, label="pooled CMU+L2-ARCTIC, 34 speakers")
    g = [dense[("global statistics", "all", "M", L)] for L in L_GRID]
    ax.plot(x, [t[0] for t in g], ls="--", lw=1, color=BASELINE, label="global-statistics probe (leak floor)")
    ax.axhline(0, color="black", lw=0.5)
    ax.legend(fontsize=5.5, frameon=False, loc="upper right")

# bottom left: the prosody probes on ALLSSTAR, all cues
ax = axes[1][0]
for key, name, color, marker in PROBES:
    v = [dense[(key, "all", "M", L)] for L in L_GRID]
    ax.plot(x, [t[0] for t in v], marker=marker, ms=3, color=color, label=name)
    ax.fill_between(x, [t[1] for t in v], [t[2] for t in v], color=color, alpha=0.12, lw=0)
ax.axhline(0, color="black", lw=0.5)
ax.legend(fontsize=5.5, frameon=False, loc="upper right")

# bottom right: both models, F0 only, similarity-corrected
ax = axes[1][1]
for model, name, color, marker in MODELS:
    v = [dense[(model, "f0", "M_exact", L)] for L in L_GRID]
    ax.plot(x, [t[0] for t in v], marker=marker, ms=3, color=color, label=name)
    ax.fill_between(x, [t[1] for t in v], [t[2] for t in v], color=color, alpha=0.18, lw=0)
ax.axhline(0, color="black", lw=0.5)
ax.legend(fontsize=5.5, frameon=False, loc="upper right")

for ax, (_, name, _, _) in zip(axes[0], MODELS):
    ax.set_xlabel(f"cutoff L (s), {name}")
for ax in axes[1]:
    ax.set_xlabel("cutoff L (s)")
axes[0][0].set_ylabel("M, all cues (cosine)")
axes[0][1].set_ylabel("M, all cues (cosine)")
axes[1][0].set_ylabel("M, all cues (probe cosine)")
axes[1][1].set_ylabel(r"$M_{\mathrm{exact}}$, F0 only (cosine)")
for row in axes:
    for ax in row:
        ax.set_xticks(x, LABELS)
panel_labels([ax for row in axes for ax in row])
save(fig, str(HERE / "allsstar_sweep"))

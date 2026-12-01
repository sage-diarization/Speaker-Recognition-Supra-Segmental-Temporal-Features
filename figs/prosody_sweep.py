"""Donor-direction index M against cutoff L for both speaker models and the prosody probes.

Reads the sweep summaries written by doc/run_prosody_sweep.py (copied to figs/data/).
Regenerate: uv run --locked python figs/prosody_sweep.py
"""

import csv
from pathlib import Path

from orx_figstyle import BASELINE, PALETTE, WIDE, figure_grid, panel_labels, save, use_style

HERE = Path(__file__).parent
L_GRID = [0.0, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2]
LABELS = ["full", "0.1", "0.2", "0.4", "0.8", "1.6", "3.2"]


def load(path, scorer_name=None):
    """{(scorer, cues, L): (mean, lo, hi)} for the M rows; the model scorer is renamed."""
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["variable"] != "M":
                continue
            scorer = scorer_name if r["scorer"] in ("resnet34", "w2vbert") and scorer_name else r["scorer"]
            out[(scorer, r["cues"], float(r["L"]))] = tuple(float(r[k]) for k in ("mean", "lo", "hi"))
    return out


resnet = load(HERE / "data/resnet34_summary.csv", "ResNet34")
w2vbert = load(HERE / "data/w2vbert_summary.csv", "w2v-BERT 2.0")
probes = {k: v for k, v in w2vbert.items() if k[0] != "w2v-BERT 2.0"}  # probes ran identically in both runs

models = [("ResNet34", resnet, PALETTE["blue"], "o"), ("w2v-BERT 2.0", w2vbert, PALETTE["orange"], "s")]
probe_lines = [("prosody, all timescales", "probe: all timescales", PALETTE["green"], "o"),
               ("prosody, fast (≤0.4 s)", "probe: fast (≤ 0.4 s)", PALETTE["cyan"], "^"),
               ("prosody, slow (≥0.8 s)", "probe: slow (≥ 0.8 s)", PALETTE["purple"], "v"),
               ("global statistics", "probe: global statistics", BASELINE, "D")]

use_style()
fig, axes = figure_grid(2, 2, width=WIDE, ratio=0.72, sharex=True, sharey="col")
x = list(range(len(L_GRID)))
for row, cues in enumerate(["all", "f0"]):
    ax = axes[row][0]
    for name, data, color, marker in models:
        m = [data[(name, cues, L)] for L in L_GRID]
        ax.plot(x, [v[0] for v in m], marker=marker, ms=3, color=color, label=name)
        ax.fill_between(x, [v[1] for v in m], [v[2] for v in m], color=color, alpha=0.18, lw=0)
    ax = axes[row][1]
    for key, name, color, marker in probe_lines:
        m = [probes[(key, cues, L)] for L in L_GRID]
        ax.plot(x, [v[0] for v in m], marker=marker, ms=3, color=color, label=name)
        ax.fill_between(x, [v[1] for v in m], [v[2] for v in m], color=color, alpha=0.12, lw=0)
for row_axes in axes:
    for ax in row_axes:
        ax.axhline(0, color="black", lw=0.5)
        ax.set_xticks(x, LABELS)
for ax in axes[1]:
    ax.set_xlabel("cutoff L (s)")
axes[0][0].set_ylabel("M, all cues (cosine)")
axes[1][0].set_ylabel("M, F0 only (cosine)")
axes[0][1].set_ylabel("M, all cues (probe cosine)")
axes[1][1].set_ylabel("M, F0 only (probe cosine)")
axes[0][0].legend(loc="upper right", fontsize=6, frameon=False)
axes[0][1].legend(loc="upper right", fontsize=6, frameon=False)
panel_labels([ax for row_axes in axes for ax in row_axes])
save(fig, str(HERE / "prosody_sweep"))

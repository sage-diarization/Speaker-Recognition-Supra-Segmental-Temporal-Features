"""One transplant, step by step: target bdl, donor rms, sentence arctic_a0016, cutoff L = 0.4 s.

Runs the notebook's analysis cells (sections 1-5, no speaker model) to get the contours.
Regenerate (needs CMU ARCTIC in ~/.cache/datasets/cmu_arctic): uv run --locked python figs/transplant_example.py
"""

import json
import os
from pathlib import Path

import numpy as np
from orx_figstyle import PALETTE, BASELINE, WIDE, figure_grid, panel_labels, save, use_style

HERE = Path(__file__).parent
NOTEBOOK = HERE.parent / "doc" / "prosody-transplant-poc.ipynb"
A, B, UTT, L = "bdl", "rms", "arctic_a0016", 0.4

cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
ns = {"display": lambda *a, **k: None}
cwd = os.getcwd()
os.chdir(NOTEBOOK.parent)
for source in cells:
    if "MODEL = " in source:  # stop before the speaker model is loaded
        break
    source = source.replace("from IPython.display import Audio, display", "from IPython.display import Audio")
    # skip the example resyntheses that only feed the audio players
    source = source.replace("\nlisten(", "\n(lambda *a: None)(").replace("    listen(", "    (lambda *a: None)(")
    exec(source, ns)
os.chdir(cwd)

a, b, al = ns["contours"](A, UTT), ns["contours"](B, UTT), ns["align"](A, B, UTT)
p = ns["plan"](A, B, UTT, L)
b_on_a = ns["on_a_axis"](b.lf0, al.g)

ns["plt"].close("all")
use_style()
fig, (ax1, ax2) = figure_grid(1, 2, width=WIDE, ratio=0.36)
ax1.plot(a.t, np.exp(a.lf0), color=PALETTE["blue"], lw=0.9, label=f"target A ({A})")
ax1.plot(a.t, np.exp(b_on_a), color=PALETTE["orange"], lw=0.9, label=f"donor B ({B}), aligned")
ax1.plot(a.t[a.voiced], np.exp(p.lf0[a.voiced]), ".", ms=1.6, color="black", label="transplant (voiced frames)")
ax1.set_yscale("log")
ax1.set_yticks([60, 80, 100, 150], ["60", "80", "100", "150"])
ax1.minorticks_off()
ax1.set(xlabel="time in A's utterance (s)", ylabel="F0 (Hz)")
ax1.legend(fontsize=5.5, frameon=False, loc="lower left")
ax2.plot(a.t, np.exp(al.log_rate), color=BASELINE, lw=0.8, label="B/A local tempo (DTW)")
ax2.plot(a.t, p.stretch, color="black", lw=1.0, label=f"applied duration factor (L = {L} s)")
ax2.axhline(1, color="black", lw=0.4)
ax2.set(xlabel="time in A's utterance (s)", ylabel="relative duration")
ax2.legend(fontsize=5.5, frameon=False, loc="lower left")
panel_labels([ax1, ax2])
save(fig, str(HERE / "transplant_example"))

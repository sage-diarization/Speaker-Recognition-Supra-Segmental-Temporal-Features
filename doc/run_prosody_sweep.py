"""Runs the code cells of doc/prosody-transplant-poc.ipynb as a plain script, without Jupyter:
skips the interactive explorer, prints the tables, and saves every figure plus the sweep's
raw and summarised scores to $OUTPUT_DIR (default doc/prosody-output). Reports its stages and the
donor-direction index M to orx with ::orx:: lines.

Usage: python doc/run_prosody_sweep.py   (PROSODY_MODEL / PROSODY_N_SENT override the notebook's)
"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

NOTEBOOK = Path(__file__).with_name("prosody-transplant-poc.ipynb")
OUT = Path(os.environ.get("OUTPUT_DIR", NOTEBOOK.parent / "prosody-output")).resolve()


def report(**fields):
    print("::orx::", json.dumps(fields), flush=True)


def display(*objects, **_):
    """Stand-in for IPython's display: prints tables, ignores audio players and widgets."""
    for o in objects:
        table = getattr(o, "data", o)  # a pandas Styler holds its DataFrame in .data
        if hasattr(table, "to_string"):
            caption = getattr(o, "caption", None)
            print(f"\n{caption or ''}\n{table.to_string()}\n", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cells = ["".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code"]
    namespace = {"__name__": "__main__", "display": display}
    os.chdir(NOTEBOOK.parent)  # the notebook finds the repository root from its own folder
    n_prepare = next(i for i, c in enumerate(cells) if "records = []" in c) - sum("w_go.on_click" in c for c in cells)
    report(phase="prepare", step=0, of=n_prepare, unit="cells")
    for i, source in enumerate(cells):
        if "w_go.on_click" in source:  # the interactive explorer needs a live Jupyter frontend
            continue
        source = source.replace("from IPython.display import Audio, display", "from IPython.display import Audio")
        if "records = []" in source:
            # The cell prints "<speaker> done (<step> of <of> transplants)" after each target speaker.
            report(phase="sweep", unit="transplants")
        elif "records" in namespace and "summary" in namespace:
            report(phase="plot")
        exec(compile(source, f"{NOTEBOOK.name} code cell {i}", "exec"), namespace)
        for n in plt.get_fignums():
            plt.figure(n).savefig(OUT / f"cell{i:02d}-figure{n}.png", dpi=120, bbox_inches="tight")
        plt.close("all")
        if "records" not in namespace:
            report(step=sum(1 for c in cells[: i + 1] if "w_go.on_click" not in c))

    namespace["sweep"].to_csv(OUT / "sweep.csv", index=False)
    summary = namespace["summary"]
    summary.to_csv(OUT / "summary.csv", index=False)
    # Each model's speaker-pair similarity (cosine between enrollment embeddings), for similarity analyses.
    for name in namespace.get("MODELS", []):
        enrollment = namespace["SCORERS"][name].enrollment
        with open(OUT / f"{name}_pair_similarity.csv", "w") as f:
            f.write("A,B,similarity\n")
            for a, ea in enrollment.items():
                for b, eb in enrollment.items():
                    if a != b:
                        f.write(f"{a},{b},{float(ea @ eb)}\n")
    model = namespace["MODEL"]
    m = summary[summary.variable == "M"]
    for row in m.itertuples():
        report(row=f"M_{row.cues}", m={"scorer": row.scorer, "L": row.L, "M": round(row.mean, 5),
                                      "lo": round(row.lo, 5), "hi": round(row.hi, 5)})
    headline = {}
    extra = [(name, f"M_{name}") for name in namespace.get("MODELS", [model]) if name != model]
    for scorer, key in [(model, "M_model"), *extra, ("prosody, all timescales", "M_probe")]:
        for L, suffix in [(0.0, "full"), (0.4, "04"), (0.8, "08")]:
            sel = m[(m.scorer == scorer) & (m.cues == "all") & (m.L == L)]
            headline[f"{key}_{suffix}"] = round(float(sel["mean"].iloc[0]), 5)
    report(m=headline)
    print(f"outputs in {OUT}")


if __name__ == "__main__":
    main()

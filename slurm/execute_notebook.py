"""Executes a notebook cell by cell for a batch run (see slurm/run-notebook.sh).

Prints each cell's text output to the log, reports progress as ::orx:: lines,
writes the executed notebook next to the input (<name>.executed.ipynb) and
prints it base64-encoded between markers, so it can be recovered from the log.
"""
import base64
import json
import sys
import time

import nbclient
import nbformat

path = sys.argv[1]
nb = nbformat.read(path, as_version=4)
code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
client = nbclient.NotebookClient(nb, timeout=4 * 3600, kernel_name="python3", resources={"metadata": {"path": "."}})


def report(obj):
    print("::orx::", json.dumps(obj), flush=True)


failed = None
report({"phase": "notebook", "step": 0, "of": len(code_cells), "unit": "cells"})
with client.setup_kernel():
    for done, i in enumerate(code_cells, 1):
        t0 = time.time()
        print(f"=== cell {i} ===", flush=True)
        try:
            client.execute_cell(nb.cells[i], i)
        except Exception as e:  # keep the partial notebook
            failed = f"cell {i}: {type(e).__name__}: {e}"
        for out in nb.cells[i].get("outputs", []):
            text = out.get("text") or out.get("data", {}).get("text/plain")
            if text:
                print(text if isinstance(text, str) else "".join(text), flush=True)
        print(f"=== cell {i} done in {time.time() - t0:.1f} s ===", flush=True)
        report({"step": done})
        if failed:
            break

out_path = path.replace(".ipynb", ".executed.ipynb")
nbformat.write(nb, out_path)
print("=====BEGIN EXECUTED NOTEBOOK BASE64=====")
print(base64.b64encode(open(out_path, "rb").read()).decode())
print("=====END EXECUTED NOTEBOOK BASE64=====", flush=True)
if failed:
    sys.exit(f"FAILED at {failed}")

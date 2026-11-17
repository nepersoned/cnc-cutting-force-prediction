"""Execute a notebook locally, saving after every cell (progress is visible and survives interruptions).

python tools/run_nb.py <in.ipynb> <out.ipynb> <workdir> [--upto TEXT]
--upto: stop after the first code cell whose source contains TEXT.
Progress lines: "[cell i/n] 123s" are printed as each code cell finishes.
"""
import os, sys, time
import nbformat
from nbclient import NotebookClient

src, dst, workdir = sys.argv[1:4]
upto = sys.argv[sys.argv.index("--upto") + 1] if "--upto" in sys.argv else None
os.environ.pop("MPLBACKEND", None)                       # keep inline figures

nb = nbformat.read(src, as_version=4)
for c in nb.cells:                                       # pip cell is for Colab only
    if c.cell_type == "code" and c.source.lstrip().startswith("!pip"):
        c.source = "# (local run) " + c.source
if upto:
    cut = next(i for i, c in enumerate(nb.cells) if c.cell_type == "code" and upto in c.source)
    nb.cells = nb.cells[: cut + 1]

n_code = sum(c.cell_type == "code" for c in nb.cells)
t0, done = time.time(), [0]


def on_done(cell, cell_index, execute_reply, **kw):
    done[0] += 1
    first = cell.source.strip().splitlines()[0][:60] if cell.source.strip() else ""
    print(f"[cell {done[0]}/{n_code}] {time.time()-t0:5.0f}s  {first}", flush=True)
    nbformat.write(nb, dst)


client = NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": workdir}}, on_cell_executed=on_done)
try:
    client.execute()
finally:
    nbformat.write(nb, dst)
    errs = [(i, o["ename"], o["evalue"]) for i, c in enumerate(nb.cells) for o in c.get("outputs", []) if o.get("output_type") == "error"]
    print("errors:", errs or "none", "| figures:",
          sum("image/png" in o.get("data", {}) for c in nb.cells for o in c.get("outputs", [])), flush=True)

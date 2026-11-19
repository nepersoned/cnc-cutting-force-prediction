"""Rescale the v2 predictions (written with scale 0.8) to another global scale and zip with the ID header.
python rescale.py 0.7 → submission_v2_s0.7.zip"""
import sys, zipfile, io
import numpy as np, pandas as pd
new = float(sys.argv[1]); f = new / 0.8
out = f"C:/Users/kevin/cnc_work/submission_v2_s{new}.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z, z.open(f"submission_v2_s{new}.csv", "w", force_zip64=True) as dst:
    dst.write(b"ID,target\n")
    for ch in pd.read_csv("C:/Users/kevin/cnc_work/submission_v2.csv", chunksize=5_000_000):
        ch.columns = ["ID", "target"]
        buf = io.StringIO()
        np.savetxt(buf, np.column_stack([ch.ID.to_numpy(), ch.target.to_numpy() * f]), fmt=["%d", "%.4f"], delimiter=",")
        dst.write(buf.getvalue().encode())
print("written", out)

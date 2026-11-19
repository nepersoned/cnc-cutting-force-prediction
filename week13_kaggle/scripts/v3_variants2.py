"""Variants of the v3 (level × physics waveform) submission without rerunning Kaggle.
shape = v3 / (level × 1.1) on gated windows (1 elsewhere); variant = level × shape^k × s.  Writes zips and submits each."""
import io, os, subprocess, zipfile
import numpy as np, pandas as pd
W = "C:/Users/kevin/cnc_work"
LEV = pd.read_parquet(f"{W}/kdata/test_level.parquet"); C = pd.read_csv(f"{W}/kdata/test_counts.csv")
lv, on = [], []
for src in sorted(C.src.unique()):
    for _, r in C[C.src == src].iterrows():
        l = LEV[(LEV.src == src) & (LEV.file_no == r.file_no)].sort_values("win").level.to_numpy()
        win = np.minimum(np.arange(int(r.n_samples)) // 640, len(l) - 1)
        lv.append(l[win].astype(np.float32)); on.append((l > np.quantile(l, 0.3))[win])
lv = np.concatenate(lv); on = np.concatenate(on)
with zipfile.ZipFile("C:/Users/kevin/OneDrive/Desktop/빅모팀플/kaggle/phys_sub/out/submission.zip") as z, z.open("submission.csv") as f:
    v3 = pd.read_csv(f, dtype={"ID": np.int64, "target": np.float32}).target.to_numpy()
assert len(v3) == len(lv) == 80171531
shape = np.where(on, v3 / (lv * 1.1), 1.0).astype(np.float32)
print("shape quantiles (gated):", np.percentile(shape[on], [1, 10, 50, 90, 99]).round(3), flush=True)
for name, s_on, s_off, k in (("E", 1.5, 0.7, 1.0), ("F", 1.3, 0.7, 1.0), ("G", 1.0, 0.7, 0.5)):
    pred = np.where(on, lv * np.power(shape, k) * s_on, lv * s_off)
    out = f"{W}/sub_v3{name}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z, z.open("submission.csv", "w", force_zip64=True) as dst:
        dst.write(b"ID,target\n")
        for a in range(0, len(pred), 5_000_000):
            buf = io.StringIO(); b = min(a + 5_000_000, len(pred))
            np.savetxt(buf, np.column_stack([np.arange(a, b), pred[a:b]]), fmt=["%d", "%.4f"], delimiter=",")
            dst.write(buf.getvalue().encode())
    msg = f"v3{name}: physics^{k} x {s_on} on cut windows, x {s_off} elsewhere"
    r = subprocess.run(["kaggle", "competitions", "submit", "-c", "2026-big-data-modelling", "-f", out, "-m", msg], capture_output=True, text=True)
    print(name, s_on, s_off, k, "submitted:", r.stdout.strip().splitlines()[-1] if r.stdout else r.stderr[-200:], flush=True)

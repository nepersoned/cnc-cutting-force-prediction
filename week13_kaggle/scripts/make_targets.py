"""Per-window (640-sample) targets for the Kaggle per-sample target y = sqrt((Fx²+Fy²+Fz²)/3).
Windows follow the cache convention: within each file_no, samples j → window j // 640 (last partial window dropped).
Saves per source file: targets parquet (file_no, win, wmed, rms, med, Fx/Fy/Fz rms) and y matrix (n_win × 640, float32)."""
import glob, os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
OUT = "C:/Users/kevin/cnc_work"
def wmed(w):
    o = np.argsort(w, 1); s = np.take_along_axis(w, o, 1); cw = np.cumsum(1 / s, 1)
    return s[np.arange(len(s)), (cw < cw[:, -1:] / 2).sum(1)]
for path in sorted(glob.glob("C:/Users/kevin/OneDrive/Desktop/빅모팀플/4000_exp*_merged.parquet")):
    t0 = time.time(); name = os.path.basename(path).replace(".parquet", "")
    pf = pq.ParquetFile(path); buf, rows, Ys = {}, [], []
    cnt = {}
    for b in pf.iter_batches(batch_size=4_000_000, columns=["file_no", "Fx", "Fy", "Fz"]):
        fno = b.column("file_no").to_numpy()
        F = np.column_stack([b.column(c).to_numpy() for c in ("Fx", "Fy", "Fz")]).astype(np.float32)
        for k in pd.unique(fno):
            seg = F[fno == k]
            if k in buf: seg = np.vstack([buf.pop(k), seg])
            n = len(seg) // 640
            if n:
                a = seg[: n * 640].reshape(n, 640, 3).astype(np.float64)
                y = np.sqrt((a ** 2).sum(2) / 3)
                start = cnt.get(k, 0); cnt[k] = start + n
                rows.append(pd.DataFrame({"file_no": k, "win": np.arange(start, start + n), "wmed": wmed(y), "rms": np.sqrt((y ** 2).mean(1)),
                                          "med": np.median(y, 1), "Fx_rms": np.sqrt((a[:, :, 0] ** 2).mean(1)), "Fy_rms": np.sqrt((a[:, :, 1] ** 2).mean(1)),
                                          "Fz_rms": np.sqrt((a[:, :, 2] ** 2).mean(1))}))
                Ys.append(y.astype(np.float32))
            buf[k] = seg[n * 640:]
    pd.concat(rows, ignore_index=True).to_parquet(f"{OUT}/{name}_targets.parquet")
    np.save(f"{OUT}/{name}_y.npy", np.vstack(Ys))
    print(name, sum(len(r) for r in rows), f"{time.time()-t0:.0f}s", flush=True)

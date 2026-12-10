"""Build train_level.parquet for the cnc-resid kernels: per-window cross-ae level predictions
(dir_7to5 = ae5 files with the level from the ae7 model, dir_5to7 the reverse) from collect_dir.py output."""
import numpy as np, pandas as pd
rows = []
for key in ("7to5", "5to7"):
    z = np.load(f"C:/Users/kevin/cnc_work/dir_{key}.npz"); fid = z["fid"].astype(int); L = z["L"]; y = z["y"]
    starts = np.r_[0, np.where(np.diff(fid) != 0)[0] + 1]
    for s, e in zip(starts, np.r_[starts[1:], len(fid)]):
        n = (e - s) // 160
        rows.append(pd.DataFrame({"dir": key, "fid": fid[s], "win": np.arange(n), "L": L[s:e:160][:n],
                                  "ymean": y[s:e].reshape(n, 160).mean(1)}))
pd.concat(rows).to_parquet("train_level.parquet", index=False)

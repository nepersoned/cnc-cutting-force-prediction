"""Feasibility probe: can raw sensor values predict the within-window fluctuation of the per-sample target?
Train ae7 (exp06, exp12) → evaluate ae5 (exp08, exp14) on a subset of files, per-sample MAPE.
Base = true window weighted median (oracle level) so the probe isolates the within-window part:
  if base×ratio-model beats the oracle 49% clearly, the sample-level stage is worth building.
"""
import glob, os, time
import numpy as np, pandas as pd, pyarrow.parquet as pq, lightgbm as lgb
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
SRC = "/kaggle/input/competitions/2026-big-data-modelling/open"
CH = ["ACC_1", "ACC_2", "Spindle_C_R", "Spindle_C_S", "Spindle_C_T", "X_Current_R", "X_Current_S", "X_Current_T",
      "Y_Current_R", "Y_Current_S", "Y_Current_T", "Z_Current_R", "Z_Current_S", "Z_Current_T"]


def wmed(w):
    o = np.argsort(w, 1); s = np.take_along_axis(w, o, 1); cw = np.cumsum(1 / s, 1)
    return s[np.arange(len(s)), (cw < cw[:, -1:] / 2).sum(1)]


def build(path, n_batches):
    import glob as _g
    name = os.path.basename(path).replace(".parquet", "")
    lab = pq.ParquetFile(_g.glob(f"{SRC}/target/{name}_label2.parquet")[0])
    pf = pq.ParquetFile(path); out = []
    lit = lab.iter_batches(batch_size=1_280_000, columns=["rms"])
    for bi, b in enumerate(pf.iter_batches(batch_size=1_280_000, columns=["file_no"] + CH)):
        if bi >= n_batches: break
        yb = next(lit).column("rms").to_numpy().astype(np.float64)
        d = b.to_pandas(); d["y"] = yb; d = d[d.file_no == d.file_no.iloc[0]]
        n = len(d) // 640 * 640; d = d.iloc[:n].reset_index(drop=True)
        y = d.y.to_numpy()
        lvl = np.repeat(wmed(y.reshape(-1, 640)), 640)
        f = {}
        for c in CH:
            x = d[c].to_numpy(np.float64); f[c] = x
            ax = pd.Series(np.abs(x - x.mean()))
            for w in (4, 16, 48):
                f[f"{c}_a{w}"] = ax.rolling(w, min_periods=1).mean().to_numpy()
            f[f"{c}_d1"] = np.r_[0, np.diff(x)]
        F = pd.DataFrame(f)
        for c in CH:                                                          # normalise by window level of the same channel
            F[f"{c}_rel16"] = F[f"{c}_a16"] / (F[f"{c}_a16"].groupby(np.arange(n) // 640).transform("mean") + 1e-9)
        F["phase"] = (np.arange(n) % 48) / 48.0                               # crude tooth phase (133 Hz ≈ 48 samples)
        F["y"], F["lvl"] = y, lvl
        out.append(F)
    return pd.concat(out, ignore_index=True)


tr = pd.concat([build(f"{SRC}/Sensors_train/4000_exp06_S4000_F400_ae7000u_ap3000u_6400Hz_merged.parquet", 6),
                build(f"{SRC}/Sensors_train/4000_exp12_S4000_F400_ae7000u_ap1000u_6400Hz_merged.parquet", 6)], ignore_index=True)
va = pd.concat([build(f"{SRC}/Sensors_train/4000_exp08_S4000_F400_ae5000u_ap3000u_6400Hz_merged.parquet", 4),
                build(f"{SRC}/Sensors_train/4000_exp14_S4000_F400_ae5000u_ap1000u_6400Hz_merged.parquet", 4)], ignore_index=True)
log("train", tr.shape, "valid", va.shape)
X = [c for c in tr.columns if c not in ("y",)]          # lvl (window level) is an input now
mape = lambda y, p: np.mean(np.abs(p - y) / y) * 100
print("oracle window level MAPE (valid):", round(mape(va.y, va.lvl), 2), flush=True)
s = np.random.RandomState(0).rand(len(tr)) < 0.35
for name, extra in (("mape objective", dict(objective="mape")),
                    ("l1 + weight 1/y", dict(objective="regression_l1"))):
    w = None if extra["objective"] == "mape" else 1 / tr.y[s].to_numpy()
    m = lgb.train(dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.7, bagging_fraction=0.7,
                       bagging_freq=1, verbose=-1, num_threads=os.cpu_count(), metric="mape", **extra),
                  lgb.Dataset(tr.loc[s, X], tr.y[s], weight=w), 1500,
                  valid_sets=[lgb.Dataset(va[X], va.y)], callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)])
    p = m.predict(va[X], num_iteration=m.best_iteration)
    print(f"{name}: sample model MAPE {mape(va.y, p):.2f}%  (trees {m.best_iteration})", flush=True)
    imp = pd.Series(m.feature_importance("gain"), index=X).sort_values(ascending=False)
    print("  top:", imp.head(10).round(0).to_dict(), flush=True)
log("done")

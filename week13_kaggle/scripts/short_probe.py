"""Feasibility of shorter prediction blocks (32 samples = 5 ms) on top of the 0.1 s model.
Subset: first N batches of each train file. Two-way (ae7→ae5, ae5→ae7). Per-sample MAPE vs the 0.1 s model on the same samples."""
import os, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.argv = [sys.argv[0], "lib"]
exec(open("C:/Users/kevin/cnc_work/model_v1.py", encoding="utf-8").read().split('df = load_train()')[0])
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
SRC = "C:/Users/kevin/OneDrive/Desktop/빅모팀플"
B = 32; NB = 640 // B
CH = ["ACC_1", "ACC_2", "Spindle_C_R", "Spindle_C_S", "Spindle_C_T", "X_Current_R", "X_Current_S", "X_Current_T", "Y_Current_R", "Y_Current_S", "Y_Current_T"]

# 0.1 s model predictions (trained per direction) for every train window
df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
FEATS = LOGS + S + ["log_ae", "log_ap", "log_layer"]
P = {}
for a_tr, a_va in ((7, 5), (5, 7)):
    tr, va = df[df.ae == a_tr], df[df.ae == a_va]
    f = ridge_fit(tr[FEATS].to_numpy(np.float64), np.log(tr.wmed.to_numpy()), 1e5)
    P[a_tr] = pd.Series(f(df[FEATS].to_numpy(np.float64)), index=df.index)   # model trained on ae=a_tr, applied to all
log("window models done")


def wmed(w):
    o = np.argsort(w, 1); s = np.take_along_axis(w, o, 1); cw = np.cumsum(1 / s, 1)
    return s[np.arange(len(s)), (cw < cw[:, -1:] / 2).sum(1)]


def blocks(name, n_batches=3):
    """block features for the first files of a source; aligned to cache windows (file_no, win)"""
    pf = pq.ParquetFile(f"{SRC}/{name}.parquet"); out = []; seen = {}
    for bi, b in enumerate(pf.iter_batches(batch_size=1_280_000, columns=["file_no", "Fx", "Fy", "Fz"] + CH + ["Z_Current_R", "Z_Current_S", "Z_Current_T"])):
        if bi >= n_batches: break
        d = b.to_pandas(); k = d.file_no.iloc[0]; d = d[d.file_no == k]
        if k in seen: continue                                   # keep it simple: first batch of a file only starts at win 0
        seen[k] = 1
        n = len(d) // 640 * 640; d = d.iloc[:n]
        y = np.sqrt((d[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3).reshape(-1, B)
        f = {"file_no": k, "win": np.repeat(np.arange(n // 640), NB), "blk": np.tile(np.arange(NB), n // 640), "wmed_b": wmed(y)}
        z3 = np.sqrt(sum(d[f"Z_Current_{p}"].to_numpy(np.float64) ** 2 for p in "RST"))
        for c, x in [(c, d[c].to_numpy(np.float64)) for c in CH] + [("Z3p", z3)]:
            xb = x.reshape(-1, B); xw = x.reshape(-1, 640)
            rb, sb = np.sqrt((xb ** 2).mean(1)), xb.std(1)
            rw = np.repeat(np.sqrt((xw ** 2).mean(1)), NB); sw = np.repeat(xw.std(1), NB)
            f[f"lb_{c}_rms"], f[f"lb_{c}_std"] = np.log(rb + 1e-6), np.log(sb + 1e-6)
            f[f"rel_{c}_rms"], f[f"rel_{c}_std"] = np.log((rb + 1e-6) / (rw + 1e-6)), np.log((sb + 1e-6) / (sw + 1e-6))
        out.append((pd.DataFrame(f), y))
    D = pd.concat([o[0] for o in out], ignore_index=True); Y = np.vstack([o[1] for o in out])
    cond, ae, ap = cond_of(name)
    return D.assign(src=name, ae=ae), Y


parts = {}
for f in sorted(os.listdir(W)):
    if f.endswith("_targets.parquet"):
        name = f.replace("_targets.parquet", ""); parts[name] = blocks(name); log(name, len(parts[name][0]))
key = df.set_index(["src", "file_no", "win"]).index
for name, (D, Y) in parts.items():
    idx = pd.MultiIndex.from_arrays([D.src, D.file_no, D.win])
    pos = key.get_indexer(idx); assert (pos >= 0).all()
    for a in (7, 5): D[f"lw{a}"] = P[a].to_numpy()[pos]
BF = [c for c in parts[next(iter(parts))][0].columns if c.startswith(("lb_", "rel_"))]
mape = lambda Y, c: np.mean(np.abs(c[:, None] - Y) / Y) * 100
for a_tr, a_va in ((7, 5), (5, 7)):
    TR = [parts[n] for n in parts if parts[n][0].ae.iloc[0] == a_tr]; VA = [parts[n] for n in parts if parts[n][0].ae.iloc[0] == a_va]
    Dt = pd.concat([d for d, _ in TR], ignore_index=True); Dv = pd.concat([d for d, _ in VA], ignore_index=True); Yv = np.vstack([y for _, y in VA])
    lw = f"lw{a_tr}"
    REL = [c for c in BF if c.startswith("rel_")]
    base_v = Dv[lw].to_numpy()
    res = {sc: mape(Yv, np.exp(base_v) * sc) for sc in (0.6, 0.7, 0.8, 0.9, 1.0)}
    print(f"{a_tr}->{a_va} {'0.1s 모델 그대로':30s} " + " ".join(f"s{k}:{v:.2f}" for k, v in res.items()), flush=True)
    off_t = np.log(Dt.wmed_b.to_numpy()) - Dt[lw].to_numpy()          # target: block / window-level prediction (log)
    for alpha in (1e2, 1e4, 1e6):
        fr = ridge_fit(Dt[REL].to_numpy(np.float64), off_t, alpha)
        corr = fr(Dv[REL].to_numpy(np.float64)) - off_t.mean()        # remove the training mean offset (level stays with the 0.1 s model)
        for k in (0.5, 1.0):
            p = np.exp(base_v + k * corr)
            res = {sc: mape(Yv, p * sc) for sc in (0.6, 0.7, 0.8, 0.9, 1.0)}
            print(f"{a_tr}->{a_va} {f'고정 기준 + 상대 보정 a={alpha:g} k={k}':30s} " + " ".join(f"s{k_}:{v:.2f}" for k_, v in res.items()), flush=True)
    print(f"{a_tr}->{a_va} oracle block wmed: {mape(Yv, np.concatenate([wmed(y.reshape(-1, B)) for _, y in VA])):.2f}", flush=True)

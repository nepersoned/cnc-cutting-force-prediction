"""Collect per-sample (subsampled) arrays for both cross-ae directions, Kaggle-like:
level trained on one ae (v2 ridge), physics params fitted on that ae, applied to all files of the other ae.
Saves y, level, shape(g/gm), level-quantile-in-file, gated flag, file id."""
import json, sys, time
import numpy as np, pandas as pd, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
sys.argv = [sys.argv[0], "lib"]
exec(open("C:/Users/kevin/cnc_work/model_v1.py", encoding="utf-8").read().split('df = load_train()')[0])
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
FS = 6400; GRIDN = 360; TH = np.linspace(0, 2 * np.pi, GRIDN, endpoint=False)
SRC = "C:/Users/kevin/OneDrive/Desktop/빅모팀플"
df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
FEATS = LOGS + S + ["log_ae", "log_ap", "log_layer"]
PP = json.load(open(f"{W}/phys_params.json"))
sos = butter(4, [58, 75], btype="band", fs=FS, output="sos")

def template(P, ae):
    D_, m_, b_, r_, eps_, sig_, d1, d3 = P
    arc = np.arccos(np.clip(1 - 2 * ae / D_, -1, 1)); st, ex = np.pi - arc, np.pi
    g = np.zeros(GRIDN)
    for j, amp in ((0, 1.0), (1, r_)):
        th = np.mod(TH + j * np.pi, 2 * np.pi); inc = (th >= st) & (th <= ex)
        g += np.where(inc, amp * (np.clip(np.sin(th), 0, None) ** m_ + b_), 0.0)
    g = np.maximum(g, 0) + eps_
    k = np.exp(-0.5 * (np.minimum(np.arange(GRIDN), GRIDN - np.arange(GRIDN)) * 2 * np.pi / GRIDN / sig_) ** 2)
    return np.maximum(np.real(np.fft.ifft(np.fft.fft(g) * np.fft.fft(k / k.sum()))), 1e-4)

for a_tr, a_te in ((7, 5), (5, 7)):
    tr = df[df.ae == a_tr]
    f = ridge_fit(tr[FEATS].to_numpy(np.float64), np.log(tr.wmed.to_numpy()), 1e5)
    te = df[df.ae == a_te].copy(); te["level"] = np.exp(f(te[FEATS].to_numpy(np.float64)))
    P = PP[str(a_tr)]
    out = {k: [] for k in ("y", "L", "sh", "q", "fid", "ph")}
    fid = 0
    for src in sorted(te.src.unique()):
        _, ae, ap = cond_of(src); T = template(P, ae); delta = P[6] if ap == 1 else P[7]
        t = pq.read_table(f"{SRC}/{src}.parquet", columns=["file_no", "Fx", "Fy", "Fz", "ACC_1"])
        fno = t.column("file_no").to_numpy(); a1 = t.column("ACC_1").to_numpy().astype(np.float64)
        F = np.column_stack([t.column(c).to_numpy() for c in ("Fx", "Fy", "Fz")]).astype(np.float64); del t
        starts = np.r_[0, np.where(np.diff(fno) != 0)[0] + 1, len(fno)]
        for s_, e_ in zip(starts[:-1], starts[1:]):
            k_ = fno[s_]
            W_ = te[(te.src == src) & (te.file_no == k_)].sort_values("win")
            if len(W_) == 0: continue
            n_use = len(W_) * 640
            y = np.sqrt((F[s_:s_ + n_use] ** 2).sum(1) / 3)
            u = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, a1[s_:e_]))))[:n_use]
            ph = np.empty(n_use); tt = np.arange(3200)
            for a in range(0, n_use, 3200):
                seg = u[a:a + 3200]; c = np.polyfit(tt[:len(seg)], seg, 1); ph[a:a + len(seg)] = np.polyval(c, tt[:len(seg)])
            phm = np.mod(ph + delta, 2 * np.pi)
            g = T[(phm / (2 * np.pi) * GRIDN).astype(int) % GRIDN]
            win = np.arange(n_use) // 640
            gm = (np.bincount(win, g) / np.bincount(win))[win]
            lw = W_.level.to_numpy(); qw = (np.argsort(np.argsort(lw)) + 0.5) / len(lw)
            sub = slice(None, None, 4)
            out["y"].append(y[sub]); out["L"].append(lw[win][sub]); out["sh"].append((g / gm)[sub])
            out["q"].append(qw[win][sub]); out["fid"].append(np.full(len(y[sub]), fid)); out["ph"].append(phm[sub]); fid += 1
        log(a_tr, "->", a_te, src[5:10], "files", fid)
    np.savez(f"{W}/dir_{a_tr}to{a_te}.npz", **{k: np.concatenate(v).astype(np.float32) for k, v in out.items()})
log("done")

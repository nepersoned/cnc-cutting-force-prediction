"""Kaggle-like replication on training data: everything trained on ae=7 only, applied to ALL files of ae=5 (exp08, exp14),
exactly as the v3 Kaggle kernel does (level per window, ACC_1 phase over the whole file, physics template, gate q0.3).
Reports per-sample MAPE for level-only and level × waveform^k × s, split by TRUE cutting / idle windows and per file."""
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
tr = df[df.ae == 7]
f = ridge_fit(tr[FEATS].to_numpy(np.float64), np.log(tr.wmed.to_numpy()), 1e5)
te = df[df.ae == 5].copy(); te["level"] = np.exp(f(te[FEATS].to_numpy(np.float64)))
# true cutting label per window (same rule as model_v2: valley of log wmed per condition)
te["cut"] = 0
for c, g in te.groupby("cond"):
    lw = np.log(g.wmed); thr = np.exp((np.percentile(lw, 15) + np.percentile(lw, 85)) / 2); te.loc[g.index, "cut"] = (g.wmed > thr).astype(int)
P = json.load(open(f"{W}/phys_params.json"))["7"]; D_, m_, b_, r_, eps_, sig_, d1, d3 = P


def template(ae):
    arc = np.arccos(np.clip(1 - 2 * ae / D_, -1, 1)); st, ex = np.pi - arc, np.pi
    g = np.zeros(GRIDN)
    for j, amp in ((0, 1.0), (1, r_)):
        th = np.mod(TH + j * np.pi, 2 * np.pi); inc = (th >= st) & (th <= ex)
        g += np.where(inc, amp * (np.clip(np.sin(th), 0, None) ** m_ + b_), 0.0)
    g = np.maximum(g, 0) + eps_
    k = np.exp(-0.5 * (np.minimum(np.arange(GRIDN), GRIDN - np.arange(GRIDN)) * 2 * np.pi / GRIDN / sig_) ** 2)
    return np.maximum(np.real(np.fft.ifft(np.fft.fft(g) * np.fft.fft(k / k.sum()))), 1e-4)


sos = butter(4, [58, 75], btype="band", fs=FS, output="sos")
ON_S = (1.0, 1.4, 1.8, 2.2, 2.6, 3.0, 3.5); OFF_S = (0.6, 0.8, 1.0, 1.2, 1.4); KS = (0.0, 0.5, 1.0)
EON = {(s, k): [0.0, 0] for s in ON_S for k in KS}; EOFF = {s: [0.0, 0] for s in OFF_S}
perfile = []
for src in sorted(te.src.unique()):
    _, ae, ap = cond_of(src); T = template(ae); delta = d1 if ap == 1 else d3
    t = pq.read_table(f"{SRC}/{src}.parquet", columns=["file_no", "Fx", "Fy", "Fz", "ACC_1"])
    fno = t.column("file_no").to_numpy(); a1 = t.column("ACC_1").to_numpy().astype(np.float64)
    F = np.column_stack([t.column(c).to_numpy() for c in ("Fx", "Fy", "Fz")]).astype(np.float64); del t
    starts = np.r_[0, np.where(np.diff(fno) != 0)[0] + 1, len(fno)]
    for s_, e_ in zip(starts[:-1], starts[1:]):
        k_ = fno[s_]; n = e_ - s_
        W_ = te[(te.src == src) & (te.file_no == k_)].sort_values("win")
        if len(W_) == 0: continue
        nw = len(W_); n_use = nw * 640
        y = np.sqrt((F[s_:s_ + n_use] ** 2).sum(1) / 3)
        u = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, a1[s_:e_]))))[:n_use]
        ph = np.empty(n_use); tt = np.arange(3200)
        for a in range(0, n_use, 3200):
            seg = u[a:a + 3200]; c = np.polyfit(tt[:len(seg)], seg, 1); ph[a:a + len(seg)] = np.polyval(c, tt[:len(seg)])
        g = T[(np.mod(ph + delta, 2 * np.pi) / (2 * np.pi) * GRIDN).astype(int) % GRIDN]
        win = np.arange(n_use) // 640
        gm = (np.bincount(win, g) / np.bincount(win))[win]
        lw = W_.level.to_numpy(); on = (lw > np.quantile(lw, 0.3))[win]
        shape = np.where(on, g / gm, 1.0)
        cutw = W_.cut.to_numpy()[win].astype(bool)
        sub = slice(None, None, 4)
        yy, LL, sh, cw = y[sub], lw[win][sub], shape[sub], cutw[sub]
        row = dict(src=src[5:10], file=int(k_), cut_frac=round(W_.cut.mean(), 3), gate_on_idle=round(on[~cutw].mean(), 3) if (~cutw).any() else np.nan)
        og = on[sub]
        for s in ON_S:
            for k in KS:
                e = np.abs(LL[og] * sh[og] ** k * s - yy[og]) / yy[og]; EON[(s, k)][0] += e.sum(); EON[(s, k)][1] += og.sum()
        for s in OFF_S:
            e = np.abs(LL[~og] * s - yy[~og]) / yy[~og]; EOFF[s][0] += e.sum(); EOFF[s][1] += (~og).sum()
        log(src[5:10], int(k_))
n_on = EON[(1.0, 0.0)][1]; n_off = EOFF[1.0][1]
bo = min(EOFF, key=lambda s: EOFF[s][0] / EOFF[s][1]); off_m = EOFF[bo][0] / EOFF[bo][1]
print(f"gate-off windows: best scale {bo} -> MAPE {off_m*100:.2f} (share {n_off/(n_on+n_off):.2f})")
for k in KS:
    vals = {s: EON[(s, k)][0] / EON[(s, k)][1] for s in ON_S}; b = min(vals, key=vals.get)
    tot = (vals[b] * n_on + off_m * n_off) / (n_on + n_off)
    print(f"gate-on, waveform^{k}: " + " ".join(f"s{s}:{v*100:.1f}" for s, v in vals.items()) + f" | best {b} -> ALL {tot*100:.2f}")

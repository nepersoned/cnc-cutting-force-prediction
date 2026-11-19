"""Kaggle v1: window-level (0.1 s) prediction of the MAPE-optimal level (1/y-weighted median), broadcast to samples.

python model_v1.py validate   → train ae7 (exp06, exp12) → evaluate ae5 (exp08, exp14) with per-sample MAPE
python model_v1.py final      → train on all 4 conditions, predict test windows (needs test_win640.parquet)
Two-stage log-Ridge: stage 1 predicts log axis RMS (Fx, Fy, Fz), stage 2 predicts log weighted median.
"""
import glob, os, re, sys, time
import numpy as np, pandas as pd

W = "C:/Users/kevin/cnc_work"; CACHE = "C:/Users/kevin/OneDrive/Desktop/빅모팀플/cache"
MODE = sys.argv[1]
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
PPL = {7: 19, 5: 27, 3: 45}                      # passes per layer (from the competition description)


def cond_of(name):
    m = re.search(r"(exp\d+)_S\d+_F\d+_ae(\d+)u_ap(\d+)u", name)
    return m.group(1), int(m.group(2)) / 1000, int(m.group(3)) / 1000


def add_feats(d):
    for st in ("rms", "std"):
        d[f"Z_Current_3p_{st}"] = np.sqrt(sum(d[f"Z_Current_{p}_{st}"].astype(np.float64) ** 2 for p in "RST"))
    d["log_ae"], d["log_ap"] = np.log(d.ae), np.log(d.ap)
    d["layer"] = d.cum_pass / d.ae.round().astype(int).map(PPL)
    d["log_layer"] = np.log(d.layer)
    S = [c for c in d.columns if c.endswith(("_mean", "_std", "_rms", "_p2p")) and not c.startswith(("Fx", "Fy", "Fz", "Fres", "Spindle_V", "SOUND1", "Z_Current_R", "Z_Current_S", "Z_Current_T"))]
    for c in S:
        if c.endswith(("_rms", "_std", "_p2p")):
            d[f"log_{c}"] = np.log(d[c].astype(np.float64).clip(lower=1e-6))
    return d, S


def load_train():
    frames = []
    for f in sorted(glob.glob(f"{CACHE}/4000_exp*_win640.parquet")):
        name = os.path.basename(f).replace("_win640.parquet", "")
        d = pd.read_parquet(f); d["win"] = d.groupby("file_no").cumcount()
        tg = pd.read_parquet(f"{W}/{name}_targets.parquet")
        assert len(tg) == len(d), (name, len(tg), len(d))
        d = d.drop(columns=[c for c in ("Fx_rms", "Fy_rms", "Fz_rms") if c in d]).merge(tg, on=["file_no", "win"], validate="1:1")
        cond, ae, ap = cond_of(name); d = d.assign(cond=cond, ae=ae, ap=ap, src=name)
        d["y_row"] = np.arange(len(d))            # row in the y matrix
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def ridge_fit(X, t, alpha):
    mu, sd = X.mean(0), X.std(0) + 1e-12; Z = (X - mu) / sd; tm = t.mean()
    w = np.linalg.solve(Z.T @ Z + alpha * np.eye(Z.shape[1]), Z.T @ (t - tm))
    return lambda X2: ((X2 - mu) / sd) @ w + tm


def sample_mape(df_part, pred):
    """exact per-sample MAPE: each window's prediction against its 640 samples"""
    tot, n = 0.0, 0
    for src, g in df_part.groupby("src"):
        Y = np.load(f"{W}/{src}_y.npy", mmap_mode="r")
        idx = g.y_row.to_numpy(); p = pred[g.index.to_numpy() - df_part.index[0]] if False else pred[df_part.index.get_indexer(g.index)]
        for s in range(0, len(idx), 20000):
            y = np.asarray(Y[idx[s:s + 20000]], dtype=np.float64); c = p[s:s + 20000, None]
            tot += (np.abs(c - y) / y).sum(); n += y.size
    return tot / n * 100


df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
log("train windows", df.shape, "sensors feats", len(S))

FEATSETS = {
    "A 센서 log + 조건 log": LOGS + ["log_ae", "log_ap"],
    "B A + 원값": LOGS + S + ["log_ae", "log_ap"],
    "C B + log 누적층": LOGS + S + ["log_ae", "log_ap", "log_layer"],
}

if MODE == "validate":
    tr = df[df.ae == 7].reset_index(drop=True); va = df[df.ae == 5].reset_index(drop=True)
    print("oracle (true weighted median) MAPE on ae5:", round(sample_mape(va, va.wmed.to_numpy()), 2))
    res = []
    for fname, feats in FEATSETS.items():
        Xtr, Xva = tr[feats].to_numpy(np.float64), va[feats].to_numpy(np.float64)
        for alpha in (1.0, 100.0, 10000.0):
            # one-stage: log weighted median
            f1 = ridge_fit(Xtr, np.log(tr.wmed.to_numpy()), alpha); p1 = np.exp(f1(Xva))
            # two-stage: axis RMS first (option 2)
            ax_tr, ax_va = [], []
            for a in ("Fx_rms", "Fy_rms", "Fz_rms"):
                fa = ridge_fit(Xtr, np.log(tr[a].clip(lower=1e-3).to_numpy()), alpha)
                ax_tr.append(fa(Xtr)); ax_va.append(fa(Xva))
            X2tr, X2va = np.column_stack([Xtr] + ax_tr), np.column_stack([Xva] + ax_va)
            f2 = ridge_fit(X2tr, np.log(tr.wmed.to_numpy()), alpha); p2 = np.exp(f2(X2va))
            for name, p in (("1단계", p1), ("2단계(축별 RMS 변수)", p2)):
                m = sample_mape(va, p)
                res.append(dict(feats=fname, alpha=alpha, model=name, MAPE=m))
                log(f"{fname:22s} a={alpha:<7g} {name:18s} sample MAPE {m:7.2f}%")
    pd.DataFrame(res).to_csv(f"{W}/v1_validate.csv", index=False)

if MODE == "final":
    FEATS, ALPHA = FEATSETS["C B + log 누적층"], 10000.0
    # 1) global MAPE scale factor from the ae7 → ae5 validation
    tr = df[df.ae == 7].reset_index(drop=True); va = df[df.ae == 5].reset_index(drop=True)
    f = ridge_fit(tr[FEATS].to_numpy(np.float64), np.log(tr.wmed.to_numpy()), ALPHA); pv = np.exp(f(va[FEATS].to_numpy(np.float64)))
    scores = {s: sample_mape(va, pv * s) for s in (0.8, 0.9, 1.0, 1.1, 1.2)}
    SCALE = min(scores, key=scores.get); log("scale search", {k: round(v, 2) for k, v in scores.items()}, "→", SCALE)
    # 2) train on all 4 conditions
    f = ridge_fit(df[FEATS].to_numpy(np.float64), np.log(df.wmed.to_numpy()), ALPHA)
    # 3) test windows
    T = pd.read_parquet("C:/Users/kevin/OneDrive/Desktop/빅모팀플/kaggle/testfeat/out/test_win640.parquet")
    parts = []
    for src, g in T.groupby("src", sort=True):
        cond, ae, ap = cond_of(src); g = g.assign(ae=ae, ap=ap, cum_pass=g.file_no.astype(float))
        parts.append(g)
    T = pd.concat(parts); T, _ = add_feats(T)
    T["pred"] = np.exp(f(T[FEATS].to_numpy(np.float64))) * SCALE
    log("test windows", T.shape, "pred quantiles", np.percentile(T.pred, [1, 25, 50, 75, 99]).round(2))
    # 4) expand to samples in file order (sorted source file, then file order inside it); tail samples use last window
    C = pd.read_csv("C:/Users/kevin/OneDrive/Desktop/빅모팀플/kaggle/testfeat/out/test_counts.csv")
    out = []
    for src in sorted(C.src.unique()):
        for _, r in C[C.src == src].iterrows():
            p = T[(T.src == src) & (T.file_no == r.file_no)].sort_values("win").pred.to_numpy()
            v = np.repeat(p, 640); v = np.concatenate([v, np.full(int(r.n_samples) - len(v), p[-1])])
            out.append(v.astype(np.float32))
    pred = np.concatenate(out); log("samples", len(pred))
    assert len(pred) == 80171531, len(pred)
    with open(f"{W}/submission_v1.csv", "w", newline="") as fh:
        fh.write(",target\n")
        ids = np.arange(len(pred))
        for s in range(0, len(pred), 5_000_000):
            np.savetxt(fh, np.column_stack([ids[s:s + 5_000_000], pred[s:s + 5_000_000]]), fmt=["%d", "%.4f"], delimiter=",")
    log("written submission_v1.csv")

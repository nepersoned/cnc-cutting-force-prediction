"""Level-dependent scale: choose a separate multiplier per predicted-level bin.
Honest check: scales are fitted on one direction (ae7→ae5) and evaluated on the other (ae5→ae7), and vice versa."""
import sys, time
import numpy as np, pandas as pd
sys.argv = [sys.argv[0], "lib"]
exec(open("C:/Users/kevin/cnc_work/model_v1.py", encoding="utf-8").read().split('df = load_train()')[0])
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
df = load_train(); df, S = add_feats(df)
LOGS = [f"log_{c}" for c in S if c.endswith(("_rms", "_std", "_p2p"))]
FEATS = LOGS + S + ["log_ae", "log_ap", "log_layer"]
EDGES = [0, 5, 15, 50, 150, 1e9]                       # predicted level bins [N]
SC = np.round(np.arange(0.4, 1.31, 0.05), 2)


def mape_parts(va, pred):
    """per-window sum of |c·s - y|/y for each candidate scale s → (n_win, len(SC)) and samples per window"""
    out = np.zeros((len(va), len(SC)))
    for src, g in va.groupby("src"):
        Y = np.load(f"{W}/{src}_y.npy", mmap_mode="r"); ii = va.index.get_indexer(g.index); rows = g.y_row.to_numpy()
        for s in range(0, len(rows), 20000):
            y = np.asarray(Y[rows[s:s + 20000]], dtype=np.float64); c = pred[ii[s:s + 20000]]
            for j, sc in enumerate(SC):
                out[ii[s:s + 20000], j] = (np.abs(c[:, None] * sc - y) / y).sum(1)
    return out


D = {}
for a_tr, a_va in ((7, 5), (5, 7)):
    tr, va = df[df.ae == a_tr].reset_index(drop=True), df[df.ae == a_va].reset_index(drop=True)
    p = np.exp(ridge_fit(tr[FEATS].to_numpy(np.float64), np.log(tr.wmed.to_numpy()), 1e5)(va[FEATS].to_numpy(np.float64)))
    D[(a_tr, a_va)] = (p, mape_parts(va, p), np.digitize(p, EDGES) - 1)
    log(f"{a_tr}->{a_va} done; windows per bin", np.bincount(D[(a_tr, a_va)][2], minlength=5).tolist())

N = lambda key: 640 * len(D[key][0])
for key, other in (((7, 5), (5, 7)), ((5, 7), (7, 5))):
    p, M, b = D[key]
    glob_best = SC[M.sum(0).argmin()]
    per_bin = [SC[M[b == k].sum(0).argmin()] if (b == k).any() else glob_best for k in range(5)]
    # evaluate on the other direction
    p2, M2, b2 = D[other]
    j_glob = list(SC).index(0.8)
    m_glob = M2[:, j_glob].sum() / N(other) * 100
    m_bin = sum(M2[b2 == k, list(SC).index(per_bin[k])].sum() for k in range(5)) / N(other) * 100
    m_own_best = M2.sum(0).min() / N(other) * 100
    print(f"fit on {key} → bin scales {dict(zip(['<5', '5-15', '15-50', '50-150', '>150'], per_bin))} (global best {glob_best})")
    print(f"   eval on {other}: global 0.8 {m_glob:.2f}% | bin scales {m_bin:.2f}% | (oracle single scale {m_own_best:.2f}%)")
    print(f"   per-bin MAPE on {other} with 0.8:", [round(M2[b2 == k, j_glob].sum() / max(1, 640 * (b2 == k).sum()) * 100, 1) for k in range(5)])

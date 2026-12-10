"""Waveform-shape ceiling: per-phase-bin MAPE-optimal multipliers h(bin) fitted jointly with per-window level
ON THE TARGET ITSELF (oracle), per condition and per file; then transfer h from the source ae (same ap) with/without
the best circular phase shift. Waveform only on gated windows (q>0.3), level-only elsewhere."""
import numpy as np
W = "C:/Users/kevin/cnc_work"; NB = 36
SUB = 8
def _load(k):
    z = dict(np.load(f"{W}/dir_{k}.npz")); n = len(z["y"]); rng = np.random.default_rng(0)
    # keep exactly 20 random samples per 160-sample window (stride 32 would alias with the 96-sample revolution)
    base = np.arange(0, n, 160); pick = np.sort(rng.random((len(base), 160)).argsort(1)[:, :160 // SUB], 1)
    idx = (base[:, None] + pick).ravel(); return {a: v[idx] for a, v in z.items()}
D = {k: _load(k) for k in ("7to5", "5to7")}
def gwmed(g, r, w, n):
    """weighted median of r per group g (0..n-1), weights w (vectorized)"""
    o = np.lexsort((r, g)); g2, r2, w2 = g[o], r[o], w[o]
    cw = np.cumsum(w2); start = np.searchsorted(g2, np.arange(n)); end = np.r_[start[1:], len(g2)]
    base = np.r_[0, cw][start]; tot = cw[np.maximum(end - 1, 0)] - base
    frac = (cw - base[g2]) / np.where(tot[g2] > 0, tot[g2], 1)
    idx = np.where(frac >= 0.5)[0]; ug, first = np.unique(g2[idx], return_index=True)
    out = np.ones(n); out[ug] = r2[idx[first]]
    return out
def mape(y, p): return float(np.mean(np.abs(p - y) / y) * 100)
# file -> condition: fid ranges, cond = which src; recover from known counts: 7to5 = exp08 (11 files) then exp14; 5to7 = exp06 (12) then exp12
SPLIT = {"7to5": 11, "5to7": 12}   # first src file count (from collect log)
AP = {"7to5": (3, 1), "5to7": (3, 1)}  # exp08/exp06 are ap3, exp14/exp12 are ap1
for key, d in D.items():
    fid = d["fid"].astype(int); d["cond"] = np.where(fid < SPLIT[key], 0, 1)   # 0 = ap3, 1 = ap1
    wg = np.zeros(len(fid), int); pos = 0
    for f in range(fid.max() + 1):
        m = np.where(fid == f)[0]; wg[m] = pos + np.arange(len(m)) // (160 // SUB); pos += len(m) // (160 // SUB)
    d["wg"] = wg; d["nw"] = pos; d["bin"] = (d["ph"] / (2 * np.pi) * NB).astype(int) % NB
    d["on"] = d["q"] > 0.3

def fit(d, group, ngroup, h0=None, iters=6):
    """alternate: window level L (wmed of y/h) and h per (group, bin) on gated samples"""
    y = d["y"].astype(np.float64); on = d["on"]; gb = group * NB + d["bin"]
    h = np.ones(ngroup * NB) if h0 is None else h0.copy()
    for _ in range(iters):
        hs = np.where(on, h[gb], 1.0)
        L = gwmed(d["wg"], y / hs, hs / y, d["nw"])
        r = y / L[d["wg"]]; hh = gwmed(gb[on], r[on], 1 / r[on], ngroup * NB); h = hh / np.median(hh)
    hs = np.where(on, h[gb], 1.0); L = gwmed(d["wg"], y / hs, hs / y, d["nw"])
    return h, mape(y, L[d["wg"]] * hs)
def level_only(d):
    y = d["y"].astype(np.float64); L = gwmed(d["wg"], y, 1 / y, d["nw"]); return mape(y, L[d["wg"]])
def apply_h(d, h_cond):
    """level re-fitted (oracle) for a GIVEN shape h per cond (no shape fitting)"""
    y = d["y"].astype(np.float64); hs = np.where(d["on"], h_cond[d["cond"] * NB + d["bin"]], 1.0)
    L = gwmed(d["wg"], y / hs, hs / y, d["nw"]); return mape(y, L[d["wg"]] * hs)

H = {}
for key, d in D.items():
    lo = level_only(d)
    hc, mc = fit(d, d["cond"], 2); H[key] = hc
    hf, mf = fit(d, d["fid"].astype(int), int(d["fid"].max()) + 1)
    print(f"{key} target: level-only {lo:.2f} | oracle shape per condition {mc:.2f} | per file {mf:.2f}", flush=True)
    for c in (0, 1): print("   cond", c, "h:", np.round(hc[c * NB:(c + 1) * NB], 2).tolist())

print("\n== transfer shape from the other ae (same ap), oracle level")
for src, tgt in (("5to7", "7to5"), ("7to5", "5to7")):
    h = H[src]; res = {"no shift": apply_h(D[tgt], h)}
    best = []
    for c in (0, 1):   # conditions are disjoint samples -> shifts are separable
        sc = []
        for sh_ in range(NB):
            hh = h.copy(); hh[c * NB:(c + 1) * NB] = np.roll(h[c * NB:(c + 1) * NB], sh_); sc.append((apply_h(D[tgt], hh), sh_))
        best.append(min(sc)[1]); print(f"   {tgt} cond{c} best shift {best[-1]*10} deg", flush=True)
    hh = np.concatenate([np.roll(h[:NB], best[0]), np.roll(h[NB:], best[1])])
    best = (apply_h(D[tgt], hh), best[0] * 10, best[1] * 10)
    print(f"{tgt}: no shift {res['no shift']:.2f} | best shift {best[0]:.2f} at {best[1]},{best[2]} deg", flush=True)

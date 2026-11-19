"""Refined mechanistic waveform. Template on a 360-point phase grid:
  per tooth j: in engagement arc → (sin θ)^m + b ; tooth 2 scaled by r ; floor ε ; circular Gaussian blur σ.
  Engagement arc from ae and tool diameter D (down milling assumed from the first fit; up tested too).
  Phase reference δ per ap (ap is known for test).
Fits: (1) leave-one-ae-out transfer (fit on ae7 → test ae5, and back), (2) joint fit on both ae (final parameters)."""
import glob, re, time, json
import numpy as np, pyarrow.parquet as pq
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.optimize import minimize
FS = 6400; t0 = time.time()
log = lambda *a: print(f"[{time.time()-t0:5.0f}s]", *a, flush=True)
bp = lambda x, lo, hi: sosfiltfilt(butter(4, [lo, hi], btype="band", fs=FS, output="sos"), x)
SC = np.exp(np.linspace(np.log(0.08), np.log(2.5), 30))
GRIDN = 360; TH = np.linspace(0, 2 * np.pi, GRIDN, endpoint=False)


def load(f):
    d = pq.ParquetFile(f).read_row_groups([1, 2, 3], columns=["file_no", "Fx", "Fy", "Fz", "ACC_1"]).to_pandas()
    k = d.file_no.iloc[0]; g = d[d.file_no == k]; n = len(g) // 3200 * 3200; g = g.iloc[:n]
    y = np.sqrt((g[["Fx", "Fy", "Fz"]].to_numpy(np.float64) ** 2).sum(1) / 3)
    u = np.unwrap(np.angle(hilbert(bp(g.ACC_1.to_numpy(np.float64), 58, 75))))
    t = np.arange(3200); ph = np.empty_like(u)
    for s in range(0, n, 3200):
        a, b = np.polyfit(t, u[s:s + 3200], 1); ph[s:s + 3200] = a * t + b
    L = np.repeat(y.reshape(-1, 640).mean(1), 640); cut = L > np.percentile(L, 60)
    idx = np.where(cut)[0][::15]
    w = np.unique(np.repeat(np.arange(n // 640), 640)[idx], return_inverse=True)[1]
    return dict(y=y[idx], ph=np.mod(ph[idx], 2 * np.pi), L=L[idx], w=w)


DATA = {}
for f in sorted(glob.glob("C:/Users/kevin/OneDrive/Desktop/빅모팀플/4000_exp*_merged.parquet")):
    ae, ap = (int(v) / 1000 for v in re.search(r"ae(\d+)u_ap(\d+)u", f).groups())
    DATA[(ae, ap)] = load(f)
log("loaded", {k: len(v["y"]) for k, v in DATA.items()})


def template(ae, D, m, b, r, eps, sig, mode):
    arc = np.arccos(np.clip(1 - 2 * ae / D, -1, 1))
    st, ex = (0.0, arc) if mode == "up" else (np.pi - arc, np.pi)
    g = np.zeros(GRIDN)
    for j, amp in ((0, 1.0), (1, r)):
        th = np.mod(TH + j * np.pi, 2 * np.pi)
        inc = (th >= st) & (th <= ex)
        g += np.where(inc, amp * (np.clip(np.sin(th), 0, None) ** m + b), 0.0)
    g = np.maximum(g, 0) + eps
    if sig > 1e-3:                                                   # circular Gaussian blur
        k = np.exp(-0.5 * (np.minimum(np.arange(GRIDN), GRIDN - np.arange(GRIDN)) * 2 * np.pi / GRIDN / sig) ** 2)
        g = np.real(np.fft.ifft(np.fft.fft(g) * np.fft.fft(k / k.sum())))
    return np.maximum(g, 1e-4)


def score(key, P, mode, scale=None):
    D, m, b, r, eps, sig, d1, d3 = P
    dd = DATA[key]; delta = d1 if key[1] == 1 else d3
    T = template(key[0], D, m, b, r, eps, sig, mode)
    g = T[(np.mod(dd["ph"] + delta, 2 * np.pi) / (2 * np.pi) * GRIDN).astype(int) % GRIDN]
    p = dd["L"] * g / (np.bincount(dd["w"], g) / np.bincount(dd["w"]))[dd["w"]]
    sc = SC if scale is None else [scale]
    return min(np.mean(np.abs(p * k - dd["y"]) / dd["y"]) for k in sc) * 100


def level_only(key):
    dd = DATA[key]; return min(np.mean(np.abs(dd["L"] * k - dd["y"]) / dd["y"]) for k in SC) * 100


def fit(keys, mode):
    obj = lambda P: np.mean([score(k, P, mode) for k in keys])
    best, bp_ = 1e9, None
    for D in (10, 12, 14, 16, 20):                                  # coarse start
        for dl in np.linspace(0, 2 * np.pi, 24, endpoint=False):
            P = [D, 1.0, 0.0, 0.8, 0.08, 0.05, dl, dl]; v = obj(P)
            if v < best: best, bp_ = v, P
    bnd = [(7.2, 40), (0.3, 3), (0, 1), (0.4, 1.6), (0.005, 0.5), (0, 0.6), (-10, 20), (-10, 20)]
    clipP = lambda P: [min(max(p, lo), hi) for p, (lo, hi) in zip(P, bnd)]
    res = minimize(lambda P: obj(clipP(P)), bp_, method="Nelder-Mead", options=dict(maxiter=600, xatol=1e-3, fatol=1e-3))
    return clipP(res.x), res.fun


fmt = lambda P: f"D={P[0]:.1f} m={P[1]:.2f} b={P[2]:.2f} r={P[3]:.2f} ε={P[4]:.3f} σ={np.degrees(P[5]):.0f}° δ1={np.degrees(P[6])%360:.0f}° δ3={np.degrees(P[7])%360:.0f}°"
out = {}
for mode in ("down", "up"):
    for a_tr, a_te in ((7, 5), (5, 7)):
        P, v = fit([k for k in DATA if k[0] == a_tr], mode)
        log(f"[{mode}] fit ae{a_tr}: {fmt(P)} train {v:.2f}")
        for k in [k for k in DATA if k[0] == a_te]:
            log(f"      → ae{k[0]:.0f} ap{k[1]:.0f}: physics {score(k, P, mode):.2f} | level only {level_only(k):.2f}")
    P, v = fit(list(DATA), mode)
    log(f"[{mode}] JOINT fit: {fmt(P)} mean {v:.2f} | " + " ".join(f"ae{k[0]:.0f}ap{k[1]:.0f}:{score(k, P, mode):.1f}/{level_only(k):.1f}" for k in DATA))
    out[mode] = dict(P=[float(x) for x in P], score=float(v))
json.dump(out, open("C:/Users/kevin/cnc_work/mech2_params.json", "w"), indent=1)
log("saved mech2_params.json")

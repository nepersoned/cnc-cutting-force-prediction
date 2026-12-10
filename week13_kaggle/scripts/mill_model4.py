"""Altintas-type mechanistic milling model (2 flutes, helix, axial slices, down milling), fitted to rotation-synchronous
in-plane |Fxy| and |Fz| waveforms (normalised). Fit on source ae, predict target ae shape, evaluate MAPE (oracle level)."""
import json, numpy as np
from scipy.optimize import least_squares
src = open("C:/Users/kevin/cnc_work/tf_val.py", encoding="utf-8").read().split("for key, a_te in")[0].replace("sync_train.npz", "sync_train2.npz")
exec(src)
NZ = 24; TH = (np.arange(NBS) + 0.5) / NBS * 2 * np.pi
FREQ = np.fft.rfftfreq(NBS, 1 / 6400)
def resp(fn, zeta):
    x = FREQ / max(fn, 1.0); return 1 / (1 - x ** 2 + 2j * zeta * x)
def model(p, ae, ap, dyn=None):
    phi0, D, beta, kr, ka, et, er, ea, r = p
    D = abs(D); st = np.pi - np.arccos(np.clip(1 - 2 * ae / D, -1, 1))
    z = (np.arange(NZ) + 0.5) / NZ * ap
    lag = 2 * np.tan(beta) * z / D                                          # NZ
    Fx = np.zeros(NBS); Fy = np.zeros(NBS); Fz = np.zeros(NBS)
    for j, cf in ((0, 1.0), (1, r)):
        ph = np.mod(TH[:, None] + phi0 + j * np.pi - lag[None, :], 2 * np.pi)   # NBS × NZ
        on = (ph >= st) & (ph <= np.pi)
        h = cf * np.sin(ph) * on
        Ft = (h + et * on); Fr = (kr * h + er * on); Fa = (ka * h + ea * on)
        Fx += (-Ft * np.cos(ph) - Fr * np.sin(ph)).sum(1); Fy += (Ft * np.sin(ph) - Fr * np.cos(ph)).sum(1); Fz += Fa.sum(1)
    if dyn is not None:
        fn, zeta, mix = dyn; Hr = 1 + abs(mix) * (resp(fn, abs(zeta)) - 1)
        Fx, Fy, Fz = (np.fft.irfft(np.fft.rfft(v) * Hr, n=NBS) for v in (Fx, Fy, Fz))
    return np.sqrt(Fx ** 2 + Fy ** 2), np.abs(Fz)
COND = [(a, p) for a in (5, 7) for p in (1, 3)]
TGT = {}
for a, p in COND:
    idx = np.where((ae_f == a) & (ap_f == p))[0]
    sxy = np.sqrt(SA[idx, 0] ** 2 + SA[idx, 1] ** 2); sz = np.abs(SA[idx, 2]); norm = SA[idx, 10].mean(1, keepdims=True)
    TGT[(a, p)] = ((sxy / norm).mean(0), (sz / norm).mean(0))
HM1 = np.load(f'{W}/sync_train.npz', allow_pickle=True)['H']
YT = {}
for a, p in COND:
    idx = np.where((ae_f == a) & (ap_f == p))[0]; YT[(a, p)] = np.exp(np.log(HM1[idx] / HM1[idx].mean(1, keepdims=True)).mean(0))
def ycurve(q, a, ap_):
    mxy, mz = model(q[:9], a, ap_, q[10:13]); y = np.sqrt((mxy ** 2 + mz ** 2) / 3); y = y / max(y.mean(), 1e-9)
    y = y + abs(q[9]); return y / y.mean()
def resid(q, conds):
    return np.concatenate([np.log(ycurve(q, a, ap_)) - np.log(YT[(a, ap_)]) for a, ap_ in conds])
def fit(conds):
    best = None
    for phi0 in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        for D, fn0 in ((10, 800), (13, 1200), (17, 1800), (13, 2500)):
            x0 = [phi0, D, np.radians(30), 0.4, 0.3, 0.2, 0.2, 0.1, 0.8, 0.5, fn0, 0.1, 1.0]
            try:
                r = least_squares(resid, x0, args=(conds,), bounds=([-10, 7.2, 0, -2, -2, -2, -2, -2, 0, 0, 200, 0.01, 0], [20, 60, 1.3, 3, 3, 3, 3, 3, 1.5, 3, 3100, 1.0, 1.5]), max_nfev=400)
            except Exception as e: continue
            if best is None or r.cost < best.cost: best = r
    return best
def shape_curve(p, ae, ap):
    return ycurve(np.array(p), ae, ap)
FITS = {}
for name, conds in (("ae7", [(7, 1), (7, 3)]), ("ae5", [(5, 1), (5, 3)]), ("joint", COND)):
    r = fit(conds); FITS[name] = r.x.tolist()
    p = r.x; print(f"fit {name}: phi0 {np.degrees(p[0])%360:.0f}° D {abs(p[1]):.1f} helix {np.degrees(p[2]):.0f}° kr {p[3]:.2f} ka {p[4]:.2f} edge {p[5]:.2f},{p[6]:.2f},{p[7]:.2f} runout {p[8]:.2f} floor {abs(p[9]):.2f} fn {p[10]:.0f}Hz zeta {p[11]:.2f} mix {p[12]:.2f} | rms {np.sqrt(2*r.cost/len(r.fun)):.3f}", flush=True)
json.dump(FITS, open(f"{W}/mill_params4.json", "w"))
for key, a_te in (("7to5", 5), ("5to7", 7)):
    tgt = np.where(ae_f == a_te)[0]; srcname = "ae7" if a_te == 5 else "ae5"; out = []
    for nm in (srcname, "ae%d" % a_te, "joint"):
        p = np.array(FITS[nm]); sh = {j: shape_curve(p, a_te, ap_f[i]) for j, i in enumerate(tgt)}
        out.append(f"{nm}-fit: " + "/".join(f"{eval_shapes(key, sh, kk):.1f}" for kk in (0.75, 1.0, 1.25, 1.5)))
    print(key, "mechanistic shape (k .75/1/1.25/1.5):", " | ".join(out), flush=True)

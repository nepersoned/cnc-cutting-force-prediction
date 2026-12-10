"""Generic test submission builder. Shapes: 'G' = physics shape^0.5 (from v3), 'M:<json>:<key>' = mechanistic ae3 shape.
Each variant: [name, shape, k, son15, soff15, son18, soff18]  (exp15 = ap1, exp18 = ap3)."""
import io, json, subprocess, sys, zipfile, time
import numpy as np, pandas as pd
W = "C:/Users/kevin/cnc_work"; t0 = time.time()
exec(open(f"{W}/v3_variants.py", encoding="utf-8").read().split("assert len")[0])     # lv, on, v3
gshape = np.where(on, v3 / (lv * 1.1), 1.0).astype(np.float32); del v3
C = pd.read_csv(f"{W}/kdata/test_counts.csv")
exp15 = np.concatenate([np.full(int(n), "exp15" in s_, bool) for s_, n in zip(C.src, C.n_samples)])
ap = np.where(exp15, 1, 3)
wid = np.concatenate([np.minimum(np.arange(int(n)) // 640, int(nw) - 1) + off for n, nw, off in zip(C.n_samples, C.n_windows, np.r_[0, np.cumsum(C.n_windows)[:-1]])])
NBS = 96; NZ = 24; TH = (np.arange(NBS) + 0.5) / NBS * 2 * np.pi
m4 = open(f"{W}/mill_model4.py", encoding="utf-8").read()
exec("FREQ = " + m4.split("FREQ = ")[1].split("COND = [")[0])
def ycurve(q, a, ap_):
    mxy, mz = model(q[:9], a, ap_, q[10:13]); y = np.sqrt((mxy ** 2 + mz ** 2) / 3); y = y / max(y.mean(), 1e-9)
    y = y + abs(q[9]); return y / y.mean()
rb = None
def get_shape(spec):
    global rb
    if spec == "G": return gshape, 1.0
    _, js, key = spec.split(":")
    if rb is None: rb = (np.load(f"{W}/kphase/test_phase_u8.npy").astype(np.int32) * NBS // 256) % NBS
    P = np.array(json.load(open(f"{W}/{js}"))[key]); sh = np.empty(len(rb), np.float32)
    for a in (1, 3):
        m = ap == a; sh[m] = ycurve(P, 3.0, float(a))[rb[m]]
    return sh, None
def write_submit(pred, name, msg):
    out = f"{W}/sub_{name}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z, z.open("submission.csv", "w", force_zip64=True) as dst:
        dst.write(b"ID,target\n")
        for a in range(0, len(pred), 5_000_000):
            buf = io.StringIO(); b = min(a + 5_000_000, len(pred))
            np.savetxt(buf, np.column_stack([np.arange(a, b), pred[a:b]]), fmt=["%d", "%.4f"], delimiter=","); dst.write(buf.getvalue().encode())
    r = subprocess.run(["kaggle", "competitions", "submit", "-c", "2026-big-data-modelling", "-f", out, "-m", msg], capture_output=True, text=True)
    print(name, "submitted:", (r.stdout.strip().splitlines() or [r.stderr[-200:]])[-1], f"{time.time()-t0:.0f}s", flush=True)
for name, spec, k, son15, soff15, son18, soff18 in json.loads(sys.argv[1]):
    sh, _ = get_shape(spec)
    kk = np.where(exp15, k[0], k[1]).astype(np.float32) if isinstance(k, list) else k
    t = np.where(on, sh, 1.0) ** kk
    if spec != "G": t = np.where(on, t / (np.bincount(wid, t) / np.bincount(wid))[wid], 1.0)
    son = np.where(exp15, son15, son18); soff = np.where(exp15, soff15, soff18)
    write_submit(np.where(on, lv * t * son, lv * soff).astype(np.float32), name, f"{name}: {spec} ^{k} on {son15}/{son18} off {soff15}/{soff18} (exp15/exp18)")

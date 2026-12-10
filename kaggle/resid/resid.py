"""Physics-residual sequence model.
pred = G * exp(r),  G = window level (log-Ridge, cross-ae for train) x physics waveform^0.5 (cutting windows only)
r    = dilated 1D CNN on window-normalised raw sensors + rotation phase + G parts, trained with MAPE.
Stage 1: cross-ae validation (7->5 and 5->7) against G with the same best-scale search.
Stage 2: train on all 60 files, predict test, write submission + per-sample arrays."""
import glob, json, os, time, math
import numpy as np, pandas as pd, pyarrow.parquet as pq, torch, torch.nn as nn
from scipy.signal import butter, sosfiltfilt, hilbert
t0 = time.time(); log = lambda *a: print(f"[{time.time()-t0:6.0f}s]", *a, flush=True)
SRC = "/kaggle/input/competitions/2026-big-data-modelling/open"
find = lambda pat: glob.glob(f"/kaggle/input/**/{pat}", recursive=True)
TL = pd.read_parquet(find("train_level.parquet")[0]); LEV = pd.read_parquet(find("test_level.parquet")[0])
PP = json.load(open(find("phys_params.json")[0]))
FS = 6400; GRIDN = 360; TH = np.linspace(0, 2 * np.pi, GRIDN, endpoint=False); ST = 2; K = 0.5
CH = ["ACC_1", "ACC_2", "Spindle_C_R", "Spindle_C_S", "Spindle_C_T", "X_Current_R", "X_Current_S", "X_Current_T",
      "Y_Current_R", "Y_Current_S", "Y_Current_T", "Z_Current_R", "Z_Current_S", "Z_Current_T"]
dev = "cuda" if torch.cuda.is_available() else "cpu"; log("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "")
sos = butter(4, [58, 75], btype="band", fs=FS, output="sos")


def cond(src):
    ae = int(src.split("_ae")[1][:4]) / 1000; ap = int(src.split("_ap")[1][:4]) / 1000; return ae, ap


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


def phase(acc):
    u = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, acc)))); n = len(u); ph = np.empty(n); tt = np.arange(3200)
    for a in range(0, n, 3200):
        seg = u[a:a + 3200]; c = np.polyfit(tt[:len(seg)], seg, 1); ph[a:a + len(seg)] = np.polyval(c, tt[:len(seg)])
    return ph


def build_file(X, acc, Lw, P, ae, ap, n_use):
    """X: (n, 14) raw sensors of one file; returns full-res G (n_use,), on (n_use,), stride-ST features (C, m)."""
    T = template(P, ae); delta = P[6] if ap == 1 else P[7]
    ph = np.mod(phase(acc)[:n_use] + delta, 2 * np.pi)
    win = np.minimum(np.arange(n_use) // 640, len(Lw) - 1); cnt = np.bincount(win)
    g = T[(ph / (2 * np.pi) * GRIDN).astype(int) % GRIDN]; sh = g / (np.bincount(win, g) / cnt)[win]
    q = (np.argsort(np.argsort(Lw)) + 0.5) / len(Lw); on = (q > 0.3)[win]
    G = Lw[win] * np.where(on, sh ** K, 1.0)
    X = X[:n_use].astype(np.float64); f = []
    lz = np.log(Lw); lz = (lz - lz.mean()) / (lz.std() + 1e-9)
    for c in range(X.shape[1]):
        x = X[:, c]; mu = np.bincount(win, x) / cnt; xc = x - mu[win]
        rms = np.sqrt(np.bincount(win, xc * xc) / cnt) + 1e-6
        f.append(np.clip(xc / rms[win], -8, 8)); lr = np.log(rms); f.append(((lr - lr.mean()) / (lr.std() + 1e-9))[win])
    for h in (1, 2, 3, 4): f += [np.cos(h * ph), np.sin(h * ph)]
    f += [np.log(sh), on.astype(float), np.full(n_use, 1.0 if ap == 3 else -1.0), lz[win]]
    F = np.stack(f)[:, ::ST].astype(np.float16)
    return G.astype(np.float32), on, F


def load_train():
    """All 60 train files in collect_dir order; dir '7to5' = ae5 files with level from ae7 model (and vice versa)."""
    files = []
    for key, a_te, a_tr in (("7to5", 5, 7), ("5to7", 7, 5)):
        tl = TL[TL.dir == key]; fid = 0
        for path in sorted(glob.glob(f"{SRC}/Sensors_train/*ae{a_te}000u*.parquet")):
            name = os.path.basename(path).replace(".parquet", ""); ae, ap = cond(name)
            t = pq.read_table(path, columns=["file_no"] + CH); fno = t.column("file_no").to_numpy()
            X = np.column_stack([t.column(c).to_numpy() for c in CH]).astype(np.float32); del t
            y = pq.read_table(f"{SRC}/target/{name}_label2.parquet", columns=["rms"]).column("rms").to_numpy().astype(np.float32)
            assert len(y) == len(X)
            starts = np.r_[0, np.where(np.diff(fno) != 0)[0] + 1, len(fno)]
            for s, e in zip(starts[:-1], starts[1:]):
                w = tl[tl.fid == fid].sort_values("win"); Lw = w.L.to_numpy().astype(np.float64); n_use = len(Lw) * 640
                G, on, F = build_file(X[s:e], X[s:e, 0], Lw, PP[str(a_tr)], ae, ap, n_use)
                yy = y[s:s + n_use]
                chk = np.corrcoef(yy[::4][:len(Lw) * 160].reshape(-1, 160).mean(1), w.ymean.to_numpy())[0, 1]
                files.append(dict(key=key, ap=ap, G=G[::ST].copy(), on=on[::ST].copy(), F=F, y=yy[::ST].copy()))
                fid += 1
            log(key, name[5:10], "files", fid, f"align corr {chk:.4f}")
            del X, y
    return files


class Block(nn.Module):
    def __init__(s, c, d):
        super().__init__(); s.c1 = nn.Conv1d(c, c, 5, padding=2 * d, dilation=d); s.c2 = nn.Conv1d(c, c, 1); s.n = nn.GroupNorm(8, c)
    def forward(s, x): return x + s.c2(nn.functional.gelu(s.c1(s.n(x))))


class Net(nn.Module):
    def __init__(s, cin, c=96):
        super().__init__(); s.inp = nn.Conv1d(cin, c, 1)
        s.body = nn.Sequential(*[Block(c, d) for d in (1, 2, 4, 8, 16, 32, 1, 4, 16)])
        s.out = nn.Conv1d(c, 1, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x): return 1.5 * torch.tanh(s.out(s.body(s.inp(x)))[:, 0] / 1.5)


SEG = 1920; CTX = 640; WN = 640 // ST   # 320 stride-2 samples per 0.1 s window


def train(files, steps, seed=0):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    cin = files[0]["F"].shape[0]; net = Net(cin).to(dev); opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    lens = np.array([f["y"].shape[0] for f in files], float); p = lens / lens.sum(); B = 48; run = 0
    for it in range(steps):
        idx = rng.choice(len(files), B, p=p); xs, gs, ys = [], [], []
        for i in idx:
            f = files[i]; a = int(rng.integers(0, (f["y"].shape[0] - SEG) // WN)) * WN
            xs.append(f["F"][:, a:a + SEG]); gs.append(f["G"][a:a + SEG]); ys.append(f["y"][a:a + SEG])
        x = torch.from_numpy(np.stack(xs)).to(dev).float(); g = torch.from_numpy(np.stack(gs)).to(dev); y = torch.from_numpy(np.stack(ys)).to(dev)
        r = net(x).view(B, -1, WN); r = (r - r.mean(-1, keepdim=True)).view(B, -1); pred = g * torch.exp(r)
        m = (y > 0).float()[:, CTX // 2:-CTX // 2]
        loss = ((pred - y).abs() / y.clamp(min=0.5))[:, CTX // 2:-CTX // 2]; loss = (loss * m).sum() / m.sum()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        run = 0.98 * run + 0.02 * loss.item()
        if it % 500 == 0 or it == steps - 1: log(f"  step {it} loss {run / (1 - 0.98 ** (it + 1)):.4f}")
    return net


@torch.no_grad()
def infer(net, F):
    net.eval(); m = F.shape[1]; out = np.empty(m, np.float32); CH_ = WN * 50
    for a in range(0, m, CH_):
        lo = max(0, a - CTX); hi = min(m, a + CH_ + CTX)
        r = net(torch.from_numpy(F[None, :, lo:hi].astype(np.float32)).to(dev))[0].cpu().numpy()
        out[a:min(m, a + CH_)] = r[a - lo:a - lo + min(CH_, m - a)]
    net.train(); w = np.arange(m) // WN; return out - (np.bincount(w, out) / np.bincount(w))[w]   # shape-only: zero log-mean per window


def mape(y, p): return float(np.mean(np.abs(p - y) / y) * 100)


def best_scaled(y, p, on):
    tot = 0
    for o in (True, False):
        k = on == o
        if k.sum(): tot += min(mape(y[k], p[k] * s) for s in np.arange(0.3, 2.5, 0.05)) * k.sum()
    return tot / len(y)


files = load_train(); log("loaded", len(files), "files", sum(f["y"].shape[0] for f in files), "samples (stride 2)")
STEPS = int(os.environ.get("STEPS", "6000"))
for tr_key, te_key in (("5to7", "7to5"), ("7to5", "5to7")):
    net = train([f for f in files if f["key"] == tr_key], STEPS)
    for ap in (3, 1):
        te = [f for f in files if f["key"] == te_key and f["ap"] == ap]
        y = np.concatenate([f["y"] for f in te]).astype(np.float64); G = np.concatenate([f["G"] for f in te]).astype(np.float64)
        on = np.concatenate([f["on"] for f in te]); r = np.concatenate([infer(net, f["F"]) for f in te])
        ok = y > 0; y, G, on, r = y[ok], G[ok], on[ok], r[ok]; M = G * np.exp(r)
        log(f"VAL train ae{tr_key[0]} -> ae{te_key[-1]} ap{ap}: G raw {mape(y, G):.2f} best {best_scaled(y, G, on):.2f} | "
            f"resid raw {mape(y, M):.2f} best {best_scaled(y, M, on):.2f} | r mean {r.mean():.3f} sd {r.std():.3f}")
    del net; torch.cuda.empty_cache()

if os.environ.get("VAL_ONLY", "0") == "1": raise SystemExit
net = train(files, int(STEPS * 1.5)); del files
P = PP["joint"]; preds, Gs, ons, e15 = [], [], [], []
for path in sorted(glob.glob(f"{SRC}/Sensors_test/*.parquet")):
    name = os.path.basename(path).replace(".parquet", ""); ae, ap = cond(name); lev = LEV[LEV.src == name]
    t = pq.read_table(path, columns=["file_no"] + CH); fno = t.column("file_no").to_numpy()
    X = np.column_stack([t.column(c).to_numpy() for c in CH]).astype(np.float32); del t
    starts = np.r_[0, np.where(np.diff(fno) != 0)[0] + 1, len(fno)]
    for s, e in zip(starts[:-1], starts[1:]):
        Lw = lev[lev.file_no == fno[s]].sort_values("win").level.to_numpy().astype(np.float64); n = e - s
        G, on, F = build_file(X[s:e], X[s:e, 0], Lw, P, ae, ap, n)
        r = np.repeat(infer(net, F), ST)[:n]
        preds.append((G * np.exp(r)).astype(np.float32)); Gs.append(G); ons.append(on); e15.append(np.full(n, "exp15" in name))
        log("test", name[5:10], fno[s], n, f"r mean {r.mean():.3f}")
    del X
pred = np.concatenate(preds); Gt = np.concatenate(Gs); on = np.concatenate(ons); e15 = np.concatenate(e15)
assert len(pred) == 80171531
son = np.where(e15, 1.0, 0.85); soff = np.where(e15, 0.7, 0.55); pred = (pred * np.where(on, son, soff)).astype(np.float32)
np.save("/kaggle/working/pred_resid.npy", pred); np.save("/kaggle/working/G.npy", Gt); np.save("/kaggle/working/on.npy", on); np.save("/kaggle/working/e15.npy", e15)
with open("/kaggle/working/submission.csv", "w") as fh:
    fh.write("ID,target\n")
    for s in range(0, len(pred), 5_000_000):
        np.savetxt(fh, np.column_stack([np.arange(s, min(s + 5_000_000, len(pred))), pred[s:s + 5_000_000]]), fmt=["%d", "%.4f"], delimiter=",")
os.system("cd /kaggle/working && zip -q submission.zip submission.csv && rm submission.csv && ls -la")
log("done")

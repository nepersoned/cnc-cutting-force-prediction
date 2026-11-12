"""TCN on sequences of 0.1 s window features (week 12).

python exp_tcn.py [--spec] [--seq 32] [--epochs 20]
Variants: TCN (direct), Ridge+TCN (TCN learns the Ridge residual).
TemporalConvNet follows locuslab/TCN (https://github.com/locuslab/TCN, tcn.py), MIT license.
"""
import os, sys, time
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import cnc_common as C

torch.manual_seed(0); np.random.seed(0)
torch.set_num_threads(max(1, os.cpu_count() - 1))
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", DEV, flush=True)
arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
SPEC, L, EPOCHS = "--spec" in sys.argv, arg("--seq", 32), arg("--epochs", 20)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ---- locuslab/TCN ------------------------------------------------------------------
class Chomp1d(nn.Module):
    def __init__(self, s): super().__init__(); self.s = s
    def forward(self, x): return x[:, :, :-self.s].contiguous()


class TemporalBlock(nn.Module):
    def __init__(self, n_in, n_out, k, stride, dilation, padding, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            weight_norm(nn.Conv1d(n_in, n_out, k, stride=stride, padding=padding, dilation=dilation)), Chomp1d(padding),
            nn.ReLU(), nn.Dropout(dropout),
            weight_norm(nn.Conv1d(n_out, n_out, k, stride=stride, padding=padding, dilation=dilation)), Chomp1d(padding),
            nn.ReLU(), nn.Dropout(dropout))
        self.down = nn.Conv1d(n_in, n_out, 1) if n_in != n_out else None
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.net(x) + (x if self.down is None else self.down(x)))


class TemporalConvNet(nn.Module):
    def __init__(self, n_inputs, channels, k=3, dropout=0.2):
        super().__init__()
        layers = []
        for i, ch in enumerate(channels):
            d = 2 ** i
            layers.append(TemporalBlock(n_inputs if i == 0 else channels[i - 1], ch, k, 1, d, (k - 1) * d, dropout))
        self.network = nn.Sequential(*layers)
    def forward(self, x): return self.network(x)
# -------------------------------------------------------------------------------------


class Net(nn.Module):
    def __init__(self, n_in, n_out, channels=(64, 64, 64, 64)):
        super().__init__()
        self.tcn = TemporalConvNet(n_in, list(channels), k=3, dropout=0.1)
        self.head = nn.Linear(channels[-1], n_out)
    def forward(self, x):                      # x: (B, L, F)
        return self.head(self.tcn(x.transpose(1, 2))[:, :, -1])


PREP = arg("--prepared", "")              # slim parquet from C.load(spec=True) (used on Colab)
df = (pd.read_parquet(PREP) if PREP else C.load(spec=SPEC)).sort_values(["cond", "file_idx", "t"]).reset_index(drop=True)
FEATS = C.sensor_feats(df) + (C.extra_feats(df) if SPEC else []) + C.COND_FEATS + C.CTX_FEATS
FEATFILE = arg("--featfile", "")         # e.g. derived.parquet.feats.txt (1,372 derived features)
if FEATFILE:
    FEATS = open(FEATFILE, encoding="utf-8").read().split()
    tag_extra = "+derived"
print("features:", len(FEATS), flush=True)
Y = C.ALL_TARGETS
tr_m, te_m = (df.split == "train").to_numpy(), (df.split == "test").to_numpy()
fit_m, val_m = tr_m & ~df.is_last_train.to_numpy(), df.is_last_train.to_numpy()

# sequence index: previous L windows in the same file (cutting windows only), left-padded
g = df.group.to_numpy()
start = pd.Series(np.arange(len(df))).groupby(g).transform("min").to_numpy()
SEQ = np.maximum(np.arange(len(df))[:, None] - np.arange(L - 1, -1, -1)[None, :], start[:, None])

sx = StandardScaler().fit(df.loc[fit_m, FEATS])
X = torch.tensor(sx.transform(df[FEATS]), dtype=torch.float32, device=DEV)
SEQ = torch.tensor(SEQ, device=DEV)


def ridge_preds(mask_fit):
    out = np.zeros((len(df), len(Y)))
    for j, y in enumerate(Y):
        best = min(np.logspace(-3, 3, 13), key=lambda a: C.metrics(
            df.loc[val_m, y], make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(df.loc[fit_m, FEATS], df.loc[fit_m, y]).predict(df.loc[val_m, FEATS]))["RMSE"])
        out[:, j] = make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(df.loc[mask_fit, FEATS], df.loc[mask_fit, y]).predict(df[FEATS])
    return out


def train(target, idx_fit, idx_val):
    mu, sd = target[idx_fit].mean(0), target[idx_fit].std(0)
    T = torch.tensor((target - mu) / sd, dtype=torch.float32, device=DEV)
    net = Net(X.shape[1], len(Y)).to(DEV); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    best, best_state, bad = np.inf, None, 0
    for ep in range(EPOCHS):
        net.train(); t0 = time.time()
        for b in np.array_split(np.random.permutation(idx_fit), max(1, len(idx_fit) // 512)):
            opt.zero_grad(); loss = nn.functional.mse_loss(net(X[SEQ[b]]), T[b]); loss.backward(); opt.step()
        v = ((predict(net, idx_val) - T[idx_val].cpu().numpy()) ** 2).mean()
        print(f"  ep{ep:02d} val_mse {v:.4f} {time.time()-t0:.0f}s", flush=True)
        if v < best: best, best_state, bad = v, {k: x.clone() for k, x in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 4: break
    net.load_state_dict(best_state)
    return lambda idx: predict(net, idx) * sd + mu


@torch.no_grad()
def predict(net, idx):
    net.eval()
    return np.concatenate([net(X[SEQ[b]]).cpu().numpy() for b in np.array_split(idx, max(1, len(idx) // 2048))])


Yall = df[Y].to_numpy()
i_fit, i_val, i_te = np.where(fit_m)[0], np.where(val_m)[0], np.where(te_m)[0]
te = df[te_m].reset_index(drop=True)
rows, preds, tag = [], {}, ("+derived" if FEATFILE else "+spec" if SPEC else "")

def show(name, p):
    """print and save each model's test score as soon as it is done"""
    rr = C.report(te, {y: p[:, j] for j, y in enumerate(Y)}, name)
    k = pd.DataFrame(rr); k = k[k.target == "Fres_rms"].set_index("cond")
    no8 = (te.cond != "exp08").to_numpy(); j = Y.index("Fres_rms")
    m8 = C.metrics(te["Fres_rms"].to_numpy()[no8], p[no8, j])
    print(f">>> {name}: Fres_rms ALL {k.RMSE['ALL']:.2f} (R2 {k.R2['ALL']:.3f}) | no08 {m8['RMSE']:.2f} (R2 {m8['R2']:.3f})", flush=True)
    pd.DataFrame(rr).to_csv(f"{OUT}/tcn_{name.replace('+', '_')}.csv", index=False)
    return rr


if "--residual-only" not in sys.argv:
    print("TCN direct"); f = train(Yall, i_fit, i_val); p = f(i_te)
    rows += show(f"TCN{tag}", p)
    preds.update({f"TCN{tag}|{y}": p[:, j] for j, y in enumerate(Y)})

print("Ridge + TCN residual"); R = ridge_preds(tr_m)
f = train(Yall - R, i_fit, i_val); p = R[i_te] + f(i_te)
rows += show(f"Ridge+TCN{tag}", p)
rows += show(f"Ridge{tag}", R[i_te])
preds.update({f"Ridge+TCN{tag}|{y}": p[:, j] for j, y in enumerate(Y)})
# predictions for the ensemble: CV_last rows use a Ridge fitted on the fit files only
# (the TCN saw the CV_last file only for early stopping)
R_fit = ridge_preds(fit_m)
j = Y.index("Fres_rms")
ens = pd.concat([
    df.loc[i_val, ["cond", "file_idx", "t"]].assign(part="val", ridge=R_fit[i_val, j], ridge_tcn=R_fit[i_val, j] + f(i_val)[:, j]),
    df.loc[i_te, ["cond", "file_idx", "t"]].assign(part="test", ridge=R[i_te, j], ridge_tcn=p[:, j])])
ens.to_parquet(f"{OUT}/ens_ridge_tcn{tag.replace('+', '_')}.parquet")
print("saved ensemble predictions", flush=True)

r = pd.DataFrame(rows); name = f"tcn{tag.replace('+', '_')}"
r.to_csv(f"{OUT}/{name}.csv", index=False)
pd.DataFrame(preds).assign(cond=te.cond.values, cum_pass=te.cum_pass.values).to_parquet(f"{OUT}/pred_{name}.parquet")
print(r[r.cond == "ALL"].pivot_table(index="model", columns="target", values="RMSE").round(2))

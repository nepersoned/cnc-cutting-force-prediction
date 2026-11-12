"""Week-12 baselines on the 4 final datasets: Mean, Ridge, FLAML, AutoGluon.

python exp_baseline.py ridge|flaml|autogluon [--budget SEC]
Results → results/<model>.csv (overall + per-condition rows), predictions → results/pred_<model>.parquet
Model selection uses CV_last: the last training file of every condition is the validation set.
"""
import os, sys, time
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import cnc_common as C

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
which = sys.argv[1]
budget = int(sys.argv[sys.argv.index("--budget") + 1]) if "--budget" in sys.argv else 120

df = C.load()
FEATS = C.sensor_feats(df) + C.COND_FEATS + C.CTX_FEATS
tr, te = df[df.split == "train"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
fit, val = tr[~tr.is_last_train], tr[tr.is_last_train]
rows, preds = [], {}


def save(name):
    pd.DataFrame(rows).to_csv(f"{OUT}/{name}.csv", index=False)
    pd.DataFrame(preds).assign(cond=te.cond.values, cum_pass=te.cum_pass.values).to_parquet(f"{OUT}/pred_{name}.parquet")
    r = pd.DataFrame(rows)
    print(r[r.cond == "ALL"].pivot_table(index="model", columns="target", values="RMSE").round(2))


if which == "ridge":
    rows += C.report(te, {y: np.full(len(te), tr[y].mean()) for y in C.ALL_TARGETS}, "Mean")
    p = {}
    for y in C.ALL_TARGETS:
        best = min(np.logspace(-3, 3, 13), key=lambda a: C.metrics(
            val[y], make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(fit[FEATS], fit[y]).predict(val[FEATS]))["RMSE"])
        p[y] = make_pipeline(StandardScaler(), Ridge(alpha=best)).fit(tr[FEATS], tr[y]).predict(te[FEATS])
        print(y, "alpha", best)
    rows += C.report(te, p, "Ridge"); preds.update({f"Ridge|{k}": v for k, v in p.items()})
    save("ridge")

elif which == "flaml":
    from flaml import AutoML
    for name, est in [("FLAML(트리)", ["lgbm", "xgboost", "rf", "extra_tree"]),
                      ("FLAML(+선형)", ["lgbm", "xgboost", "rf", "extra_tree", "enet", "lassolars"])]:
        p = {}
        for y in C.ALL_TARGETS:
            t0 = time.time(); am = AutoML()
            am.fit(fit[FEATS], fit[y], X_val=val[FEATS], y_val=val[y], task="regression", metric="rmse",
                   time_budget=budget, estimator_list=est, retrain_full=True, verbose=0, seed=0)
            p[y] = am.predict(te[FEATS])
            print(name, y, am.best_estimator, f"val {am.best_loss:.2f}", f"{time.time()-t0:.0f}s", flush=True)
        rows += C.report(te, p, name); preds.update({f"{name}|{k}": v for k, v in p.items()})
    save("flaml")

elif which == "autogluon":
    from autogluon.tabular import TabularPredictor
    for name, hp in [("AutoGluon", "default"), ("AutoGluon(+선형)", None)]:
        p = {}
        for y in C.ALL_TARGETS:
            t0 = time.time()
            kw = {} if hp == "default" else dict(hyperparameters={"GBM": {}, "CAT": {}, "XT": {}, "RF": {}, "LR": {}, "NN_TORCH": {}})
            pr = TabularPredictor(label=y, eval_metric="rmse", path=f"{OUT}/ag/{name}_{y}", verbosity=0).fit(
                fit[FEATS + [y]], tuning_data=val[FEATS + [y]], time_limit=budget, presets="medium_quality",
                use_bag_holdout=False, refit_full=True, **kw)
            p[y] = pr.predict(te[FEATS]).to_numpy()
            lb = pr.leaderboard(silent=True)
            print(name, y, lb.model.iloc[0], f"val {-lb.score_val.iloc[0]:.2f}", f"{time.time()-t0:.0f}s", flush=True)
        rows += C.report(te, p, name); preds.update({f"{name}|{k}": v for k, v in p.items()})
    save("autogluon")

"""Re-run the fast models of week12_CNC_final_modeling.ipynb and score them with MAPE as well as RMSE.

python tools/run_mape.py
Skips the slow cells (TCN, AutoML). Code is taken from the notebook itself so the models are identical.
Output: results/week12_leaderboard_mape.csv
"""
import matplotlib
matplotlib.use("Agg")
import nbformat

nb = nbformat.read("week12_CNC_final_modeling.ipynb", as_version=4)
SKIP = ("train_tcn(", "from flaml import AutoML", "import torch", "# Colab 전용 패키지 설치")
src = []
for c in nb.cells:
    if c.cell_type != "code" or any(k in c.source for k in SKIP):
        continue
    s = c.source
    if "def score(" in s:   # add MAPE next to RMSE
        s = s.replace('''    r.update({c: metrics(yt[cte == c], pt[cte == c])["RMSE"] for c in CONDS})''',
                      '''    r.update({c: metrics(yt[cte == c], pt[cte == c])["RMSE"] for c in CONDS})
    mape = lambda y, p: float(np.mean(np.abs(p - y) / y) * 100)
    r.update({"전체 MAPE": mape(yt, pt), "exp08 제외 MAPE": mape(yt[k8], pt[k8])})
    r.update({f"{c} MAPE": mape(yt[cte == c], pt[cte == c]) for c in CONDS})''')
        assert "전체 MAPE" in s
    if s.lstrip().startswith("bar(lb(\"후보 모델\")"):
        continue
    src.append(s)
code = "\n\n".join(src).replace("plt.show()", "plt.close('all')")
code = code.replace('pd.DataFrame(LB).to_csv("results/week12_leaderboard.csv", index=False)',
                    'pd.DataFrame(LB).to_csv("results/week12_leaderboard_mape.csv", index=False)')
code = code.replace('fig.savefig("results/week12_final_pred.png", dpi=200, bbox_inches="tight")', "pass")
assert "week12_leaderboard_mape.csv" in code
g = {"__name__": "__main__", "display": print}
exec(compile(code, "week12_mape", "exec"), g)
pd = g["pd"]
t = pd.DataFrame(g["LB"]).drop_duplicates("모델", keep="last")
t.to_csv("results/week12_leaderboard_mape.csv", index=False)
cols = ["구분", "모델", "전체 MAPE", "exp08 제외 MAPE", "전체", "exp08 제외", "exp06 MAPE", "exp08 MAPE", "exp12 MAPE", "exp14 MAPE"]
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 40)
print("\n== 전체 MAPE 순"); print(t.sort_values("전체 MAPE")[cols].round(2).to_string(index=False))

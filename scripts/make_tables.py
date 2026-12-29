import pandas as pd, numpy as np, sys
S = "results_cv/"; O = sys.argv[1]; A = pd.read_csv(S + "summary_metrics.csv"); M = A[A.cohort == "s182"]; X = pd.read_csv(S + "supp/extra_models.csv")
f = lambda v: "--" if pd.isna(v) else f"{v:.3f}"; T = {}
g = lambda d, n, m: d[(d.method == n) & (d.m == m)].rmse.squeeze() if len(d[(d.method == n) & (d.m == m)]) else np.nan
R = [("Last observation (baseline)", "LOCF"), ("Mean training change", "mean change"), ("Median training change", "median change"), ("Linear mean reversion", "mean reversion"), ("Ridge regression", "ridge"), ("Linear extrapolation", "linear extrapolation"), ("Per-trajectory Gaussian process", "per-trajectory GP"), ("Gompertz curve fit", "Gompertz fit"), ("Logistic curve fit", "logistic fit"), ("Cohort Gaussian process", "cohort GP"), ("MLP", "MLP lam=0"), ("MLP, tuned epochs", "MLP tuned epochs"), ("MC dropout", "MC dropout lam=0"), ("Deep ensemble", "deep ensemble")]
E = [("Tuned anchored MLP$^{a}$", "tuned anchored MLP"), ("Tuned GRU$^{a}$", "tuned GRU"), ("Random forest$^{a}$", "random forest"), ("Linear mixed model$^{a}$", "linear mixed model")]
T["accuracy"] = "\n".join(f"{l} & " + " & ".join(f(g(D, n, m)) for m in (1, 2, 3, 4)) + r" \\ \hline" for D, L in ((M, R), (X, E)) for l, n in L)
Q = [("Last observation", "LOCF"), ("Ridge regression", "ridge"), ("Cohort Gaussian process", "cohort GP"), ("MC dropout", "MC dropout lam=0"), ("Deep ensemble", "deep ensemble"), ("MLP, residual scale", "residual scale")]
q = M[M.m == 4].set_index("method"); p = lambda v: "--" if pd.isna(v) else f"{100*v:.1f}"
w = lambda v: "--" if pd.isna(v) else f"{v:.2f}"
T["intervals"] = "\n".join(f"{l} & {p(q.raw_cov95.get(n))} & {w(q.raw_width95.get(n))} & {p(q.cov80[n])} & {p(q.cov90[n])} & {p(q.cov95[n])} & {w(q.width95[n])} & {f(q.wis[n])}" + r" \\ \hline" for l, n in Q)
for k, v in T.items(): open(f"{O}/tab_{k}.tex", "w").write(v); print(k); print(v)

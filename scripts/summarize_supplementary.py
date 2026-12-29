import glob, pickle, sys
import numpy as np, pandas as pd
O = "results_cv/supp/"; D = "outputs_deeplesion_longitudinal/"; rng = np.random.default_rng(20261228)
M = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(sys.argv[1] + "/s182_rep*.pkl"))]; X = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(O + "extra_rep*.pkl"))]
y, pid, ids = M[0]["y"], M[0]["pid"], M[0]["ids"]; assert np.allclose(y, X[0]["y"], atol=1e-3)
u, g = np.unique(pid, return_inverse=True); n = np.bincount(g); I = rng.integers(0, len(u), (5000, len(u)))
def bs(v, mask=None):
    k = np.ones(len(v)) if mask is None else mask.astype(float); return np.bincount(g, v * k)[I].sum(1) / np.maximum(np.bincount(g, k)[I].sum(1), 1)
def comp(e2, l2, mask=None):
    k = np.ones(len(y), bool) if mask is None else mask; z = np.sqrt(bs(e2, k)) - np.sqrt(bs(l2, k))
    return np.sqrt(e2[k].mean()), np.sqrt(e2[k].mean()) - np.sqrt(l2[k].mean()), *np.percentile(z, [2.5, 97.5])
L = y ** 2; r = []
for key in X[0]["P"]:
    mu = np.stack([x["P"][key]["mu"] for x in X]); q = np.stack([x["P"][key]["q"] for x in X]); e = np.abs(mu - y); a = comp((e ** 2).mean(0), L)
    r.append(dict(m=key[0], method=key[1], rmse=a[0], minus_LOCF=a[1], lo=a[2], hi=a[3], cov95=(e <= q[..., 2]).mean(), width95=2 * q[..., 2].mean(), LOCF_better_repeats=int(sum(np.sqrt((k ** 2).mean()) > np.sqrt(L.mean()) for k in e))))
pd.DataFrame(r).to_csv(O + "extra_models.csv", index=False); print(pd.DataFrame(r).round(4).to_string())
p = pd.concat([x["pick"] for x in X]); print(p.groupby(["model", "m"]).epochs.agg(["median", lambda s: (s == 0).mean()]).round(2))
b = pd.read_csv(O + "bootstrap_refit.csv"); r = []
for m, k in b.groupby("m"):
    for c in b.columns[3:]: d = k[c] - k.LOCF; r.append(dict(m=m, method=c, diff=d.mean(), lo=d.quantile(.025), hi=d.quantile(.975), share_LOCF_better=(d > 0).mean()))
pd.DataFrame(r).to_csv(O + "bootstrap_refit_summary.csv", index=False); print(pd.DataFrame(r).round(4).to_string())
lab = pd.read_csv(D + "site_labels_rebuilt.csv").set_index("trajectory_id").body_region_group.reindex(ids).to_numpy()
a = pd.read_csv(sys.argv[2]).groupby(["Patient_index", "Study_index"]).Patient_age.min(); c = pd.read_csv(D + "deeplesion_trajectories_len5_distinct_studies.csv"); c = c[c.followup_index < 5]
c["age"] = [a[(int(i), int(j))] for i, j in zip(c.patient_id, c.study_id)]; A = c.pivot(index="trajectory_id", columns="followup_index", values="age").loc[ids]
S = {"all": np.ones(len(y), bool), "chest/lung": lab == "chest_or_lung", "abdomen/liver": lab == "abdomen_or_liver", "other": lab == "other", "age rises from T3 to T4": (A[4] > A[3]).to_numpy(), "age rises from T0 to T4": (A[4] > A[0]).to_numpy(), "same age T0 to T4": (A[4] == A[0]).to_numpy()}; r = []
f = lambda m, nm: np.stack([x["P"][m, nm]["mu"] for x in M])
for s, k in S.items():
    for m, nm in ((1, "LOCF"), (1, "ridge"), (4, "ridge"), (1, "MLP lam=0"), (2, "MLP lam=0"), (4, "MLP lam=0"), (1, "deep ensemble"), (4, "deep ensemble")):
        q = np.stack([x["P"][m, nm]["q"][:, 2] for x in M]); e = np.abs(f(m, nm) - y); z = comp((e ** 2).mean(0), L, k); r.append(dict(subset=s, trajectories=k.sum(), patients=len(set(pid[k])), m=m, method=nm, rmse=z[0], minus_LOCF=z[1], lo=z[2], hi=z[3], cov95=(e <= q)[:, k].mean()))
pd.DataFrame(r).to_csv(O + "subsets.csv", index=False); print(pd.DataFrame(r).round(3).to_string())
c["d"] = np.log(c.long_axis_mm); d = c.pivot(index="trajectory_id", columns="followup_index", values="d").loc[ids]; w = np.exp(d[4] - d[3]) - 1
t = dict(median_abs_diameter_change_pct=100 * w.abs().median(), within_10pct=(w.abs() <= .1).mean(), within_20pct=(w.abs() <= .2).mean(), growth_ge20pct=(w >= .2).mean(), shrink_ge30pct=(w <= -.3).mean(), median_long_axis_T3_mm=np.exp(d[3]).median())
pd.Series(t).to_csv(O + "size_change.csv"); print(t)

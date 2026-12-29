"""Summaries for the nested cross-validation: patient-cluster bootstrap over all patients."""
import pickle, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import spearmanr
out = Path(sys.argv[1]); rng = np.random.default_rng(20261228); Z95 = 1.959963984540054
GRID = np.arange(.05, 1, .05); AL = np.array([.2, .1, .05]); rows, pairs, extra = [], [], []
for co in sys.argv[2:]:
    R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(f"{out}/{co}_rep*.pkl"))]
    y, pid = R[0]["y"], R[0]["pid"]; u, g = np.unique(pid, return_inverse=True); n = np.bincount(g)
    I = rng.integers(0, len(u), (5000, len(u))); nb = n[I].sum(1)
    agg = lambda v: np.bincount(g, v)                       # per-patient sums
    ci = lambda v, f=lambda q: q: np.percentile(f(agg(v)[I].sum(1) / nb), [2.5, 97.5])
    E = {}
    for key in R[0]["P"]:
        m, name = key; S = [r["P"][key] for r in R]; st = lambda c: np.stack([s[c] for s in S])
        e2 = ((st("mu") - y) ** 2); E[key] = e2.mean(0); q = st("q"); ae = np.sqrt(e2)
        d = dict(cohort=co, m=m, method=name, repeats=len(R), rmse=np.sqrt(E[key].mean()), mae=ae.mean(), residual=st("res").mean())
        d["rmse_lo"], d["rmse_hi"] = ci(E[key], np.sqrt)
        d["rmse_seed_sd"] = np.sqrt(e2.mean(1)).std(ddof=1)
        isc = []
        for k, c in enumerate((80, 90, 95)):
            cov = (ae <= q[..., k]); w = 2 * q[..., k]; s = w + 2 / AL[k] * np.clip(ae - q[..., k], 0, None); isc.append(s)
            d[f"cov{c}"], d[f"width{c}"], d[f"is{c}"] = cov.mean(), w.mean(), s.mean()
            d[f"cov{c}_lo"], d[f"cov{c}_hi"] = ci(cov.mean(0).astype(float))
            d[f"patient_cov{c}"] = np.mean([np.minimum.reduceat(r[np.argsort(g, kind="stable")], np.r_[0, np.cumsum(n)[:-1]]).mean() for r in cov.astype(float)])
        d["wis"] = ((.5 * ae + sum(a / 2 * s for a, s in zip(AL, isc))) / 3.5).mean()
        E[key, "wis"] = ((.5 * ae + sum(a / 2 * s for a, s in zip(AL, isc))) / 3.5).mean(0)
        if not np.isnan(st("sd")).any():
            d["raw_cov95"] = (ae <= Z95 * st("sd")).mean(); d["raw_width95"] = 2 * Z95 * st("sd").mean(); d["nll"] = -st("lp").mean()
            d["pit_error"] = np.mean([np.abs((p[:, None] <= GRID).mean(0) - GRID).mean() for p in st("pit")])
            if name != "residual scale": d["width_error_rho"] = np.mean([spearmanr(a, b[:, 2])[0] for a, b in zip(ae, q)])
        rows.append(d)
    def pair(a, b, col=None, lab="rmse"):
        A, B = (E[a], E[b]) if col is None else (E[a, col], E[b, col]); f = np.sqrt if col is None else (lambda v: v)
        z = f(agg(A)[I].sum(1) / nb) - f(agg(B)[I].sum(1) / nb)
        pairs.append(dict(cohort=co, metric=lab, a=f"{a[1]} m={a[0]}", b=f"{b[1]} m={b[0]}", diff=f(A.mean()) - f(B.mean()), lo=np.percentile(z, 2.5), hi=np.percentile(z, 97.5)))
    for name in ("MLP lam=0", "MLP tuned epochs", "MC dropout lam=0", "deep ensemble", "cohort GP", "ridge"):
        for a, b in ((1, 2), (2, 3), (2, 4), (1, 4)): pair((a, name), (b, name))
        for m in (1, 2, 3, 4): pair((m, name), (1, "LOCF")); pair((m, name), (1, "LOCF"), "wis", "wis")
    s = pd.concat([r["sel"] for r in R]); s = s[s.m == 4]; L = [c for c in s if c.startswith("cv_")]
    al = pd.concat([r["align"] for r in R])
    extra.append(dict(cohort=co, trajectories=len(y), patients=len(u), lambda0_selected=(s[L].idxmin(axis=1) == "cv_0").mean(), **s[L].mean().to_dict(),
                      gompertz_direction=al.gomp.mean(), mean_reversion_direction=al.mr.mean(), share_growing=(y > 0).mean(), sd_change=y.std(ddof=1)))
for d, f in ((rows, "metrics"), (pairs, "paired"), (extra, "selection")): pd.DataFrame(d).to_csv(out / f"summary_{f}.csv", index=False)

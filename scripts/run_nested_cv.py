"""Repeated patient-grouped nested cross-validation (corrected mm units).

Outer 5 folds: every patient is tested once per repeat. All tuning, the Gompertz
reference and the conformal calibration scores use only the outer-training patients
(inner 5-fold, patient-grouped, out-of-fold predictions).
"""
from __future__ import annotations
import argparse, pickle, sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from nlstt_adaptive_uq_experiments import batched as nn
from nlstt_adaptive_uq_experiments.data import load_deeplesion_len5_long, patient_group_kfold_ids
from nlstt_adaptive_uq_experiments.physics import estimate_fixed_gompertz_reference
from run_experiment1_traditional_baselines import _gompertz_fit_predict, _logistic_fit_predict

warnings.filterwarnings("ignore")
LAMS = [0.0, 0.1, 1.0, 10.0, 100.0]
LEVELS = [0.80, 0.90, 0.95]
SNAPS = (10, 25, 50, 100, 200, 300)
GRID = np.arange(0.05, 1.0, 0.05)
MC = 50


def conformal(scores, pid):
    s = np.sort(pd.Series(scores).groupby(np.asarray(pid)).max().to_numpy())
    return [s[min(int(np.ceil((len(s) + 1) * c)), len(s)) - 1] for c in LEVELS]


def ridge_x(Z, m):
    h = Z[:, 4 - m:4]
    ls = h[:, -1] - h[:, -2] if m > 1 else np.zeros(len(Z))
    gs = (h[:, -1] - h[:, 0]) / (m - 1) if m > 1 else np.zeros(len(Z))
    return np.c_[h[:, -1], h.mean(1), h.std(1), ls, gs]


def traj_gp(Z, m, ell, noise):
    t = np.arange(4 - m, 4.0)
    K = np.exp(-(t[:, None] - t) ** 2 / (2 * ell ** 2)) + noise * np.eye(m)
    return Z[:, 4 - m:4] @ np.linalg.solve(K, np.exp(-(4 - t) ** 2 / (2 * ell ** 2))) - Z[:, 3]


def cohort_gp(x, y, xt, seed):
    mu, sd = x.mean(0), x.std(0)
    k = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(x.shape[1]), (1e-2, 1e2)) + WhiteKernel(0.05, (1e-6, 1e1))
    g = GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=3, random_state=seed)
    return g.fit((x - mu) / sd, y).predict((xt - mu) / sd, return_std=True)


def run(df, rep, seed0=20261228):
    torch.set_num_threads(1)
    ids = sorted(df.trajectory_id.unique()); pos = {t: i for i, t in enumerate(ids)}
    Z = df.pivot(index="trajectory_id", columns="followup_index", values="logV").loc[ids].to_numpy()
    pid = df.groupby("trajectory_id").patient_id.first().loc[ids].astype(str).to_numpy()
    y = Z[:, 4] - Z[:, 3]; N = len(y); ix = lambda L: np.array([pos[t] for t in L])
    curve = {(k, m): np.array([f(np.arange(4 - m, 4.0), z[4 - m:4], 4.0) for z in Z]) - Z[:, 3]
             for k, f in (("gompertz", _gompertz_fit_predict), ("logistic", _logistic_fit_predict)) for m in (3, 4)}
    folds = []
    for f, (a, b) in enumerate(patient_group_kfold_ids(df, ids, 5, seed=seed0 + 100 * rep)):
        inner = [(ix(p), ix(q)) for p, q in patient_group_kfold_ids(df, a, 5, seed=seed0 + 100 * rep + 10 + f)]
        folds.append((ix(a), ix(b), inner))
    refs = {}
    def ref(i):
        k = i.tobytes()
        if k not in refs:
            r = estimate_fixed_gompertz_reference(df, [ids[j] for j in i]); refs[k] = (r.alpha, r.log_k)
        return refs[k]

    P, sel, align = {}, [], []          # P[(m, method)] -> dict of arrays over the cohort
    def slot(m, name):
        return P.setdefault((m, name), dict(mu=np.full(N, np.nan), sd=np.full(N, np.nan), lp=np.full(N, np.nan),
                                            pit=np.full(N, np.nan), q=np.full((N, 3), np.nan), res=np.full(N, np.nan)))
    def store(m, name, te, tr, mu, oof, sd=None, osd=None, lp=None, pit=None):
        s = slot(m, name); s["mu"][te] = mu[te]
        e = np.abs(oof[tr] - y[tr])
        if sd is None:
            s["q"][te] = conformal(e, pid[tr])
        else:
            s["sd"][te] = sd[te]
            s["q"][te] = np.outer(sd[te], conformal(e / osd[tr], pid[tr]))
            s["lp"][te] = (norm.logpdf(y, mu, sd) if lp is None else lp)[te]
            s["pit"][te] = (norm.cdf(y, mu, sd) if pit is None else pit)[te]
        al, bk = ref(tr); s["res"][te] = np.abs(mu - al * (bk - Z[:, 3] - 0.5 * mu))[te]

    for m in (1, 2, 3, 4):
        # ---- simple and classical comparators
        RX = ridge_x(Z, m)
        for tr, te, inner in folds:
            def oofit(fit):
                o = np.full(N, np.nan)
                for p, q in inner: o[q] = fit(p)[q]
                return o
            full = lambda c: np.full(N, c)
            simple = {"LOCF": lambda i: np.zeros(N), "mean change": lambda i: full(y[i].mean()),
                      "median change": lambda i: full(np.median(y[i])),
                      "mean reversion": lambda i: np.polyval(np.polyfit(Z[i, 3], y[i], 1), Z[:, 3])}
            rid = lambda al: (lambda i: Ridge(alpha=al).fit(RX[i], y[i]).predict(RX))
            simple["ridge"] = rid(min([1e-3, 1e-2, .1, 1, 10, 100, 1000], key=lambda al: np.mean((oofit(rid(al))[tr] - y[tr]) ** 2)))
            best = min(((l, n) for l in (.5, 1, 2, 4) for n in (1e-4, 1e-3, 1e-2, 5e-2)),
                       key=lambda c: np.mean((traj_gp(Z, m, *c)[tr] - y[tr]) ** 2))
            simple["per-trajectory GP"] = lambda i: traj_gp(Z, m, *best)
            if m > 1:
                t = np.arange(4 - m, 4.0); W = np.linalg.pinv(np.c_[np.ones(m), t]).T @ np.array([1, 4.0])
                simple["linear extrapolation"] = lambda i: Z[:, 4 - m:4] @ W - Z[:, 3]
            if m > 2:
                simple["Gompertz fit"] = lambda i: curve["gompertz", m]; simple["logistic fit"] = lambda i: curve["logistic", m]
            for name, fit in simple.items(): store(m, name, te, tr, fit(tr), oofit(fit))
            H = Z[:, 4 - m:4]; mu, sd = cohort_gp(H[tr], y[tr], H, rep); o, os = np.full(N, np.nan), np.full(N, np.nan)
            for p, q in inner: a_, b_ = cohort_gp(H[p], y[p], H, rep); o[q], os[q] = a_[q], b_[q]
            store(m, "cohort GP", te, tr, mu, o, sd, os)
            if m == 1:
                al, bk = ref(tr); d = al * (bk - Z[:, 3]) / (1 + al / 2); mr = simple["mean reversion"](tr)
                align.append(pd.DataFrame(dict(i=te, gomp=np.sign(d[te]) == np.sign(y[te]), mr=np.sign(mr[te]) == np.sign(y[te]))))
        # ---- neural models, all trained together
        X = nn.design(Z, m); jobs = []
        for f, (tr, te, inner) in enumerate(folds):
            for k, i in enumerate([tr] + [p for p, _ in inner]):
                al, bk = ref(i)
                for lam in LAMS:
                    jobs += [(f, k, "det", lam, 0, i, al, bk, 0, 0.0), (f, k, "mc", lam, 0, i, al, bk, 1, .1)]
                jobs += [(f, k, "ens", 0.0, s, i, al, bk, 1, 0.0) for s in range(5)]
        O = {}
        for kind_drop in (0.0, .1):
            for nb in (1, 2):
                J = [j for j in jobs if j[9] == kind_drop and int(np.ceil(len(j[5]) / 128)) == nb]
                if not J: continue
                sd_ = seed0 + 1000 * rep + 10 * m + nb + int(kind_drop * 50)
                p, sn = nn.train(X, y, Z[:, 3], [j[5] for j in J], [j[3] for j in J], [j[6] for j in J], [j[7] for j in J],
                                 [j[8] for j in J], [j[9] for j in J], seed=sd_, snaps=SNAPS if not kind_drop else ())
                mu, lv = nn.predict(p, X, kind_drop, MC if kind_drop else 0, seed=sd_ + 7)
                for r, j in enumerate(J):
                    O[j[:5]] = (mu[r], lv[r], {e: v[r] for e, v in sn.items()} if j[2] == "det" else None)
        def mix(M, L):
            v = np.exp(L); mean = M.mean(-1); sd = np.sqrt(v.mean(-1) + M.var(-1))
            lp = np.logaddexp.reduce(norm.logpdf(y[:, None], M, np.sqrt(v)), axis=-1) - np.log(M.shape[-1])
            return mean, sd, lp, norm.cdf(y[:, None], M, np.sqrt(v)).mean(-1)
        for f, (tr, te, inner) in enumerate(folds):
            oof = lambda get: (lambda o: ([o.__setitem__(q, get(k + 1)[q]) for k, (_, q) in enumerate(inner)], o)[1])(np.full(N, np.nan))
            cv = {lam: np.sqrt(np.mean((oof(lambda k: O[f, k, "det", lam, 0][0])[tr] - y[tr]) ** 2)) for lam in LAMS}
            sel.append(dict(rep=rep, fold=f, m=m, **{f"cv_{l:g}": v for l, v in cv.items()}))
            for lam in LAMS:
                store(m, f"MLP lam={lam:g}", te, tr, O[f, 0, "det", lam, 0][0], oof(lambda k: O[f, k, "det", lam, 0][0]))
                a_ = mix(*O[f, 0, "mc", lam, 0][:2]); I = [mix(*O[f, k, "mc", lam, 0][:2]) for k in range(1, 6)]
                store(m, f"MC dropout lam={lam:g}", te, tr, a_[0], oof(lambda k: I[k - 1][0]), a_[1], oof(lambda k: I[k - 1][1]), a_[2], a_[3])
            ep = min(SNAPS, key=lambda e: np.mean((oof(lambda k: O[f, k, "det", 0.0, 0][2][e])[tr] - y[tr]) ** 2))
            store(m, "MLP tuned epochs", te, tr, O[f, 0, "det", 0.0, 0][2][ep], oof(lambda k: O[f, k, "det", 0.0, 0][2][ep]))
            sel[-1]["epochs"] = ep
            st = lambda k: [np.stack([O[f, k, "ens", 0.0, s][c] for s in range(5)], -1) for c in (0, 1)]
            a_ = mix(*st(0)); I = [mix(*st(k)) for k in range(1, 6)]
            store(m, "deep ensemble", te, tr, a_[0], oof(lambda k: I[k - 1][0]), a_[1], oof(lambda k: I[k - 1][1]), a_[2], a_[3])
            mu = O[f, 0, "det", 0.0, 0][0]; s0 = np.std(mu[tr] - y[tr], ddof=1)
            sk = [np.std(O[f, k + 1, "det", 0.0, 0][0][p] - y[p], ddof=1) for k, (p, _) in enumerate(inner)]
            store(m, "residual scale", te, tr, mu, oof(lambda k: O[f, k, "det", 0.0, 0][0]), full(s0), oof(lambda k: full(sk[k - 1])))
    return dict(P=P, sel=pd.DataFrame(sel), align=pd.concat(align), y=y, pid=pid, ids=ids, z3=Z[:, 3])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort"); ap.add_argument("--csv"); ap.add_argument("--reps", type=int, nargs="+"); ap.add_argument("--out", type=Path)
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True); df = load_deeplesion_len5_long(path=a.csv, labels_path=None)
    for r in a.reps:
        t = time.time(); res = run(df, r); pickle.dump(res, open(a.out / f"{a.cohort}_rep{r}.pkl", "wb")); print(a.cohort, r, round(time.time() - t), "s", flush=True)

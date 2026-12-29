"""Supplementary experiments for the primary cohort (see README_PLOS_RERUN.md).
extra   : GRU, anchored/tuned MLP, random forest, linear mixed model (nested CV, 10 repeats)
boot    : patient bootstrap WITH refitting, scored on out-of-bag patients
curve   : learning curve over the number of training patients
proxy   : long axis and RECIST area instead of the volume proxy
horizon : first-m-visits-to-T4 design against the fixed T3-to-T4 design
site    : leave-one-site-out transfer
window  : latest five studies instead of earliest five"""
import argparse, pickle, sys, time, math, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from nlstt_adaptive_uq_experiments import batched as nn
from nlstt_adaptive_uq_experiments.data import load_deeplesion_len5_long, patient_group_kfold_ids
from run_nested_cv import conformal, ridge_x
warnings.filterwarnings("ignore"); torch.set_num_threads(1)
S0 = 20261228; D = "outputs_deeplesion_longitudinal/"; PRIMARY = D + "deeplesion_trajectories_len5_distinct_studies.csv"
AL = [1e-3, 1e-2, .1, 1, 10, 100, 1000]; SN = (0, 5, 10, 25, 50, 100, 200, 300)


def load(path=PRIMARY, **k):
    df = load_deeplesion_len5_long(path=path, labels_path=None, **k); ids = sorted(df.trajectory_id.unique())
    Z = df.pivot(index="trajectory_id", columns="followup_index", values="logV").loc[ids].to_numpy()
    return df, ids, Z, df.groupby("trajectory_id").patient_id.first().loc[ids].astype(str).to_numpy()


def folds(df, ids, rep):
    pos = {t: i for i, t in enumerate(ids)}; ix = lambda L: np.array([pos[t] for t in L]); out = []
    for f, (a, b) in enumerate(patient_group_kfold_ids(df, ids, 5, seed=S0 + 100 * rep)):
        out.append((ix(a), ix(b), [(ix(p), ix(q)) for p, q in patient_group_kfold_ids(df, a, 5, seed=S0 + 100 * rep + 10 + f)]))
    return out


def plain_mlp(X, y, last, idx, seed, snaps=()):
    """Groups models by batches per epoch; returns predictions (models, cohort) and snapshots."""
    out = np.zeros((len(idx), len(y))); sn = {e: np.zeros_like(out) for e in snaps}
    nb = np.array([math.ceil(len(i) / 128) for i in idx])
    for b in np.unique(nb):
        r = np.where(nb == b)[0]; o = np.zeros(len(r))
        for s in range(0, len(r), 400):
            k = r[s:s + 400]; o = np.zeros(len(k))
            p, q = nn.train(X, y, last, [idx[i] for i in k], o, o, o, o, o, seed=seed + int(b) * 7 + s, snaps=snaps)
            out[k] = nn.predict(p, X)[0]
            for e in snaps: sn[e][k] = q[e]
    return out, sn


def seq_train(kind, H, y, idx, wd, seed, epochs=300):
    """Standardised, full-batch models whose output starts at zero change (= last observation).
    kind 'mlp': 2x64 SiLU on standardised history; 'gru': GRU(32). Returns {epoch: (models, cohort)}."""
    g = torch.Generator().manual_seed(seed); B, N, m = len(idx), H.shape[0], H.shape[1]
    w = torch.zeros(B, N); mu = np.zeros((B, 1)); sd = np.zeros((B, 1)); ys = np.zeros((B, 1))
    for k, i in enumerate(idx): w[k, i] = 1 / len(i); mu[k], sd[k], ys[k] = H[i].mean(), H[i].std(), y[i].std()
    feat = np.stack([(H - mu[k, 0]) / sd[k, 0] for k in range(B)])
    dif = np.stack([np.diff(H, axis=1, prepend=H[:, :1]) / ys[k, 0] for k in range(B)])
    F = torch.tensor(np.stack([feat, dif], -1), dtype=torch.float32)          # B,N,m,2
    Y = torch.tensor(y[None] / ys, dtype=torch.float32)
    I = lambda i, o: nn._init(B, i, o, g); h = 32
    if kind == "mlp":
        p = I(2 * m, 64) + I(64, 64); x = F.reshape(B, N, -1); last = 64
        def body():
            q = x
            for l in (0, 2): q = torch.nn.functional.silu(torch.baddbmm(p[l + 1], q, p[l]))
            return q
    else:
        p = I(2 + h, h) + I(2 + h, h) + I(2 + h, h); last = h
        def body():
            s = torch.zeros(B, N, h)
            for t in range(m):
                c = torch.cat([F[:, :, t], s], -1)
                r, u = torch.sigmoid(torch.baddbmm(p[1], c, p[0])), torch.sigmoid(torch.baddbmm(p[3], c, p[2]))
                n = torch.tanh(torch.baddbmm(p[5], torch.cat([F[:, :, t], r * s], -1), p[4])); s = (1 - u) * n + u * s
            return s
    W = torch.zeros(B, last, 1, requires_grad=True); b0 = torch.zeros(B, 1, 1, requires_grad=True); p = list(p)
    opt = torch.optim.Adam(p + [W, b0], lr=1e-3, foreach=True); wd = torch.tensor(wd, dtype=torch.float32)[:, None, None]; out = {}
    for ep in range(epochs + 1):
        f = torch.baddbmm(b0, body(), W)[..., 0]
        if ep in SN: out[ep] = f.detach().numpy() * ys
        if ep == epochs: break
        loss = (w * (f - Y) ** 2).sum() + sum((wd * q ** 2).sum() for q in p[::2] + [W])
        opt.zero_grad(); loss.backward(); opt.step()
    return out


def lmm(Zt, m):
    """Random intercept and slope model fitted by ML to all five training visits; BLUP-type forecast of z4 - z3."""
    t = np.arange(5.0) - 2; A = np.c_[np.ones(5), t]; n = len(Zt)
    def cov(q):
        L = np.array([[np.exp(q[0]), 0], [q[1], np.exp(q[2])]]); return A @ L @ L.T @ A.T + np.exp(2 * q[3]) * np.eye(5)
    def nll(q):
        V = cov(q); iV = np.linalg.inv(V); b = np.linalg.solve(A.T @ iV @ A, A.T @ iV @ Zt.mean(0)); e = Zt - A @ b
        return .5 * n * np.linalg.slogdet(V)[1] + .5 * np.einsum("ij,jk,ik", e, iV, e)
    q = minimize(nll, [np.log(Zt.std()), 0, np.log(.1), np.log(.3)], method="L-BFGS-B", bounds=[(-6, 4), (-3, 3), (-6, 3), (-6, 3)]).x
    V = cov(q); iV = np.linalg.inv(V); b = np.linalg.solve(A.T @ iV @ A, A.T @ iV @ Zt.mean(0)); mu = A @ b; h = slice(4 - m, 4)
    k = np.linalg.solve(V[h, h], V[h, 4]); return lambda Z: mu[4] + (Z[:, h] - mu[h]) @ k - Z[:, 3]


def ridge_cv(RX, y, tr, inner):
    e = [np.mean(np.concatenate([(Ridge(alpha=a).fit(RX[p], y[p]).predict(RX[q]) - y[q]) ** 2 for p, q in inner])) for a in AL]
    return AL[int(np.argmin(e))]


def extra(rep):
    df, ids, Z, pid = load(); y = Z[:, 4] - Z[:, 3]; N = len(y); F = folds(df, ids, rep); P = {}; pick = []
    for m in (1, 2, 3, 4):
        H = Z[:, 4 - m:4]; RX = ridge_x(Z, m); sets = [i for tr, te, inn in F for i in [tr] + [p for p, _ in inn]]
        neural = {}
        WD = (0.0, 1e-3, 1e-2)
        for kind in ("mlp", "gru"):
            o = {}
            for s in range(0, len(sets), 15):
                b = sets[s:s + 15]; r = seq_train(kind, H, y, b * 3, np.repeat(WD, len(b)), S0 + rep * 99 + m + s)
                for c, w in enumerate(WD):
                    for k in range(len(b)):
                        for e in SN: o[s + k, w, e] = r[e][c * len(b) + k]
            neural[kind] = o
        for f, (tr, te, inn) in enumerate(F):
            def put(name, mu, oof):
                q = P.setdefault((m, name), dict(mu=np.full(N, np.nan), q=np.full((N, 3), np.nan)))
                q["mu"][te] = mu[te]; q["q"][te] = conformal(np.abs(oof[tr] - y[tr]), pid[tr])
            def oofs(g):
                o = np.full(N, np.nan)
                for k, (p, q) in enumerate(inn): o[q] = g(k, p)[q]
                return o
            for kind, nm in (("mlp", "tuned anchored MLP"), ("gru", "tuned GRU")):
                o = neural[kind]; get = lambda c: oofs(lambda k, p: o[f * 6 + k + 1, c[0], c[1]])
                c = min(((w, e) for w in WD for e in SN), key=lambda c: np.mean((get(c)[tr] - y[tr]) ** 2)); pick.append(dict(rep=rep, fold=f, m=m, model=nm, wd=c[0], epochs=c[1]))
                put(nm, o[f * 6, c[0], c[1]], get(c))
            rf = lambda leaf: (lambda i: RandomForestRegressor(200, min_samples_leaf=leaf, max_features=.5, random_state=rep).fit(RX[i], y[i]).predict(RX))
            cand = {l: oofs(lambda k, p: rf(l)(p)) for l in (5, 15, 40)}; l = min(cand, key=lambda l: np.mean((cand[l][tr] - y[tr]) ** 2)); put("random forest", rf(l)(tr), cand[l])
            put("linear mixed model", lmm(Z[tr], m)(Z), oofs(lambda k, p: lmm(Z[p], m)(Z)))
    return dict(P=P, y=y, pid=pid, pick=pd.DataFrame(pick))


def boot(B=500):
    df, ids, Z, pid = load(); y = Z[:, 4] - Z[:, 3]; u = np.unique(pid); w = {q: np.where(pid == q)[0] for q in u}; rng = np.random.default_rng(7); R = []
    draws = [rng.choice(u, len(u)) for _ in range(B)]; tr = [np.concatenate([w[q] for q in d]) for d in draws]; oo = [np.where(~np.isin(pid, d))[0] for d in draws]
    rm = lambda e: np.sqrt(np.mean(e ** 2))
    for m in (1, 2, 3, 4):
        full, sn = plain_mlp(nn.design(Z, m), y, Z[:, 3], tr, 11 + m, (25,)); RX = ridge_x(Z, m)
        for b in range(B):
            o, i = oo[b], tr[b]
            R.append(dict(b=b, m=m, LOCF=rm(y[o]), **{"mean change": rm(y[i].mean() - y[o]), "ridge": rm(Ridge(alpha=100).fit(RX[i], y[i]).predict(RX[o]) - y[o]),
                     "linear mixed model": rm(lmm(Z[i], m)(Z[o]) - y[o]), "MLP 25 epochs": rm(sn[25][b, o] - y[o]), "MLP 300 epochs": rm(full[b, o] - y[o])}))
    return pd.DataFrame(R)


def cv_simple(Z, y, last, df, ids, X=None, RX=None, reps=10, te_mask=None, tag=()):
    """LOCF, ridge and MLP (25 / 300 epochs) under the repeated outer folds; returns pooled RMSE."""
    F = [(r, tr, te, inn) for r in range(reps) for tr, te, inn in folds(df, ids, r)]
    full, sn = plain_mlp(X, y, last, [q[1] for q in F], 5, (25,)); E = {k: [] for k in ("LOCF", "ridge", "MLP 25 epochs", "MLP 300 epochs")}
    for k, (r, tr, te, inn) in enumerate(F):
        a = ridge_cv(RX, y, tr, inn); E["LOCF"].append(y[te] ** 2); E["ridge"].append((Ridge(alpha=a).fit(RX[tr], y[tr]).predict(RX[te]) - y[te]) ** 2)
        E["MLP 25 epochs"].append((sn[25][k, te] - y[te]) ** 2); E["MLP 300 epochs"].append((full[k, te] - y[te]) ** 2)
    return {k: np.sqrt(np.concatenate(v).mean()) for k, v in E.items()}


def other():
    T = {}; df, ids, Z, pid = load(); y = Z[:, 4] - Z[:, 3]; u = np.unique(pid); rng = np.random.default_rng(3); rows = []
    for m in (1, 4):                                                   # learning curve
        RX = ridge_x(Z, m); J = []
        for r in range(10):
            for tr, te, _ in folds(df, ids, r):
                pt = rng.permutation(np.unique(pid[tr]))
                J += [(fr, tr[np.isin(pid[tr], pt[:int(round(fr * len(pt)))])], te) for fr in (.2, .4, .6, .8, 1.0)]
        full, sn = plain_mlp(nn.design(Z, m), y, Z[:, 3], [j[1] for j in J], 21 + m, (25,))
        for fr in (.2, .4, .6, .8, 1.0):
            k = [i for i, j in enumerate(J) if j[0] == fr]; pool = lambda g: np.sqrt(np.concatenate([(g(i) - y[J[i][2]]) ** 2 for i in k]).mean())
            rows.append(dict(m=m, fraction=fr, patients=np.mean([len(np.unique(pid[J[i][1]])) for i in k]), LOCF=pool(lambda i: 0), ridge=pool(lambda i: Ridge(alpha=100).fit(RX[J[i][1]], y[J[i][1]]).predict(RX[J[i][2]])),
                             **{"MLP 25 epochs": pool(lambda i: sn[25][i, J[i][2]]), "MLP 300 epochs": pool(lambda i: full[i, J[i][2]])}))
    T["curve"] = pd.DataFrame(rows); rows = []
    for name in ("ellipsoid_volume", "recist_area", "long_axis"):       # measurement proxy
        d, i, z, _ = load(measurement_proxy=name)
        for m in (1, 2, 3, 4): rows.append(dict(proxy=name, m=m, **cv_simple(z, z[:, 4] - z[:, 3], z[:, 3], d, i, nn.design(z, m), ridge_x(z, m))))
    T["proxy"] = pd.DataFrame(rows); rows = []
    for m in (1, 2, 3, 4):                                              # first m visits -> T4, compared with its own last observation
        x = np.zeros((len(Z), 17), np.float32); x[:, :m] = np.arange(m); x[:, 8:8 + m] = Z[:, :m]; x[:, 16] = 4
        h = Z[:, :m]; rx = np.c_[h[:, -1], h.mean(1), h.std(1), (h[:, -1] - h[:, -2]) if m > 1 else 0 * h[:, 0]]
        rows.append(dict(design="first m visits to T4", m=m, **cv_simple(Z, Z[:, 4] - Z[:, m - 1], Z[:, m - 1], df, ids, x, rx)))
        rows.append(dict(design="fixed T3 to T4", m=m, **cv_simple(Z, y, Z[:, 3], df, ids, nn.design(Z, m), ridge_x(Z, m))))
    T["horizon"] = pd.DataFrame(rows); rows = []
    lab = pd.read_csv(D + "site_labels_rebuilt.csv").set_index("trajectory_id").body_region_group.reindex(ids).to_numpy()
    for s in ("chest_or_lung", "abdomen_or_liver", "other"):            # train on other sites (and other patients)
        te = np.where(lab == s)[0]; tr = np.where((lab != s) & ~np.isin(pid, pid[te]))[0]
        for m in (1, 2, 3, 4):
            full, sn = plain_mlp(nn.design(Z, m), y, Z[:, 3], [tr] * 10, 31 + m, (25,)); RX = ridge_x(Z, m); f = lambda e: np.sqrt(np.mean(e ** 2))
            rows.append(dict(test_site=s, n_train=len(tr), n_test=len(te), m=m, LOCF=f(y[te]), ridge=f(Ridge(alpha=100).fit(RX[tr], y[tr]).predict(RX[te]) - y[te]),
                             **{"MLP 25 epochs": f(sn[25][:, te] - y[te]), "MLP 300 epochs": f(full[:, te] - y[te])}))
    T["site_transfer"] = pd.DataFrame(rows); rows = []
    w = pd.read_csv(D + "deeplesion_trajectories_len5.csv").sort_values(["trajectory_id", "followup_index"]).drop_duplicates(["trajectory_id", "study_id"])
    w = w[w.groupby("trajectory_id").study_id.transform("nunique") >= 5].groupby("trajectory_id").tail(5); w["followup_index"] = w.groupby("trajectory_id").cumcount(); w.to_csv("outputs_deeplesion_longitudinal/deeplesion_trajectories_latest_five.csv", index=False)
    d, i, z, _ = load("outputs_deeplesion_longitudinal/deeplesion_trajectories_latest_five.csv")
    for m in (1, 2, 3, 4): rows.append(dict(window="latest five studies", m=m, **cv_simple(z, z[:, 4] - z[:, 3], z[:, 3], d, i, nn.design(z, m), ridge_x(z, m))))
    T["window"] = pd.DataFrame(rows)
    return T


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("what"); a.add_argument("--reps", type=int, nargs="*", default=[]); a.add_argument("--out", type=Path, default=Path("results_cv/supp")); a = a.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    if a.what == "extra":
        for r in a.reps: pickle.dump(extra(r), open(a.out / f"extra_rep{r}.pkl", "wb")); print("extra", r, round(time.time() - t), flush=True)
    elif a.what == "boot": boot().to_csv(a.out / "bootstrap_refit.csv", index=False); print("boot", round(time.time() - t))
    else:
        for k, v in other().items(): v.to_csv(a.out / f"{k}.csv", index=False)
        print("other", round(time.time() - t))

"""External validation in NLSTt (public table of STMixer: data/registration coordinates/data.csv).
All nodules with exactly one record in each of study years 0, 1 and 2 are used; nothing is filtered on size change.
A: DeepLesion-trained models applied unchanged. B: models refitted in NLSTt (patient-grouped 5-fold CV). C: learning curve."""
import sys, time, warnings
import numpy as np, pandas as pd, torch
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
sys.path[:0] = [".", "scripts"]; warnings.filterwarnings("ignore"); torch.set_num_threads(1)
from run_supplementary import load, folds, ridge_cv, plain_mlp, seq_train
from run_nested_cv import conformal, LEVELS
from nlstt_adaptive_uq_experiments import batched as nn
d = pd.read_csv(sys.argv[1], low_memory=False); OUT = "results_cv/external/"; import os; os.makedirs(OUT, exist_ok=True)
sp = d.dx_world / d.dx_voxel; print("in-plane spacing from the table", sp.describe().round(3).to_dict())
g = d.groupby("nodId").study_year.agg(["size", "nunique"]); d = d[d.nodId.isin(g[(g["size"] == 3) & (g["nunique"] == 3)].index)].sort_values(["nodId", "study_year"])
L, S = d[["dx_world", "dy_world"]].max(1).to_numpy(), d[["dx_world", "dy_world"]].min(1).to_numpy()
V = {"L x S^2 (primary)": L * S ** 2, "three axes": (d.dx_world * d.dy_world * d.dz_world).to_numpy()}
pid = d.pId.to_numpy()[::3]; u, gi = np.unique(pid, return_inverse=True); n = np.bincount(gi); rng = np.random.default_rng(20261228); BI = rng.integers(0, len(u), (2000, len(u)))
print("nodules", len(pid), "patients", len(u)); rm = lambda e: float(np.sqrt(np.mean(e ** 2)))
def ci(e2, l2):
    f = lambda v: np.sqrt(np.bincount(gi, v)[BI].sum(1) / n[BI].sum(1)); a, b = f(e2), f(l2); return np.r_[np.percentile(a, [2.5, 97.5]), np.percentile(a - b, [2.5, 97.5])]
def feats(H):
    m = H.shape[1]; s = H[:, -1] - H[:, -2] if m > 1 else 0 * H[:, 0]; return np.c_[H[:, -1], H.mean(1), H.std(1), s, s]
def design(H):
    m = H.shape[1]; x = np.zeros((len(H), 17), np.float32); x[:, :m] = np.arange(4 - m, 4); x[:, 8:8 + m] = H; x[:, 16] = 4; return x
PRED = []; rows = []; df, ids, ZD, pD = load(); yD = ZD[:, 4] - ZD[:, 3]; FD = folds(df, ids, 0)
for name, v in V.items():
    Z = np.log(np.pi / 6 * v / 1000).reshape(-1, 3); y = Z[:, 2] - Z[:, 1]; l2 = y ** 2
    print(name, "SD change", y.std().round(3), "mean", y.mean().round(3), "share growing", (y > 0).mean().round(3), "long-axis change median %", np.median(np.abs(np.exp(np.log(L).reshape(-1, 3)[:, 2] - np.log(L).reshape(-1, 3)[:, 1]) - 1)).round(4) * 100)
    def add(kind, m, meth, mu, q=None):
        e2 = (mu - y) ** 2; c = ci(e2, l2); r = dict(size=name, analysis=kind, m=m, method=meth, rmse=rm(mu - y), lo=c[0], hi=c[1], minus_LOCF=rm(mu - y) - rm(y), dlo=c[2], dhi=c[3])
        if q is not None:
            for k, lev in enumerate(LEVELS): r[f"cov{int(lev*100)}"] = float((np.abs(mu - y) <= np.asarray(q)[..., k]).mean()); r[f"width{int(lev*100)}"] = float(2 * np.mean(np.asarray(q)[..., k]))
        rows.append(r)
    # A transfer
    add("transfer", 1, "LOCF", 0 * y, conformal(np.abs(yD), pD))
    for m in (1, 2):
        H = Z[:, 2 - m:2]; HD = ZD[:, 4 - m:4]; RD, RX = feats(HD), feats(H)
        if m == 1: add("transfer", 1, "mean reversion", np.polyval(np.polyfit(HD[:, 0], yD, 1), H[:, 0])); add("transfer", 1, "mean change", 0 * y + yD.mean())
        a = ridge_cv(RD, yD, np.arange(len(yD)), [(tr, te) for tr, te, _ in FD]); oof = np.zeros(len(yD))
        for tr, te, _ in FD: oof[te] = Ridge(alpha=a).fit(RD[tr], yD[tr]).predict(RD[te])
        add("transfer", m, "ridge", Ridge(alpha=a).fit(RD, yD).predict(RX), conformal(np.abs(oof - yD), pD))
        full, sn = plain_mlp(np.r_[design(HD), design(H)], np.r_[yD, 0 * y], np.r_[ZD[:, 3], Z[:, 1]], [np.arange(len(yD))] * 10, 71 + m, (25,)); k = len(yD)
        for nm, p in (("MLP 300 epochs", full), ("MLP 25 epochs", sn[25])): rows.append(dict(size=name, analysis="transfer", m=m, method=nm, rmse=np.mean([rm(q[k:] - y) for q in p]), minus_LOCF=np.mean([rm(q[k:] - y) for q in p]) - rm(y)))
    if name != "L x S^2 (primary)" and len(sys.argv) < 3: pass
    # B refit
    perm = rng.permutation(len(u)); fold = np.empty(len(u), int); fold[perm] = np.arange(len(u)) % 5; fo = fold[gi]
    for m in (1, 2):
        H = Z[:, 2 - m:2]; RX = feats(H); P = {}; Q = {}
        def put(nm, f, te, mu, oo, tr): P.setdefault(nm, np.zeros(len(y)))[te] = mu; Q.setdefault(nm, np.zeros((len(y), 3)))[te] = conformal(np.abs(oo - y[tr]), pid[tr])
        TR = [np.where(fo != f)[0] for f in range(5)]; inner = []
        for f, tr in enumerate(TR):                       # one inner patient split (80/20) for tuning and calibration
            up = rng.permutation(np.unique(pid[tr])); hold = np.isin(pid[tr], up[: len(up) // 5]); inner.append((tr[~hold], tr[hold]))
        an = {k: seq_train(k, H, y, [i for i, _ in inner] + TR, np.repeat(0.0, 10), 5 + m, epochs=300) for k in ("mlp", "gru")}
        for f, tr in enumerate(TR):
            te = np.where(fo == f)[0]; a, b = inner[f]
            def cal(nm, fitpred): put(nm, f, te, fitpred(tr)(te), fitpred(a)(b), b)
            cal("LOCF", lambda i: (lambda j: 0 * y[j])); cal("mean change", lambda i: (lambda j: 0 * y[j] + y[i].mean())); cal("mean reversion", lambda i: (lambda j: np.polyval(np.polyfit(H[i, -1], y[i], 1), H[j, -1])))
            al = min([.01, 1, 100], key=lambda z: rm(Ridge(alpha=z).fit(RX[a], y[a]).predict(RX[b]) - y[b])); cal("ridge", lambda i: (lambda j: Ridge(alpha=al).fit(RX[i], y[i]).predict(RX[j])))
            if m == 2: cal("linear extrapolation", lambda i: (lambda j: H[j, 1] - H[j, 0]))
            cal("random forest", lambda i: (lambda r: (lambda j: r.predict(RX[j])))(RandomForestRegressor(200, min_samples_leaf=40, max_features=.5, random_state=0).fit(RX[i], y[i])))
            for k, nm in (("mlp", "tuned anchored MLP"), ("gru", "tuned GRU")):
                ep = min(an[k], key=lambda e: rm(an[k][e][f][b] - y[b])); put(nm, f, te, an[k][ep][5 + f][te], an[k][ep][f][b], b); print(name, m, nm, "epochs", ep)
        for nm in P: add("refit", m, nm, P[nm], Q[nm]); PRED.append(pd.DataFrame(dict(size=name, m=m, method=nm, nodule_id=d.nodId.to_numpy()[::3], fold=fo, observed=y, predicted=P[nm], q80=Q[nm][:, 0], q90=Q[nm][:, 1], q95=Q[nm][:, 2])))
    # C learning curve, m = 2
    if name.startswith("L x"):
        H = Z[:, :2]; RX = feats(H); C = []
        for npt in (91, 250, 500, 1000, 2000, 3700):
            J = []
            for r in range(10 if npt < 2000 else 3):
                for f in range(5): tp = np.unique(pid[fo != f]); s = rng.choice(tp, min(npt, len(tp)), replace=False); J.append((np.where(np.isin(pid, s))[0], np.where(fo == f)[0]))
            E = {k: [] for k in ("LOCF", "mean reversion", "ridge", "random forest")}
            for tr, te in J:
                E["LOCF"].append(l2[te]); E["mean reversion"].append((np.polyval(np.polyfit(H[tr, 1], y[tr], 1), H[te, 1]) - y[te]) ** 2); E["ridge"].append((Ridge(alpha=1).fit(RX[tr], y[tr]).predict(RX[te]) - y[te]) ** 2)
                E["random forest"].append((RandomForestRegressor(100, min_samples_leaf=40, max_features=.5, random_state=0).fit(RX[tr], y[tr]).predict(RX[te]) - y[te]) ** 2)
            M = {}
            C.append(dict(patients=npt, **{k: np.sqrt(np.concatenate(v).mean()) for k, v in E.items()}))
        pd.DataFrame(C).to_csv(OUT + "nlstt_curve.csv", index=False); print(pd.DataFrame(C).round(4).to_string())
pd.concat(PRED).round(6).to_csv(OUT + "nlstt_predictions.csv.gz", index=False); R = pd.DataFrame(rows); R.to_csv(OUT + "nlstt.csv", index=False); print(R.round(4).to_string())

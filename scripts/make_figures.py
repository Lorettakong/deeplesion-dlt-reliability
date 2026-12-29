"""All manuscript figures and Table 1 facts from results_cv. Usage: make_figures.py CV_PICKLE_DIR DL_info.csv OUT_DIR"""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path[:0] = [".", "scripts"]
from nlstt_adaptive_uq_experiments.data import load_deeplesion_len5_long, patient_group_kfold_ids
from nlstt_adaptive_uq_experiments.physics import estimate_fixed_gompertz_reference
CV, INFO, OUT = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"pdf.use14corefonts": True, "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans"], "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.fontsize": 8, "axes.unicode_minus": False})
C = {"LOCF": "#222222", "ridge": "#0072B2", "gp": "#009E73", "mlp": "#D55E00", "mc": "#CC79A7", "ens": "#E69F00", "tuned": "#56B4E9"}
S = "results_cv/"; M = pd.read_csv(S + "summary_metrics.csv"); M = M[M.cohort == "s182"]; P = pd.read_csv(S + "summary_paired.csv"); P = P[(P.cohort == "s182") & (P.metric == "rmse")]
X = pd.read_csv(S + "supp/extra_models.csv"); sup = lambda f: pd.read_csv(S + f"supp/{f}.csv")
def save(f, n):
    f.savefig(OUT / f"Fig{n}.pdf"); f.savefig(OUT / f"Fig{n}.tif", dpi=300, pil_kwargs={"compression": "tiff_lzw"}); f.savefig(OUT / f"Fig{n}.png", dpi=110); plt.close(f)

# Fig 1 design
f, ax = plt.subplots(figsize=(7.3, 4.5)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 62)
def box(x, y, w, h, t, c="#EEF3F8", **k): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1", fc=c, ec="#4A6A8A", lw=.8)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8, **k)
arrow = lambda a, b: ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color="#4A6A8A", lw=1))
ax.text(0, 60, "A  Cohort", weight="bold", fontsize=10); ax.text(37, 60, "B  Prediction task", weight="bold", fontsize=10); ax.text(0, 21, "C  Nested, patient-grouped evaluation (10 repeats)", weight="bold", fontsize=10)
for y, t in ((50, "2,117 lesion components from\nDeep Lesion Tracker matches"), (39, "205 with at least five CT series\n(129 patients)"), (28, "182 with at least five distinct studies\n(114 patients): primary cohort")): box(1, y, 31, 7, t)
arrow((16.5, 49.5), (16.5, 46.7)); arrow((16.5, 38.5), (16.5, 35.7))
for k, x in enumerate(np.linspace(50, 92, 5)): ax.text(x, 56, f"T{k}", ha="center", weight="bold", fontsize=9)
for m, y in zip((1, 2, 3, 4), (51, 45, 39, 33)):
    ax.text(38, y, f"m = {m}", va="center", fontsize=9)
    for k, x in enumerate(np.linspace(50, 92, 5)):
        used = 4 - m <= k < 4; ax.scatter(x, y, s=95, color=C["ridge"] if used else ("#D55E00" if k == 4 else "white"), edgecolor="#D55E00" if k == 4 else ("#0072B2" if used else "#BBBBBB"), zorder=3)
    ax.annotate("", (89.6, y), (84, y), arrowprops=dict(arrowstyle="-|>", color="#D55E00", lw=1.2))
ax.text(71, 27.6, "blue: scans used     orange: target T4     baseline: T4 size = T3 size", ha="center", fontsize=8)
box(1, 8, 21, 8, "5 outer folds\neach patient tested once"); box(27, 8, 30, 8, "Inner 5 folds on training patients:\ntuning and out-of-fold errors"); box(62, 8, 37, 8, "Refit on all training patients; conformal\nthresholds from inner errors; test once", c="#FDF1E7")
arrow((22.6, 12), (26.4, 12)); arrow((57.6, 12), (61.4, 12)); ax.text(0, 2, "No test patient contributes to tuning, the Gompertz reference or interval calibration in that fold.", fontsize=8)
f.subplots_adjust(0.01, 0.01, .99, .99); save(f, 1)

# Fig 2 accuracy
f, (a, b) = plt.subplots(1, 2, figsize=(7.3, 3.7), width_ratios=(1, 1.15))
L = [("ridge", "Ridge", "ridge", "o"), ("cohort GP", "Gaussian process", "gp", "s"), ("MLP lam=0", "MLP", "mlp", "^"), ("MC dropout lam=0", "MC dropout", "mc", "D"), ("deep ensemble", "Deep ensemble", "ens", "v")]
locf = M[M.method == "LOCF"].rmse.iloc[0]; a.axhline(locf, color=C["LOCF"], ls="--", lw=1.4, label="Last observation")
for n, l, c, k in L: q = M[M.method == n]; a.plot(q.m, q.rmse, marker=k, ms=4.5, color=C[c], label=l, lw=1.4)
q = X[X.method == "tuned GRU"]; a.plot(q.m, q.rmse, marker="P", ms=5, color=C["tuned"], label="Tuned GRU", lw=1.4)
a.set(xticks=(1, 2, 3, 4), xlabel="Scans used (m)", ylabel="RMSE, log volume change", title="A"); a.set_ylim(.45, .495); a.legend(ncol=2, loc="upper left", columnspacing=.9, handlelength=1.6)
R = [("Ridge", "ridge"), ("Gaussian process", "cohort GP"), ("MLP", "MLP lam=0"), ("MLP, tuned epochs", "MLP tuned epochs"), ("MC dropout", "MC dropout lam=0"), ("Deep ensemble", "deep ensemble")]; Q = [("Tuned anchored MLP", "tuned anchored MLP"), ("Tuned GRU", "tuned GRU"), ("Random forest", "random forest")]; lab = []
for i, (l, n) in enumerate(R + Q):
    lab.append(l)
    for m, c, d in ((1, "#7A7A7A", .17), (4, "#0072B2", -.17)):
        r = P[(P.a == f"{n} m={m}") & (P.b == "LOCF m=1")].iloc[0] if (l, n) in R else X[(X.method == n) & (X.m == m)].iloc[0].rename({"minus_LOCF": "diff"})
        b.errorbar(r["diff"], -i + d, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", ms=4, color=c, lw=1.2, label=f"m = {m}" if not i else None)
b.axvline(0, color="k", lw=.8, ls="--"); b.set(yticks=-np.arange(len(lab)), xlabel="RMSE minus last-observation RMSE", title="B"); b.set_yticklabels(lab); b.legend(loc="lower right"); f.tight_layout(); save(f, 2)

# Fig 3 horizon, learning curve
f, (a, b) = plt.subplots(1, 2, figsize=(7.3, 3.2)); h = sup("horizon")
for d, c, ls, t in (("first m visits to T4", "#D55E00", "-", "First m scans to T4"), ("fixed T3 to T4", "#0072B2", "-", "Fixed T3 to T4")):
    q = h[h.design == d]; a.plot(q.m, q.LOCF, "--", marker="o", color=c, ms=5, mfc="white", label=f"{t}: last observation"); a.plot(q.m, q.ridge, marker="x", color=c, ms=5, lw=1, label=f"{t}: ridge")
a.set(xticks=(1, 2, 3, 4), xlabel="Scans used (m)", ylabel="RMSE, log volume change", title="A", ylim=(.3, 1.5)); a.legend()
c_ = sup("curve")
for m, ls in ((1, "-"), (4, ":")):
    q = c_[c_.m == m]; b.plot(q.patients, q.ridge, ls, marker="o", ms=4, color=C["ridge"], label=f"Ridge, m = {m}"); b.plot(q.patients, q["MLP 25 epochs"], ls, marker="^", ms=4, color=C["mlp"], label=f"MLP (25 epochs), m = {m}")
b.axhline(locf, color="k", ls="--", lw=1.2, label="Last observation"); b.set(xlabel="Training patients", ylabel="RMSE, log volume change", title="B", ylim=(.45, .5)); b.legend(); f.tight_layout(); save(f, 3)

# Fig 4 uncertainty
f, ax = plt.subplots(1, 3, figsize=(7.3, 3.3)); q = M[M.m == 4].set_index("method"); N = [("LOCF", "Last obs.", "LOCF"), ("ridge", "Ridge", "ridge"), ("cohort GP", "GP", "gp"), ("MC dropout lam=0", "MC dropout", "mc"), ("deep ensemble", "Ensemble", "ens"), ("residual scale", "MLP + residual", "mlp")]
for i, (n, l, c) in enumerate(N):
    r = q.loc[n]; ax[0].errorbar(100 * r.cov95, -i - .12, xerr=[[100 * (r.cov95 - r.cov95_lo)], [100 * (r.cov95_hi - r.cov95)]], fmt="o", ms=5, color=C[c], lw=1.2); ax[1].plot(r.width95, -i - .12, "o", ms=5, color=C[c])
    if r.raw_cov95 == r.raw_cov95: ax[0].plot(100 * r.raw_cov95, -i + .2, "o", mfc="white", color=C[c], ms=5); ax[1].plot(r.raw_width95, -i + .2, "o", mfc="white", color=C[c], ms=5)
    ax[2].plot([100 * r[f"cov{k}"] for k in (80, 90, 95)], [r[f"width{k}"] for k in (80, 90, 95)], marker="o", ms=4, color=C[c], label=l, lw=1.2)
ax[0].axvline(95, color="k", ls="--", lw=.8); ax[0].set(yticks=-np.arange(6), xlabel="Coverage at 95% nominal (%)", title="A", xlim=(90, 100.5)); ax[0].set_yticklabels([n[1] for n in N]); ax[1].set(yticks=-np.arange(6), xlabel="Mean width (log volume)", title="B", xlim=(1.4, 3.8)); ax[1].set_yticklabels([])
ax[0].plot([], [], "o", mfc="white", color="#555555", label="Raw"); ax[0].plot([], [], "o", color="#555555", label="Conformal"); ax[0].legend(loc="upper center", bbox_to_anchor=(.45, -.2), ncol=2, columnspacing=.8, handletextpad=.2)
ax[2].set(xlabel="Conformal coverage (%)", ylabel="Mean width (log volume)", title="C"); ax[2].legend(fontsize=8, handlelength=1.2, borderpad=0); f.tight_layout(); save(f, 4)

# Fig 5 Gompertz
df = load_deeplesion_len5_long(path="outputs_deeplesion_longitudinal/deeplesion_trajectories_len5_distinct_studies.csv", labels_path=None); ids = sorted(df.trajectory_id.unique())
G = [estimate_fixed_gompertz_reference(df, tr) for r in range(10) for tr, _ in patient_group_kfold_ids(df, ids, 5, seed=20261228 + 100 * r)]; al = np.array([g.alpha for g in G]); lk = np.array([g.log_k for g in G])
f, ax = plt.subplots(1, 3, figsize=(7.3, 3.0)); lam = [0, .1, 1, 10, 100]
for n, l, c, k in (("MLP lam=%g", "MLP", "mlp", "^"), ("MC dropout lam=%g", "MC dropout", "mc", "D")):
    r = [q.loc[n % v] for v in lam]; ax[0].plot(range(5), [v.rmse for v in r], marker=k, ms=5, color=C[c], label=l); ax[1].plot(range(5), [v.residual for v in r], marker=k, ms=5, color=C[c], label=l)
ax[0].axhline(locf, color="k", ls="--", lw=1, label="Last obs."); ax[0].set(ylabel="RMSE, log volume change", title="A", ylim=(.3, 1.5)); ax[1].set(ylabel="Mean absolute Gompertz residual", title="B", yscale="log"); ax[0].legend(loc="center right")
for a in ax[:2]: a.set_xticks(range(5)); a.set_xticklabels(["0", "0.1", "1", "10", "100"]); a.set_xlabel("Regularization weight")
ax[2].scatter(al, lk, s=16, color="#0072B2", alpha=.6, lw=0); ax[2].set(xscale="log", xlabel="Fitted rate a", ylabel="Fitted plateau b", title="C")
for v in (1e-4, 10): ax[2].axvline(v, color="#999999", ls=":", lw=1)
for v in (-20, 20): ax[2].axhline(v, color="#999999", ls=":", lw=1)
f.tight_layout(); save(f, 5)

# Fig 6 robustness
s = sup("subsets"); b_ = sup("bootstrap_refit_summary"); f, (a, b) = plt.subplots(1, 2, figsize=(7.3, 4.0), width_ratios=(1.1, 1)); names = ["all", "chest/lung", "abdomen/liver", "other", "age rises from T3 to T4", "age rises from T0 to T4", "same age T0 to T4"]; lab = []
for i, n in enumerate(names):
    k = s[s.subset == n]; lab.append({"all": "All", "chest/lung": "Chest or lung", "abdomen/liver": "Abdomen or liver", "other": "Other site", "age rises from T3 to T4": "Age rises, T3 to T4", "age rises from T0 to T4": "Age rises, T0 to T4", "same age T0 to T4": "Same age, T0 to T4"}[n] + f" ({k.trajectories.iloc[0]})")
    for m, w, c, d, l in ((1, "ridge", C["ridge"], .2, "Ridge, m = 1"), (1, "MLP lam=0", "#E8A27A", 0, "MLP, m = 1"), (4, "MLP lam=0", C["mlp"], -.2, "MLP, m = 4")):
        r = k[(k.m == m) & (k.method == w)].iloc[0]; a.errorbar(r.minus_LOCF, -i + d, xerr=[[r.minus_LOCF - r.lo], [r.hi - r.minus_LOCF]], fmt="o", ms=3.5, color=c, lw=1.1, label=None if i else l)
a.axvline(0, color="k", ls="--", lw=.8); a.set(yticks=-np.arange(len(lab)), xlabel="RMSE minus last-observation RMSE", title="A"); a.set_yticklabels(lab); a.legend(loc="lower right", fontsize=8)
k_ = [("mean change", "Mean change"), ("ridge", "Ridge"), ("linear mixed model", "Mixed model"), ("MLP 25 epochs", "MLP, 25 epochs"), ("MLP 300 epochs", "MLP, 300 epochs")]
for i, (n, l) in enumerate(k_):
    for m, c, d in ((1, "#7A7A7A", .15), (4, "#0072B2", -.15)): r = b_[(b_.m == m) & (b_.method == n)].iloc[0]; b.errorbar(r["diff"], -i + d, xerr=[[r["diff"] - r.lo], [r.hi - r["diff"]]], fmt="o", ms=4, color=c, lw=1.2, label=None if i else f"m = {m}")
b.axvline(0, color="k", ls="--", lw=.8); b.set(yticks=-np.arange(5), xlabel="RMSE difference, models refitted", title="B"); b.set_yticklabels([l for _, l in k_]); b.legend(loc="upper right"); f.tight_layout(); save(f, 6)

# facts for Table 1
d = pd.read_csv(INFO); c = pd.read_csv("outputs_deeplesion_longitudinal/deeplesion_trajectories_len5_distinct_studies.csv"); c = c[c.followup_index < 5]; site = pd.read_csv("outputs_deeplesion_longitudinal/site_labels_rebuilt.csv").set_index("trajectory_id").body_region_group
dd = d.drop_duplicates(["Patient_index", "Study_index"]).set_index(["Patient_index", "Study_index"]); p0 = c[c.followup_index == 0].assign(p=lambda x: x.patient_id.astype(int)); first = p0.sort_values("study_id").drop_duplicates("p"); k = [(int(i), int(j)) for i, j in zip(first.p, first.study_id)]
print("sex", dd.loc[k].Patient_gender.value_counts(dropna=False).to_dict(), "age", dd.loc[k].Patient_age.describe().round(1).to_dict()); print("traj per patient", c.drop_duplicates("trajectory_id").groupby("patient_id").size().describe().to_dict())
for t in (0, 3, 4): q_ = c[c.followup_index == t]; print("T", t, "long", q_.long_axis_mm.quantile([.25, .5, .75]).round(1).tolist(), "short", q_.short_axis_mm.quantile([.25, .5, .75]).round(1).tolist())
z = df.pivot(index="trajectory_id", columns="t_rel", values="logV"); y = z[4] - z[3]; print("change mean sd", y.mean().round(3), y.std().round(3), "quart", y.quantile([.25, .5, .75]).round(3).tolist(), "grow", (y > 0).mean().round(3)); print("site", site.reindex(ids).value_counts().to_dict())
print("gompertz a<0.01", (al < .01).sum(), "a>9.9", (al > 9.9).sum(), "|b|>15", (abs(lk) > 15).sum(), "any bound-ish", ((al < 1.1e-4) | (al > 9.9) | (abs(lk) > 19.9)).sum(), "mean traj", z.mean().round(3).tolist())

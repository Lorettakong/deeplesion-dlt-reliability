"""Leakage test for the added models: change every T4 value of one outer test fold and rerun; that fold's predictions and thresholds must not move."""
import sys,pickle; sys.path[:0]=[".","scripts"]
import numpy as np, run_supplementary as S
base=pickle.load(open("results_cv/supp/extra_rep0.pkl","rb"))["P"]; df,ids,Z,pid=S.load(); te=S.folds(df,ids,0)[0][1]; bad=[ids[i] for i in te]
d2=df.copy(); k=d2.trajectory_id.isin(bad)&(d2.followup_index==4); d2.loc[k,"logV"]+=np.random.default_rng(0).normal(5,3,k.sum()); Z2=d2.pivot(index="trajectory_id",columns="followup_index",values="logV").loc[ids].to_numpy()
S.load=lambda *a,**q:(d2,ids,Z2,pid); new=S.extra(0)["P"]; o=np.setdiff1d(np.arange(len(ids)),te)
for name in sorted({k[1] for k in base}):
    print(name,"max change in test fold:",max(np.abs(base[m,name][v][te]-new[m,name][v][te]).max() for m in (1,2,3,4) for v in ("mu","q")),"| other folds (should move):",round(max(np.abs(base[m,name]["mu"][o]-new[m,name]["mu"][o]).max() for m in (1,2,3,4)),3))

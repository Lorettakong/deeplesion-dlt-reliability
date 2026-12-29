"""P0 checks: flagged trajectories, choice of series, component structure, visits by age."""
import sys,pickle; sys.path[:0]=[".","scripts"]
import numpy as np,pandas as pd
from run_supplementary import load,cv_simple,nn,ridge_x
D="outputs_deeplesion_longitudinal/"; O="results_cv/audit/"; df,ids,Z,pid=load(); y=Z[:,4]-Z[:,3]; u,gi=np.unique(pid,return_inverse=True)
R=pd.read_csv("results_cv/audit/trajectory_checks.csv"); bad=R[R.flag].trajectory_id.tolist(); C=[pickle.load(open(f"results_cv/s182_rep{r}.pkl","rb"))["P"] for r in range(10)]
age=pd.read_csv(D+"deeplesion_trajectories_len5_distinct_studies.csv"); rng=np.random.default_rng(5); BI=rng.integers(0,len(u),(5000,len(u))); out=[]
for nm,k in(("all",np.ones(len(y),bool)),("without 4 flagged",~np.isin(ids,bad))):
    n=np.bincount(gi,k,len(u)); f=lambda v:np.sqrt(np.bincount(gi,k*v,len(u))[BI].sum(1)/n[BI].sum(1)); L=y**2
    for m,meth in[(1,"LOCF")]+[(m,q) for q in("ridge","cohort GP","MLP lam=0","MLP tuned epochs","MC dropout lam=0","deep ensemble") for m in(1,2,3,4)]:
        e=np.mean([(c[m,meth]["mu"]-y)**2 for c in C],0); d=f(e)-f(L); out.append(dict(set=nm,n=int(k.sum()),patients=len(np.unique(pid[k])),m=m,method=meth,rmse=np.sqrt(e[k].mean()),minus_LOCF=np.sqrt(e[k].mean())-np.sqrt(L[k].mean()),lo=np.percentile(d,2.5),hi=np.percentile(d,97.5)))
out=pd.DataFrame(out); out.to_csv(O+"without_flagged.csv",index=False); print(out[out.set!="all"].round(3).to_string())
w=pd.read_csv(D+"deeplesion_trajectories_len5.csv").sort_values(["trajectory_id","followup_index"]).drop_duplicates(["trajectory_id","study_id"],keep="last"); w["followup_index"]=w.groupby("trajectory_id").cumcount(); w=w[w.groupby("trajectory_id").study_id.transform("nunique")>=5]; w.to_csv("outputs_deeplesion_longitudinal/deeplesion_trajectories_highest_series.csv",index=False)
d,i,z,p=load("outputs_deeplesion_longitudinal/deeplesion_trajectories_highest_series.csv"); print("highest series:",len(i),"visits changed",(np.abs(z-Z)>1e-9).sum(),"trajectories",(np.abs(z-Z)>1e-9).any(1).sum())
H=pd.DataFrame([dict(series="highest number",m=m,**cv_simple(z,z[:,4]-z[:,3],z[:,3],d,i,nn.design(z,m),ridge_x(z,m))) for m in(1,4)]); H.to_csv(O+"highest_series.csv",index=False); print(H.round(3))

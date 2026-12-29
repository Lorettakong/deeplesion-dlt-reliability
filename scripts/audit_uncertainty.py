"""P0-5/6: patient-level (all lesions of a patient) coverage with bootstrap CI, exact mixture intervals via PIT, metric checks, unrounded differences."""
import sys,pickle,glob; import numpy as np,pandas as pd
from pathlib import Path
O="results_cv/audit/"; src=sys.argv[1]; rng=np.random.default_rng(20261228); T=[];D=[]
for co in("s182","s205"):
    R=[pickle.load(open(f,"rb")) for f in sorted(glob.glob(f"{src}/{co}_rep*.pkl"))]; y,pid=R[0]["y"],R[0]["pid"]; u,g=np.unique(pid,return_inverse=True); n=np.bincount(g); I=rng.integers(0,len(u),(5000,len(u)))
    nm=lambda k:k.replace(" lam=0","") if k.endswith("lam=0") else k
    if co=="s182": X=[pickle.load(open(f,"rb")) for f in sorted(glob.glob("results_cv/supp/extra_rep*.pkl"))]
    def one(P,key,extra=False):
        st=lambda c:np.stack([p[key][c] for p in P]); mu,q=st("mu"),st("q"); ae=np.abs(mu-y); d=dict(cohort=co,m=key[0],method=nm(key[1]))
        for k,l in enumerate((80,90,95)):
            c=ae<=q[...,k]; d[f"lesion_cov{l}"]=c.mean(); b=np.bincount(g,c.mean(0)); z=b[I].sum(1)/n[I].sum(1); d[f"lesion_cov{l}_lo"],d[f"lesion_cov{l}_hi"]=np.percentile(z,[2.5,97.5])
            a=np.stack([[r[g==j].all() for j in range(len(u))] for r in c]).mean(0); d[f"patient_cov{l}"]=a.mean(); d[f"patient_cov{l}_lo"],d[f"patient_cov{l}_hi"]=np.percentile(a[I].mean(1),[2.5,97.5])
        if not extra and not np.isnan(st("sd")).any():
            s=st("sd"); d.update(min_sd=s.min(),raw_moment_cov95=(ae<=1.959963984540054*s).mean(),raw_exact_cov95=((st("pit")>=.025)&(st("pit")<=.975)).mean(),nll=-st("lp").mean())
        T.append(d); return (mu-y)**2,ae
    base=y**2
    for P,keys,ex in[([r["P"] for r in R],R[0]["P"].keys(),False)]+([([x["P"] for x in X],X[0]["P"].keys(),True)] if co=="s182" else []):
        for key in keys:
            e,ae=one(P,key,ex); E=e.mean(0); f=lambda v:np.sqrt(np.bincount(g,v)[I].sum(1)/n[I].sum(1)); dd=f(E)-f(base); D.append(dict(cohort=co,m=key[0],method=nm(key[1]),rmse=np.sqrt(E.mean()),mae=ae.mean(),diff_from_LOCF=np.sqrt(E.mean())-np.sqrt(base.mean()),lo=np.percentile(dd,2.5),hi=np.percentile(dd,97.5),post_hoc=ex))
T=pd.DataFrame(T);D=pd.DataFrame(D);T.to_csv(O+"coverage_levels.csv",index=False);D.to_csv(O+"differences_unrounded.csv",index=False)
pd.set_option("display.width",250); t=T[(T.cohort=="s182")&(T.m==4)]; print(t[["method","lesion_cov95","lesion_cov95_lo","lesion_cov95_hi","patient_cov80","patient_cov90","patient_cov95","patient_cov95_lo","patient_cov95_hi","min_sd","raw_moment_cov95","raw_exact_cov95"]].round(4).to_string()); print("lowest predicted sd any m",T.min_sd.min()); print("multi-lesion patients",(np.bincount(np.unique(pid,return_inverse=True)[1])>1).sum())
print(T[(T.cohort=="s182")&T.raw_exact_cov95.notna()][["raw_moment_cov95","raw_exact_cov95"]].describe().round(4)); print("LOCF m1",T[(T.cohort=="s182")&(T.method=="LOCF")&(T.m==1)][["lesion_cov95","patient_cov95","patient_cov95_lo","patient_cov95_hi"]])

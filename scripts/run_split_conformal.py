"""Sensitivity analyses. (1) Split conformal in the same outer folds: one third of the outer-training patients is held out only for calibration,
models are tuned and fitted on the other two thirds. (2) MAE, median absolute error and patient-weighted RMSE of the main models.
(3) Smoothed last observation: change = -w (last - previous); w = 0.5 is the two-scan mean, or w is chosen in training patients."""
import sys,glob,pickle; sys.path[:0]=[".","scripts"]
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from run_supplementary import load,folds,plain_mlp,ridge_x,nn,AL
from run_nested_cv import conformal
df,ids,Z,pid=load(); y=Z[:,4]-Z[:,3]; N=len(y); u,g=np.unique(pid,return_inverse=True); n=np.bincount(g); rng=np.random.default_rng(20261228); I=rng.integers(0,len(u),(5000,len(u))); A=np.array([.2,.1,.05]); CV="results_cv/"
C=[pickle.load(open(f"{CV}s182_rep{r}.pkl","rb"))["P"] for r in range(10)]; F=[(r,)+f for r in range(10) for f in folds(df,ids,r)]; sp=[]
for r,tr,te,_ in F:
    p=np.random.default_rng(500+len(sp)).permutation(np.unique(pid[tr])); cal=np.isin(pid[tr],p[:round(len(p)/3)]); sp.append((tr[~cal],tr[cal]))
print("fitting / calibration patients",np.mean([len(np.unique(pid[a])) for a,_ in sp]),min(len(np.unique(pid[b])) for _,b in sp),max(len(np.unique(pid[b])) for _,b in sp))
def summ(cal,m,name,mu,q):
    ae=np.abs(mu-y); d=dict(calibration=cal,m=m,method=name,rmse=np.sqrt((ae**2).mean())); s=.5*ae
    ci=lambda v:np.percentile(np.bincount(g,v)[I].sum(1)/n[I].sum(1),[2.5,97.5])
    for k,l in enumerate((80,90,95)):
        c=ae<=q[...,k]; d[f"lesion{l}"]=c.mean(); d[f"lesion{l}_lo"],d[f"lesion{l}_hi"]=ci(c.mean(0)); a=np.stack([np.minimum.reduceat(x[np.argsort(g,kind="stable")],np.r_[0,np.cumsum(n)[:-1]]) for x in c.astype(float)]).mean(0); d[f"patient{l}"]=a.mean(); d[f"patient{l}_lo"],d[f"patient{l}_hi"]=np.percentile(a[I].mean(1),[2.5,97.5])
        w=2*q[...,k]; d[f"width{l}"]=w.mean(); d[f"width{l}_lo"],d[f"width{l}_hi"]=ci(w.mean(0)); s=s+A[k]/2*(w+2/A[k]*np.clip(ae-q[...,k],0,None))
    s/=3.5; d["wis"]=s.mean(); d["wis_lo"],d["wis_hi"]=ci(s.mean(0)); return d
R=[]
for m in (1,4):
    RX=ridge_x(Z,m); full,_=plain_mlp(nn.design(Z,m),y,Z[:,3],[a for a,_ in sp],3300+m); P={k:(np.zeros((10,N)),np.zeros((10,N,3))) for k in ("LOCF","ridge","MLP")}
    for j,((r,tr,te,inn),(a,b)) in enumerate(zip(F,sp)):
        in_=[(np.intersect1d(p,a),np.intersect1d(q,a)) for p,q in inn]; al=min(AL,key=lambda t:np.mean(np.concatenate([(Ridge(alpha=t).fit(RX[p],y[p]).predict(RX[q])-y[q])**2 for p,q in in_])))
        for k,mu in (("LOCF",0*y),("ridge",Ridge(alpha=al).fit(RX[a],y[a]).predict(RX)),("MLP",full[j])): P[k][0][r,te]=mu[te]; P[k][1][r,te]=conformal(np.abs(mu[b]-y[b]),pid[b])
    for k,key in (("LOCF","LOCF"),("ridge","ridge"),("MLP","MLP lam=0")): R+=[summ("inner out-of-fold",m,k,np.stack([c[m,key]["mu"] for c in C]),np.stack([c[m,key]["q"] for c in C])),summ("split",m,k,*P[k])]
R=pd.DataFrame(R); R.to_csv(CV+"audit/split_conformal.csv",index=False); print(R.round(3).T.to_string())
X=[pickle.load(open(f,"rb"))["P"] for f in sorted(glob.glob(CV+"supp/extra_rep*.pkl"))]; M=[]
for S,keys in ((C,["LOCF","mean change","ridge","cohort GP","MLP lam=0","MLP tuned epochs","MC dropout lam=0","deep ensemble"]),(X,["tuned anchored MLP","tuned GRU","random forest","linear mixed model"])):
    for k in keys:
        for m in (1,2,3,4):
            e=np.stack([c[m,k]["mu"] for c in S])-y; w=1/n[g]; M.append(dict(method=k,m=m,RMSE=np.sqrt((e**2).mean()),MAE=np.abs(e).mean(),median_AE=np.median(np.abs(e)),patient_weighted_RMSE=np.sqrt(((e**2).mean(0)*w).sum()/w.sum())))
M=pd.DataFrame(M); M.to_csv(CV+"audit/alternative_metrics.csv",index=False); print(M.round(4).to_string())
def smooth(x,y,p,FO,name):
    uu,gg=np.unique(p,return_inverse=True); nn_=np.bincount(gg); J=np.random.default_rng(6).integers(0,len(uu),(2000,len(uu))); f=lambda v:np.sqrt(np.bincount(gg,v)[J].sum(1)/nn_[J].sum(1)); G=np.arange(0,1.001,.05); W=[]; mu=np.zeros((len(FO),len(y)))
    for r,fs in enumerate(FO):
        for tr,te in fs: w=min(G,key=lambda w:np.mean((-w*x[tr]-y[tr])**2)); W.append(w); mu[r,te]=-w*x[te]
    out=[]
    for k,e in (("last observation",y**2),("mean of last two scans",(-.5*x-y)**2),("weight chosen in training",((mu-y)**2).mean(0))): d=f(e)-f(y**2); out.append(dict(data=name,method=k,rmse=np.sqrt(e.mean()),minus_LOCF=np.sqrt(e.mean())-np.sqrt((y**2).mean()),lo=np.percentile(d,2.5),hi=np.percentile(d,97.5),mean_weight=np.mean(W) if "chosen" in k else np.nan))
    return out
O=smooth(Z[:,3]-Z[:,2],y,pid,[[(tr,te) for tr,te,_ in folds(df,ids,r)] for r in range(10)],"DeepLesion primary cohort")
d=pd.read_csv(sys.argv[1],low_memory=False); c=d.groupby("nodId").study_year.agg(["size","nunique"]); d=d[d.nodId.isin(c[(c["size"]==3)&(c["nunique"]==3)].index)].sort_values(["nodId","study_year"]); t=d[["dx_world","dy_world"]]; z=np.log(np.pi/6*t.max(axis=1)*t.min(axis=1)**2/1000).to_numpy().reshape(-1,3); p=d.pId.to_numpy()[::3]; q=np.unique(p); fo=pd.Series(np.random.default_rng(20261228).permutation(len(q))%5,index=q).loc[p].to_numpy(); L=d[["dx_world","dy_world"]].max(axis=1).to_numpy().reshape(-1,3)[:,1]
O+=smooth(z[:,1]-z[:,0],z[:,2]-z[:,1],p,[[(np.where(fo!=k)[0],np.where(fo==k)[0]) for k in range(5)]],"NLSTt")
O=pd.DataFrame(O); O.to_csv(CV+"external/smoothed_baseline.csv",index=False); print(O.round(4).to_string())

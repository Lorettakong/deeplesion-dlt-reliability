"""Subgroups of the NLSTt refit (two prior scans): random forest and ridge against LOCF, patient-grouped 5-fold CV."""
import sys, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
d=pd.read_csv(sys.argv[1],low_memory=False); g=d.groupby("nodId").study_year.agg(["size","nunique"]); d=d[d.nodId.isin(g[(g["size"]==3)&(g["nunique"]==3)].index)].sort_values(["nodId","study_year"])
L=d[["dx_world","dy_world"]].max(1).to_numpy();S=d[["dx_world","dy_world"]].min(1).to_numpy();Z=np.log(np.pi/6*L*S**2/1000).reshape(-1,3);L=L.reshape(-1,3);p=d.pId.to_numpy()[::3];y=Z[:,2]-Z[:,1]
X=np.c_[Z[:,1],Z[:,:2].mean(1),Z[:,:2].std(1),Z[:,1]-Z[:,0]];rng=np.random.default_rng(3);u,gi=np.unique(p,return_inverse=True);f=np.empty(len(u),int);f[rng.permutation(len(u))]=np.arange(len(u))%5;f=f[gi];P={"ridge":0*y,"random forest":0*y}
for k in range(5):
    a,b=f!=k,f==k;P["ridge"][b]=Ridge(alpha=1).fit(X[a],y[a]).predict(X[b]);P["random forest"][b]=RandomForestRegressor(300,min_samples_leaf=40,max_features=.5,random_state=0,n_jobs=-1).fit(X[a],y[a]).predict(X[b])
BI=rng.integers(0,len(u),(2000,len(u)));r=[]
pc=np.abs(Z[:,1]-Z[:,0])
for nm,s in {"all":y==y,"T2 long axis <6 mm":L[:,1]<6,"6-8 mm":(L[:,1]>=6)&(L[:,1]<8),"8-15 mm":(L[:,1]>=8)&(L[:,1]<15),">=15 mm":L[:,1]>=15,"previous |dz| <0.5":pc<.5,"previous |dz| >=0.5":pc>=.5}.items():
    n=np.bincount(gi,s,len(u));sq=lambda e:np.sqrt(np.bincount(gi,s*e**2,len(u))[BI].sum(1)/n[BI].sum(1))
    for m,q in P.items():
        D=sq(q-y)-sq(y);r.append(dict(subgroup=nm,nodules=int(s.sum()),patients=len(np.unique(p[s])),method=m,LOCF=np.sqrt((y[s]**2).mean()),rmse=np.sqrt(((q-y)[s]**2).mean()),dlo=np.percentile(D,2.5),dhi=np.percentile(D,97.5)))
r=pd.DataFrame(r);r.to_csv("results_cv/external/nlstt_subgroups.csv",index=False);print(r.round(3).to_string())
print("corr prev/next change",np.corrcoef(Z[:,1]-Z[:,0],y)[0,1])

"""NLSTt: does the comparison depend on the registered coordinates, on the size measure or on the scan interval?
usage: external_size_checks.py <STMixer>/data"""
import sys,numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
B=sys.argv[1]; d=pd.read_csv(B+"/registration coordinates/data.csv",low_memory=False); o=pd.read_csv(B+"/original coordinates/dataset_part_2301.csv",low_memory=False)
g=pd.concat([pd.read_csv(B+f"/registration coordinates/growth_nodule_{f}0208.csv") for f in("train","val","test")]).set_index("id")
q=d.groupby("nodId").study_year.agg(["size","nunique"]); d=d[d.nodId.isin(q[(q["size"]==3)&(q["nunique"]==3)].index)].sort_values(["nodId","study_year"])
def z(L,S): return np.log(np.pi/6*L*S**2/1000)
def wide(t,s=""): x=t[["dx_world"+s,"dy_world"+s]]; return z(x.max(axis=1),x.min(axis=1)).to_numpy().reshape(-1,3)
reg=wide(d); nod=d.nodId.to_numpy()[::3]; pid=d.pId.to_numpy()[::3]; G=g.reindex(nod); seg=3*np.log(G[["Seg_diam0","Seg_diam1","Seg_diam2"]].to_numpy(float)); days=G[["days0","days1","days2"]].to_numpy(float); gap=days[:,2]-days[:,1]
m=d.merge(o[["id","dx_world","dy_world"]].drop_duplicates("id"),on="id",how="left",suffixes=("","_o")); org=wide(m,"_o"); has=np.isfinite(org).all(1); hs=np.isfinite(seg).all(1)
print("nodules",len(nod),"with original extents",has.sum(),"with segmentation diameters",hs.sum(),"gap days",np.nanpercentile(gap,[0,5,50,95,100]),"scans out of order",(np.diff(days,axis=1)<=0).sum(),"missing days",np.isnan(days).any(1).sum())
rng=np.random.default_rng(4); R=[]
def go(name,Z,k):
    Z,p=Z[k],pid[k]; y=Z[:,2]-Z[:,1]; u,gi=np.unique(p,return_inverse=True); f=np.empty(len(u),int); f[rng.permutation(len(u))]=np.arange(len(u))%5; f=f[gi]; X=np.c_[Z[:,1],Z[:,:2].mean(1),Z[:,:2].std(1),Z[:,1]-Z[:,0]]; n=np.bincount(gi); BI=rng.integers(0,len(u),(2000,len(u))); s=lambda e:np.sqrt(np.bincount(gi,e**2)[BI].sum(1)/n[BI].sum(1)); P={"ridge":0*y,"random forest":0*y}
    for j in range(5):
        a,b=f!=j,f==j; P["ridge"][b]=Ridge(alpha=1).fit(X[a],y[a]).predict(X[b]); P["random forest"][b]=RandomForestRegressor(300,min_samples_leaf=40,max_features=.5,random_state=0).fit(X[a],y[a]).predict(X[b])
    for me,h in P.items(): D=s(h-y)-s(y); R.append(dict(analysis=name,nodules=len(y),patients=len(u),r_successive=np.corrcoef(Z[:,1]-Z[:,0],y)[0,1],method=me,LOCF=np.sqrt((y**2).mean()),rmse=np.sqrt(((h-y)**2).mean()),lo=np.percentile(D,2.5),hi=np.percentile(D,97.5)))
A=np.ones(len(nod),bool)
go("registered extents, all",reg,A); go("segmentation diameter (3 ln d), all",seg,hs); go("registered extents, subset with original coordinates",reg,has); go("original extents, same subset",org,has); go("registered extents, second interval 330-400 days",reg,(gap>=330)&(gap<=400))
R=pd.DataFrame(R); R["minus_LOCF"]=R.rmse-R.LOCF; R.to_csv("results_cv/external/nlstt_size_checks.csv",index=False); print(R.round(3).to_string())

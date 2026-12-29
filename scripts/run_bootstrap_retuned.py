"""Patient bootstrap that repeats tuning. Patients are drawn with replacement; a patient drawn k times
contributes k copies of all its trajectories (weight k). Inner folds are built from the distinct drawn patients, so copies
never straddle a split. Scored on patients that were not drawn (out of bag)."""
import sys; sys.path[:0]=[".","scripts"]
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from run_supplementary import load, plain_mlp, ridge_x, nn, AL
SN=(10,25,50,100,200,300); m=int(sys.argv[1]); B=int(sys.argv[2])
df,ids,Z,pid=load(); y=Z[:,4]-Z[:,3]; u=np.unique(pid); w={q:np.where(pid==q)[0] for q in u}; rng=np.random.default_rng(7); draws=[rng.choice(u,len(u)) for _ in range(B)]
RX=ridge_x(Z,m); rm=lambda e:np.sqrt(np.mean(e**2)); R=[]
cat=lambda P:np.concatenate([w[q] for q in P])
for s in range(0,B,50):
    J=[];M=[]
    for b in range(s,min(s+50,B)):
        d=draws[b]; k=np.unique(d); g=dict(zip(np.random.default_rng(1000+b).permutation(k),np.arange(len(k))%5)); f=np.array([g[q] for q in d])
        tr=cat(d); inn=[(cat(d[f!=j]),cat(d[f==j])) for j in range(5)]; J+=[tr]+[p for p,_ in inn]; M.append((b,tr,inn,np.where(~np.isin(pid,d))[0]))
    full,sn=plain_mlp(nn.design(Z,m),y,Z[:,3],J,900+m+s,SN)
    for c,(b,tr,inn,oo) in enumerate(M):
        e=min(SN,key=lambda e:np.mean(np.concatenate([(sn[e][c*6+j+1,q]-y[q])**2 for j,(p,q) in enumerate(inn)])))
        a=min(AL,key=lambda a:np.mean(np.concatenate([(Ridge(alpha=a).fit(RX[p],y[p]).predict(RX[q])-y[q])**2 for p,q in inn])))
        R.append(dict(b=b,m=m,n_oob_patients=len(np.unique(pid[oo])),alpha=a,epochs=e,LOCF=rm(y[oo]),ridge=rm(Ridge(alpha=a).fit(RX[tr],y[tr]).predict(RX[oo])-y[oo]),mlp=rm(sn[e][c*6,oo]-y[oo])))
    pd.DataFrame(R).to_csv(f"results_cv/audit/bootstrap_retuned_m{m}.csv",index=False); print(m,s,flush=True)

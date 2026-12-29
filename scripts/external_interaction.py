"""Exploratory: does the two-scan gain differ by nodule size? Bootstrap of the difference in gain; also inner patient-split of the NLSTt refit."""
import sys,numpy as np,pandas as pd
exec(open("scripts/external_subgroups.py").read().split("BI=rng")[0])
BI=rng.integers(0,len(u),(5000,len(u))); r=[]
for cut in(6,8,10):
    s=L[:,1]<cut
    for m,q in P.items():
        def ratio(k): 
            n=np.bincount(gi,k,len(u)); a=np.bincount(gi,k*(q-y)**2,len(u)); b=np.bincount(gi,k*y**2,len(u)); f=lambda I:(np.sqrt(a[I].sum(-1)/n[I].sum(-1))-np.sqrt(b[I].sum(-1)/n[I].sum(-1)),np.sqrt(a[I].sum(-1)/b[I].sum(-1))-1); return f(np.arange(len(u))),f(BI)
        A,B=ratio(s),ratio(~s)
        for j,nm in enumerate(("absolute","relative")): d=A[1][j]-B[1][j]; r.append(dict(cut_mm=cut,method=m,scale=nm,small=A[0][j],large=B[0][j],difference=A[0][j]-B[0][j],lo=np.percentile(d,2.5),hi=np.percentile(d,97.5)))
r=pd.DataFrame(r); r.to_csv("results_cv/external/nlstt_size_interaction.csv",index=False); print(r.round(4).to_string())
# coupling: r expected if visits were true level + independent noise, and partial view
x=Z[:,1]-Z[:,0]; print("r",np.corrcoef(x,y)[0,1],"r with first visit z1",np.corrcoef(Z[:,0],y)[0,1]); np.random.seed(0)
w=np.random.permutation(len(y)); print("pure-noise reference r = -0.5")

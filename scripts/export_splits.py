import sys; sys.path[:0]=[".","scripts"]
import numpy as np,pandas as pd; from run_supplementary import load,folds
df,ids,Z,pid=load(); R=[]
for r in range(10):
    for f,(tr,te,inn) in enumerate(folds(df,ids,r)):
        a=np.full(len(ids),-1); [a.__setitem__(q,j) for j,(p,q) in enumerate(inn)]
        assert (a[te]==-1).all() and (a[tr]>=0).all() and not set(pid[tr])&set(pid[te])
        R.append(pd.DataFrame(dict(repeat=r,outer_fold=f,trajectory_id=ids,role=np.where(a<0,"test","train"),inner_validation_fold=np.where(a<0,"",a.astype(str)))))
pd.concat(R).to_csv("results_cv/audit/cv_splits.csv",index=False); print(sum(map(len,R)),"rows; all m use these splits")

"""Table 3: units (pixels or mm) x evaluation design in the 205-trajectory cohort, MLP with 300 epochs.
Single split: the original split (seed 20260829), mean and SD over 50 training seeds. Cross-validation: the same ten sets of outer folds as the main analysis, mean over 5 training seeds."""
import sys; sys.path[:0]=[".","scripts"]
import numpy as np,pandas as pd
from run_supplementary import load,folds,plain_mlp,nn; from nlstt_adaptive_uq_experiments.data import split_trajectory_ids_by_patient
P="outputs_deeplesion_longitudinal/deeplesion_trajectories_len5.csv"; X=P.replace("len5","len5_pixels"); d=pd.read_csv(P); s=d.spacing_xyz.str.split(",").str[0].astype(float)
d["long_axis_mm"]=(d.long_axis_mm/s).round(1); d["short_axis_mm"]=(d.short_axis_mm/s).round(1); d["volume_proxy_mm3"]=np.pi/6*d.long_axis_mm*d.short_axis_mm**2; d.to_csv(X,index=False); R=[]
for unit,f in (("pixels",X),("mm",P)):
    df,ids,Z,p=load(f); y=Z[:,4]-Z[:,3]; pos={t:i for i,t in enumerate(ids)}; q=split_trajectory_ids_by_patient(df,ids,seed=20260829); a,b=[np.array([pos[t] for t in v]) for v in (q.train,q.test)]; F=[(tr,te) for r in range(10) for tr,te,_ in folds(df,ids,r)]
    for m in (1,2,3,4):
        e=np.sqrt(((plain_mlp(nn.design(Z,m),y,Z[:,3],[a]*50,177+m)[0][:,b]-y[b])**2).mean(1)); R.append(dict(evaluation="single split",diameters=unit,m=m,last_observation=np.sqrt((y[b]**2).mean()),MLP=e.mean(),sd_over_seeds=e.std(ddof=1)))
        o=plain_mlp(nn.design(Z,m),y,Z[:,3],[tr for tr,_ in F]*5,977+m)[0]; e=[np.sqrt(np.concatenate([(o[50*k+j,te]-y[te])**2 for j,(_,te) in enumerate(F)]).mean()) for k in range(5)]; R.append(dict(evaluation="cross-validation",diameters=unit,m=m,last_observation=np.sqrt((y**2).mean()),MLP=np.mean(e),sd_over_seeds=np.std(e,ddof=1)))
R=pd.DataFrame(R).sort_values(["evaluation","diameters","m"],ascending=[False,False,True]); R.to_csv("results_cv/design_table.csv",index=False); print(R.round(4).to_string())

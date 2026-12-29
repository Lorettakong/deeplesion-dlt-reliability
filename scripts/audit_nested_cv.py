import sys,pickle; sys.path[:0]=['.','scripts']
import numpy as np,run_nested_cv as R
from nlstt_adaptive_uq_experiments.data import *
df=load_deeplesion_len5_long(path='outputs_deeplesion_longitudinal/deeplesion_trajectories_len5_distinct_studies.csv',labels_path=None); ids=sorted(df.trajectory_id.unique()); pid=df.groupby('trajectory_id').patient_id.first().astype(str)
bad=0
for rep in range(10):
  seen=[]
  for f,(a,b) in enumerate(patient_group_kfold_ids(df,ids,5,seed=20261228+100*rep)):
    seen+=b; bad+=len(set(pid[a])&set(pid[b]))
    for p,q in patient_group_kfold_ids(df,a,5,seed=20261228+100*rep+10+f): bad+=len(set(pid[p])&set(pid[q]))+len((set(pid[p])|set(pid[q]))&set(pid[b]))
  assert sorted(seen)==ids
print('patient overlaps over all outer/inner folds:',bad)
te=patient_group_kfold_ids(df,ids,5,seed=20261228)[0][1]; d2=df.copy(); k=d2.trajectory_id.isin(te)&(d2.followup_index==4); d2.loc[k,'logV']+=np.random.default_rng(0).normal(5,3,k.sum())
new=R.run(d2,0); old=pickle.load(open('results_cv/s182_rep0.pkl','rb')); i=np.array([ids.index(t) for t in te]); w={}
for key in old['P']:
  a,b=old['P'][key],new['P'][key]; w[key]=max(np.abs(a['mu'][i]-b['mu'][i]).max(),np.abs(a['q'][i]-b['q'][i]).max())
o=np.setdiff1d(np.arange(len(ids)),i)
print('test-outcome perturbation: max change in that fold predictions/thresholds',max(w.values()),max(w,key=w.get),'| methods',len(w),'| other folds changed (sanity)',np.abs(old['P'][4,'MLP lam=0']['mu'][o]-new['P'][4,'MLP lam=0']['mu'][o]).max())

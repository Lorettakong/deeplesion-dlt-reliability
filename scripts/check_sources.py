"""Unit check on all DLT records, recalculation of the primary cohort from DeepLesion coordinates, cohort flow and age order."""
import sys,json; import numpy as np,pandas as pd
R=[]
for s in("train","valid","test"):
    j=json.load(open(f"data/deeplesion_dlt/{s}.json")); j=list(j.values()) if isinstance(j,dict) else j
    for p in j:
        for r in("source","target"): c=p[r+" recist coordinate"]; R.append((np.hypot(c[0]-c[2],c[1]-c[3]),np.hypot(c[4]-c[6],c[5]-c[7]),*p[r+" recist diameter"][:2],*p[r+" spacing"][:2]))
a=np.array(R); print(len(a),"records; within 0.15 of pixel distance (long, short):",(np.abs(a[:,2:4]-a[:,:2])<.15).mean(0).round(5),"; of mm distance:",(np.abs(a[:,2:4]-a[:,:2]*a[:,4:5])<.15).mean(0).round(5),"; largest pixel gap",np.abs(a[:,2:4]-a[:,:2]).max().round(3),"; x spacing equals y:",(a[:,4]==a[:,5]).all())
D="outputs_deeplesion_longitudinal/"; f=pd.read_csv(D+"deeplesion_trajectories_len5.csv"); s=pd.read_csv(D+"deeplesion_trajectories_len5_distinct_studies.csv"); c=s[s.followup_index<5]; q=pd.read_csv("data/raw/DL_info.csv"); q["key"]=q.File_name.str.replace(r"_(\d+)\.png$",r"/\1.png",regex=True); G=dict(list(q.groupby("key"))); m=0
for r in c.itertuples():
    e=[]
    for z in G[r.recist_slice].itertuples(): x=[float(t) for t in z.Measurement_coordinates.split(",")]; k=float(z.Spacing_mm_px_.split(",")[0]); e.append((abs(np.hypot(x[0]-x[2],x[1]-x[3])*k-r.long_axis_mm),abs(np.hypot(x[4]-x[6],x[5]-x[7])*k-r.short_axis_mm)))
    m=max(m,max(min(e,key=sum)))
print("primary visits",len(c),"largest difference after recalculation",round(m,3),"mm")
n=f.groupby("trajectory_id").study_id.nunique(); g=f[f.followup_index<5].groupby("trajectory_id").study_id.nunique(); g=g[g<5].index
print("five series:",f.trajectory_id.nunique(),f.patient_id.nunique(),"| repeats in first five",len(g),"excluded",(n[g]<5).sum(),"kept",(n[g]>=5).sum(),"| primary",s.trajectory_id.nunique(),s.patient_id.nunique())
A=q.groupby(["Patient_index","Study_index"]).Patient_age.first().reset_index().dropna(); x=A.groupby("Patient_index").Patient_age.diff().dropna(); print("age, all patients:",len(x),"up",(x>0).sum(),"same",(x==0).sum(),"down",(x<0).sum())
v=c.merge(A,left_on=["patient_id","study_id"],right_on=["Patient_index","Study_index"]).sort_values(["trajectory_id","followup_index"]); x=v.groupby("trajectory_id").Patient_age.diff().dropna(); print("age, primary cohort:",len(x),"up",(x>0).sum(),"same",(x==0).sum(),"down",(x<0).sum())

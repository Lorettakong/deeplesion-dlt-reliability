"""Match each visit of the primary cohort to its DeepLesion annotation and run automatic consistency checks.
usage: check_trajectories.py DL_info.csv"""
import sys, json, numpy as np, pandas as pd
D="outputs_deeplesion_longitudinal/"; import os; os.makedirs("results_cv/audit",exist_ok=True)
c=pd.read_csv(D+"deeplesion_trajectories_len5_distinct_studies.csv"); c=c[c.followup_index<5].copy()
q=pd.read_csv(sys.argv[1]); q["key"]=q.File_name.str.replace(r"_(\d+)\.png$",r"/\1.png",regex=True); G=dict(list(q.groupby("key")))
rows=[];miss=0;out={}
for t,g in c.groupby("trajectory_id"):
    vs=[]
    for r in g.sort_values("followup_index").itertuples():
        cand=G.get(r.recist_slice); b=None
        if cand is not None:
            la=r.long_axis_mm/float(r.spacing_xyz.split(",")[0]); sa=r.short_axis_mm/float(r.spacing_xyz.split(",")[0])
            dd=[abs(float(s.split(",")[0])-la)+abs(float(s.split(",")[1])-sa) for s in cand.Lesion_diameters_Pixel_]
            i=int(np.argmin(dd)); b=cand.iloc[i] if dd[i]<.3 else None
        if b is None: miss+=1; continue
        f=lambda s:[float(x) for x in str(s).split(",")]
        vs.append(dict(v=int(r.followup_index),study=int(r.study_id),img=r.recist_slice,k=int(b.Key_slice_index),rng=f(b.Slice_range),xy=f(b.Measurement_coordinates),L=round(r.long_axis_mm,1),S=round(r.short_axis_mm,1),sp=float(r.spacing_xyz.split(",")[0]),sz=float(r.spacing_xyz.split(",")[2]),loc=f(b.Normalized_lesion_location),noisy=int(b.Possibly_noisy),age=b.Patient_age,type=int(b.Coarse_lesion_type),win=f(b.DICOM_windows),pid=int(b.Patient_index)))
    out[t]=vs
    A=np.array([v["loc"] for v in vs]); md=np.median(A,0); ty={v["type"] for v in vs if v["type"]>0}
    imgs=[v["img"] for v in vs]
    rows.append(dict(trajectory_id=t,n=len(vs),patient=vs[0]["pid"],max_xy=np.abs(A-md)[:,:2].max(),max_z=np.abs(A-md)[:,2].max(),types=len(ty),noisy=sum(v["noisy"] for v in vs),dup_img=len(set(imgs))<len(imgs),same_diam=len({(v["L"],v["S"]) for v in vs})<len(vs),max_step=max(abs(np.log(vs[i+1]["L"]/vs[i]["L"])) for i in range(len(vs)-1)),one_patient=len({v["pid"] for v in vs})==1))
R=pd.DataFrame(rows); print("unmatched visits",miss,"cases",len(R)); print(R.describe().round(3).T.to_string()); print(R[["dup_img","same_diam","one_patient"]].sum())
R["flag"]=(R.max_xy>.15)|(R.max_z>.1)|(R.types>1)|(R.noisy>0)|R.dup_img|R.same_diam
print("flags: xy",(R.max_xy>.15).sum(),"z",(R.max_z>.1).sum(),"types",(R.types>1).sum(),"noisy",(R.noisy>0).sum(),"any",R.flag.sum())
R.to_csv("results_cv/audit/trajectory_checks.csv",index=False); print(R[R.flag].round(3).to_string())

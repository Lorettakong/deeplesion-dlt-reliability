"""Every outer-test prediction and interval of the DeepLesion analyses as CSV (interval = predicted change +/- half-width)."""
import glob,pickle,sys; sys.path[:0]=[".","scripts"]; import pandas as pd
from run_supplementary import load
ids=load()[1]
for co,extra in(("s182",True),("s205",False)):
    T=[]
    for f in sorted(glob.glob(f"results_cv/{co}_rep*.pkl"))+(sorted(glob.glob("results_cv/supp/extra_rep*.pkl")) if extra else []):
        r=pickle.load(open(f,"rb")); rep=int(f.split("rep")[-1][:-4]); names=r.get("ids",ids)
        for (m,k),q in r["P"].items():
            s=q.get("sd"); s=1 if s is None or pd.isna(s).any() else s
            T.append(pd.DataFrame(dict(repeat=rep,trajectory_id=names,m=m,method=k.replace(" lam="," lambda="),observed=r["y"],predicted=q["mu"],predicted_sd=q.get("sd"),half80=q["q"][:,0],half90=q["q"][:,1],half95=q["q"][:,2],pit=q.get("pit"),log_density=q.get("lp"))))
    T=pd.concat(T); T.round(6).to_csv(f"results_cv/predictions_{co}.csv.gz",index=False); print(co,len(T))

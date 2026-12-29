"""Rebuild trajectory-level body-site groups from the public LesaNet text-mined labels.
Usage: make_site_labels.py DL_info.csv text_mined_labels_171_and_split.json"""
import json, sys
import numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1]); j = json.load(open(sys.argv[2])); T = j["term_list"]
L = {}
for s in ("train", "val", "test"):
    for i, r in zip(j[f"{s}_lesion_idxs"], j[f"{s}_relevant_labels"]): L[i] = {T[k] for k in r}
q = d.Lesion_diameters_Pixel_.str.split(",", expand=True).astype(float)
sp = d.Spacing_mm_px_.str.split(",", expand=True).astype(float)[0]
c = pd.DataFrame(dict(idx=np.arange(len(d)), p=d.Patient_index, s=d.Study_index, n=d.Series_ID, a=q[0] * sp, b=q[1] * sp, coarse=d.Coarse_lesion_type))
r = pd.read_csv("outputs_deeplesion_longitudinal/deeplesion_trajectories_len5.csv")
r = r.assign(p=r.patient_id.astype(int), s=r.study_id.astype(int), n=r.scan_id.astype(int)).merge(c, on=["p", "s", "n"], how="left")
r["gap"] = (r.a - r.long_axis_mm).abs() + (r.b - r.short_axis_mm).abs()
r = r.sort_values("gap").drop_duplicates(["trajectory_id", "followup_index"]); r = r[r.gap < .2]
CHEST = {"chest", "lung", "right lung", "left lung", "mediastinum", "pleura", "hilum", "chest wall", "axilla", "breast"}
ABD = {"abdomen", "upper abdomen", "liver", "kidney", "retroperitoneum", "spleen", "pancreas", "adrenal gland", "mesentery", "gallbladder", "right hepatic lobe", "left hepatic lobe"}
rows = []
for t, g in r.groupby("trajectory_id"):
    lab = [L[i] for i in g.idx if i in L]; ch = sum(bool(x & CHEST) for x in lab); ab = sum(bool(x & ABD) for x in lab)
    co = g.coarse[g.coarse > 0]
    if ch or ab: grp = "chest_or_lung" if ch > ab else "abdomen_or_liver"
    elif len(co): grp = {5: "chest_or_lung", 3: "chest_or_lung", 2: "abdomen_or_liver", 4: "abdomen_or_liver", 6: "abdomen_or_liver"}.get(co.mode()[0], "other")
    else: grp = "other"
    rows.append(dict(trajectory_id=t, body_region_group=grp, matched_lesions=len(g), labelled_lesions=len(lab), terms="|".join(sorted(set().union(*lab)) if lab else [])))
o = pd.DataFrame(rows); o.to_csv("outputs_deeplesion_longitudinal/site_labels_rebuilt.csv", index=False); print(o.body_region_group.value_counts().to_dict(), "unlabelled", (o.labelled_lesions == 0).sum())

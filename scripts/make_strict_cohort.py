"""Primary cohort: at least five distinct StudyIDs. Repeated series of one study count once
(lowest ScanID is kept); the first five distinct studies are then used as T0-T4."""
import pandas as pd
D = "outputs_deeplesion_longitudinal/"
d = pd.read_csv(D + "deeplesion_trajectories_len5.csv").sort_values(["trajectory_id", "followup_index"])
d = d.drop_duplicates(["trajectory_id", "study_id"])
d["followup_index"] = d.groupby("trajectory_id").cumcount()
d = d[d.groupby("trajectory_id").study_id.transform("nunique") >= 5]
d.to_csv(D + "deeplesion_trajectories_len5_distinct_studies.csv", index=False)
print(d.trajectory_id.nunique(), "trajectories,", d.patient_id.nunique(), "patients")

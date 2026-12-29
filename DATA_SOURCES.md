# Data sources, versions and licences

`python scripts/fetch_data.py` downloads every input file below and stops if a sha256 differs. No CT images are needed.

| Data | Official source | Files used | Version | Terms |
|---|---|---|---|---|
| DeepLesion | https://nihcc.app.box.com/v/DeepLesion (NIH Clinical Center) | `DL_info.csv` | sha256 a8f57b4b…e38995c, 8,479,888 bytes | FAQ item 7: "The usage of the data set is unrestricted." Please cite Yan et al. 2018 and link to the site. |
| Deep Lesion Tracker (DLT) | https://github.com/JimmyCai91/DLT | `data/train.json`, `valid.json`, `test.json` | commit ec886e8 | CC BY-SA 4.0 |
| LesaNet labels | https://github.com/rsummers11/CADLab (LesaNet/program_data) | `text_mined_labels_171_and_split.json` | commit e6963e8 | no separate licence file; downloaded, not redistributed |
| NLSTt | https://github.com/liaw05/STMixer | `data/registration coordinates/data.csv`, three `growth_nodule_*0208.csv` files, `data/original coordinates/dataset_part_2301.csv` | commit c465f7f | repository: Apache 2.0. Source trial data: NLST, https://doi.org/10.7937/TCIA.HMQ8-J677, CC BY 4.0 |

The Box site cannot be scripted, so `DL_info.csv` is fetched from a public GitHub copy at a fixed commit. That file is byte-identical to a second public copy (Hugging Face, farrell236/DeepLesion). The official file has the same reported size (8.1 MB); compare its sha256 if you download it yourself.

Access: all sources are public. No registration or application is needed.

# Derived data in this repository

| File | Content | Licence |
|---|---|---|
| `outputs_deeplesion_longitudinal/*.csv` | lesion trajectories, sizes in mm, body-site groups | CC BY-SA 4.0 (adapted from DLT; changes: pairs linked into trajectories, diameters converted from pixels to mm) |
| `results_cv/predictions_s182.csv.gz`, `predictions_s205.csv.gz` | every outer-test prediction, standard deviation and interval | CC BY-SA 4.0 |
| `results_cv/audit/cv_splits.csv` | outer and inner fold of every trajectory in every repeat | CC BY-SA 4.0 |
| `results_cv/external/nlstt_predictions.csv.gz` | cross-validated predictions and intervals per nodule | CC BY 4.0 (derived from NLSTt / NLST) |
| all other files in `results_cv/` | summary tables | CC BY 4.0 |

Patient, study and nodule numbers are the anonymous index numbers of the public sources. The code is under the MIT licence (`LICENSE`).

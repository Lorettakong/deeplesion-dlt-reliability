# Lesion-size forecasting from sparse longitudinal CT: a benchmark against the last-observation baseline

Code, derived data and numerical results for the manuscript of the same title (Lingfei Kong). Release v2.0.0.

This release replaces the code of the preprint arXiv:2609.21197, which is kept in the branch `preprint-v1` (commit 815aa3e). The preprint read the DLT lesion diameters as millimetres although they are pixels, and used one test split. Do not use its numbers.

## Run

Python 3.13, two CPU cores, no GPU, about 100 MB of downloads and files, about 75 minutes. Tested on Linux.

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    ./run_all.sh

`run_all.sh` downloads the public input files at fixed versions, checks their sha256, builds the cohorts and repeats every analysis, table and figure. All seeds are fixed in the scripts (base seed 20261228). On another processor or library version the last digits of the neural-network results can differ.

The full analysis was rerun from the public sources on 29 December 2026; the numbers in the manuscript are from that run. If the script stops, start it again: finished steps are skipped.

To inspect results without rerunning, open the CSV files below.

## Where each result comes from

| Manuscript item | Script | Output |
|---|---|---|
| Unit check, cohort flow, age order | `check_sources.py`, `check_trajectories.py` | `results_cv/audit/source_checks.txt`, `trajectory_checks.csv` |
| Table 1, Fig 2 | `run_nested_cv.py`, `summarize_nested_cv.py`, `run_supplementary.py extra` | `results_cv/summary_metrics.csv`, `summary_paired.csv`, `supp/extra_models.csv` |
| Table 2, Fig 4 | `summarize_nested_cv.py`, `audit_uncertainty.py` | `results_cv/summary_metrics.csv`, `audit/coverage_levels.csv` |
| Table 3 | `run_design_table.py` | `results_cv/design_table.csv` |
| Table 4 and external text | `run_external_nlstt.py`, `external_subgroups.py`, `external_interaction.py`, `external_size_checks.py` | `results_cv/external/` |
| Fig 3 | `run_supplementary.py other` | `results_cv/supp/horizon.csv`, `curve.csv` |
| Fig 5 | `run_nested_cv.py` | `results_cv/summary_metrics.csv`, `summary_selection.csv` |
| Fig 6 | `summarize_supplementary.py`, `run_supplementary.py boot` | `results_cv/supp/subsets.csv`, `bootstrap_refit_summary.csv` |
| Bootstrap with tuning repeated | `run_bootstrap_retuned.py` | `results_cv/audit/bootstrap_retuned_*.csv` |
| Split conformal, alternative metrics, smoothed baseline | `run_split_conformal.py` | `audit/split_conformal.csv`, `alternative_metrics.csv`, `external/smoothed_baseline.csv` |
| S1 Table | `make_s1.py` | `figures_out/S1_Table.xlsx` |
| Leakage tests | `audit_nested_cv.py`, `audit_extra_models.py` | printed; `audit/cv_splits.csv` |
| Sensitivity to flagged trajectories and series choice | `audit_cohort_sensitivity.py` | `audit/without_flagged.csv`, `highest_series.csv` |

## Predictions

`results_cv/predictions_s182.csv.gz` (primary cohort) and `predictions_s205.csv.gz` (sensitivity cohort) hold every outer-test prediction. Columns: `repeat`, `trajectory_id`, `m` (number of scans), `method`, `observed` and `predicted` (change in log volume from T3 to T4), `predicted_sd` (methods with a predictive distribution), `half80`, `half90`, `half95` (half-widths of the conformal intervals, so the interval is `predicted` ± half-width), `pit`, `log_density`. `lambda=` in a method name is the weight of the Gompertz-inspired penalty; `lambda=0` is the model reported as "MLP" or "MC dropout". `results_cv/external/nlstt_predictions.csv.gz` holds the cross-validated predictions in NLSTt.

## Data and licences

See `DATA_SOURCES.md`. Code: MIT. Trajectories and predictions derived from DLT: CC BY-SA 4.0.

## AI use

Claude (Anthropic) was used to audit, write and run code in this release. See the manuscript for details.

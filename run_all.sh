#!/usr/bin/env bash
# Full rerun from the public sources. About 75 minutes on two CPU cores, no GPU.
# Finished steps leave a marker in .done/ and are skipped if the script is started again; delete .done/ to repeat everything.
set -euo pipefail; cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1; PY=${PYTHON:-python3}; mkdir -p .done results_cv/supp results_cv/audit results_cv/external figures_out
D=outputs_deeplesion_longitudinal; N="data/raw/nlstt"; T="$N/registration coordinates/data.csv"; I=data/raw/DL_info.csv
step() { local n=$1; shift; [ -e ".done/$n" ] && return 0; echo ">> $n"; "$PY" "$@" > ".done/$n.log" 2>&1 || { echo "FAILED: $n"; tail -20 ".done/$n.log"; return 1; }; touch ".done/$n"; }
both() { "$1" & local a=$!; "$2" & local b=$!; wait $a; wait $b; }
step fetch scripts/fetch_data.py; step cohort scripts/prepare_deeplesion_longitudinal.py; step strict scripts/make_strict_cohort.py
step sites scripts/make_site_labels.py $I data/raw/text_mined_labels_171_and_split.json; step sources scripts/check_sources.py; cp .done/sources.log results_cv/audit/source_checks.txt
step trajectories scripts/check_trajectories.py $I; step tests -m unittest discover -s tests
for r in 0 1 2 3 4 5 6 7 8 9; do
  a() { step cv182_$r scripts/run_nested_cv.py --cohort s182 --csv $D/deeplesion_trajectories_len5_distinct_studies.csv --reps $r --out results_cv; }
  b() { step cv205_$r scripts/run_nested_cv.py --cohort s205 --csv $D/deeplesion_trajectories_len5.csv --reps $r --out results_cv; }; both a b; done
step cv_summary scripts/summarize_nested_cv.py results_cv s182 s205
a() { step extra_a scripts/run_supplementary.py extra --reps 0 1 2 3 4; }; b() { step extra_b scripts/run_supplementary.py extra --reps 5 6 7 8 9; }; both a b
a() { step other scripts/run_supplementary.py other; }; b() { step boot scripts/run_supplementary.py boot; }; both a b
step supp_summary scripts/summarize_supplementary.py results_cv $I
a() { step retuned_1 scripts/run_bootstrap_retuned.py 1 500; }; b() { step retuned_4 scripts/run_bootstrap_retuned.py 4 500; }; both a b
step design scripts/run_design_table.py
a() { step ext scripts/run_external_nlstt.py "$T"; }; b() { step ext_sub scripts/external_subgroups.py "$T"; step ext_int scripts/external_interaction.py "$T"; step ext_size scripts/external_size_checks.py $N; }; both a b
step audit_cv scripts/audit_nested_cv.py; step audit_extra scripts/audit_extra_models.py; step audit_cohort scripts/audit_cohort_sensitivity.py; step audit_unc scripts/audit_uncertainty.py results_cv
step split_conformal scripts/run_split_conformal.py "$T"
step splits scripts/export_splits.py; step predictions scripts/export_predictions.py
step figures scripts/make_figures.py results_cv $I figures_out; step tables scripts/make_tables.py figures_out; step s1 scripts/make_s1.py figures_out; echo "All steps finished."

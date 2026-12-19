#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python scripts/fetch_data.py test_sets pilot_posteriors public_test_sets binary_test_sets independent_models pilot_positives
python scripts/selective_review.py
python scripts/exact_audit.py
python scripts/audit_designs.py
python scripts/mhs_all_rare_labels.py
python scripts/pilot_size.py
python scripts/audit_coverage.py --repetitions 2000
python scripts/reanalyses.py
python scripts/table2_intervals.py
python scripts/deviation_terms.py
python scripts/cifar10n_networks.py
python scripts/binary_experiments.py
python scripts/independent_models.py
python scripts/budget_grid.py
python scripts/posterior_clipping.py
python scripts/rank_inversions.py
python scripts/make_tables.py
python scripts/make_figures.py
python scripts/check_against_paper.py

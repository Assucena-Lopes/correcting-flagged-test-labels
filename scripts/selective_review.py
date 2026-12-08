import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import (OUTPUTS, REVIEW_BUDGETS, columns, hard_predictions, load_test_set, review_orders,
                                 splits)

RULES = ("threshold_0.5", "per_label")
POPULATIONS = ("all", "mask")


def deviation_rows(test, rule, population, random_orders):
    preds = hard_predictions(test, rule)
    names = sorted(preds)
    yo, yr = test["observed"], test["reference"]
    n, n_labels = yo.shape
    n_pairs_total = n * n_labels
    cols = columns(test, population)
    in_pop = np.zeros((n, n_labels), bool)
    in_pop[:, cols] = True
    errors = np.flatnonzero(((yo != yr) & in_pop).ravel())
    n_pairs = n * len(cols)
    favor = {m: preds[m].ravel()[errors] == yo.ravel()[errors] for m in names}
    rows = []
    for detector, rep, order in review_orders(test, random_orders):
        position = np.empty(n_pairs_total, int)
        position[order] = np.arange(n_pairs_total)
        error_position = position[errors]
        for budget in REVIEW_BUDGETS:
            k = int(round(budget * n_pairs_total))
            remaining = error_position >= k
            for m in names:
                n_favor = int((favor[m] & remaining).sum())
                n_against = int((~favor[m] & remaining).sum())
                rows.append(dict(config=test["name"], split=test["split"], rule=rule, population=population,
                                 detector=detector, repetition=rep, budget=budget, n_reviewed=k,
                                 errors_fixed=int((~remaining).sum()), label_errors=len(errors), model=m,
                                 errors_in_favor=n_favor, errors_against=n_against,
                                 deviation=(n_favor - n_against) / n_pairs))
    return rows


def error_kind_rows(test):
    preds = hard_predictions(test, "threshold_0.5")
    names = sorted(preds)
    yo, yr = test["observed"].ravel(), test["reference"].ravel()
    n_pairs = yo.size
    error = yo != yr
    order = next(o for d, _, o in review_orders(test, 0) if d == "self_confidence")
    instance = np.repeat(np.arange(test["observed"].shape[0]), test["observed"].shape[1])
    rows, reach = [], []
    for budget in REVIEW_BUDGETS:
        k = int(round(budget * n_pairs))
        reviewed = np.zeros(n_pairs, bool)
        reviewed[order[:k]] = True
        remaining = error & ~reviewed
        for kind, sel in (("observed_positive_denied", remaining & (yo == 1)), ("reference_positive_omitted", remaining & (yo == 0))):
            rows.append(dict(config=test["name"], split=test["split"], budget=budget, kind=kind, remaining_errors=int(sel.sum()),
                             in_favor=float(np.mean([((preds[m].ravel() == yo) & sel).sum() for m in names])),
                             against=float(np.mean([((preds[m].ravel() == yr) & sel).sum() for m in names]))))
        if budget > 0:
            reached = len(np.unique(instance[reviewed]))
            reach.append(dict(config=test["name"], split=test["split"], budget=budget, instances=test["observed"].shape[0],
                              instances_reached=reached, fraction_reached=reached / test["observed"].shape[0]))
    return rows, reach


def panel_rows(test):
    rows = []
    yo, yr = test["observed"], test["reference"]
    for rule in RULES:
        preds = hard_predictions(test, rule)
        for m in sorted(preds):
            p = preds[m]
            tp = int(((p == 1) & (yr == 1)).sum())
            rows.append(dict(config=test["name"], split=test["split"], rule=rule, model=m,
                             accuracy_reference=float((p == yr).mean()), accuracy_observed=float((p == yo).mean()),
                             predicted_positive_fraction=float(p.mean()), sensitivity=tp / max(1, int((yr == 1).sum())),
                             prevalence_observed=float(yo.mean()), prevalence_reference=float(yr.mean())))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-orders", type=int, default=50)
    args = parser.parse_args()
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    rows, kinds, reach, panel = [], [], [], []
    for name, split in splits():
        test = load_test_set(name, split)
        for rule in RULES:
            for population in POPULATIONS:
                n_random = args.random_orders if (rule, population) == ("threshold_0.5", "all") else 0
                rows += deviation_rows(test, rule, population, n_random)
        k, r = error_kind_rows(test)
        kinds += k
        reach += r
        panel += panel_rows(test)
        print(f"{name} split {split}", flush=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "selective_review.csv.gz", index=False)
    pd.DataFrame(kinds).to_csv(OUTPUTS / "selective_review_error_kinds.csv", index=False)
    pd.DataFrame(reach).to_csv(OUTPUTS / "selective_review_instances.csv", index=False)
    pd.DataFrame(panel).to_csv(OUTPUTS / "model_panel.csv", index=False)


if __name__ == "__main__":
    main()

import os

for _key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review import build as B
from flagged_review.core import OUTPUTS, design, llm_folds, load_test_set

MIN_SPACING = 0.01
BUDGET = 0.05
RULES = {"mhs": ("all", "any"), "goemotions": ("half",), "coco": ("captions", "instances")}


def risk_row(test, method, q, removed):
    f = test["observed"] != test["reference"]
    pi = design(np.sqrt(q * (1 - q)), BUDGET)
    assert np.all(pi > 0) and np.isclose(pi.mean(), BUDGET)
    return dict(config=test["name"], split=test["split"], method=method, knots_removed=removed,
                rmse=100 * np.sqrt((((1 - pi) / pi) * (f - q) ** 2).sum()) / q.size,
                mean_abs_change_vs_archive=np.abs(q - test["posterior_q"]).mean())


def llm_rows():
    x, obs, ref = B.load_llm()
    test = load_test_set("llm_half", 0)
    assert np.array_equal(test["observed"], obs) and np.array_equal(test["reference"], ref)
    q, removed = np.zeros_like(test["posterior_q"]), 0
    for i, f in enumerate(llm_folds()):
        train, rows, pilot = f["train"], f["test"], f["pilot"]
        u_train = B.out_of_fold(x[train], obs[train], i + 1)
        q[rows], k = B.calibrated_detector(x[train], obs[train], ref[train], pilot, u_train, x[rows], obs[rows], test["probs"]["M3"][rows], i + 1,
                                           min_spacing=MIN_SPACING, with_knots_removed=True)
        removed += k
    return [risk_row(test, "spaced", q, removed)]


def split_rows(dataset, split):
    rows = []
    _, x, obs, refs, _ = next(B.datasets(split, only=(dataset,)))
    train, _, test_rows, pilot, _ = B.split_indices(len(x), split, dataset)
    print(dataset, split, flush=True)
    u_train = B.out_of_fold(x[train], obs[train], split).astype(np.float32).astype(float)
    for rule in RULES[dataset]:
        name = f"{dataset}_{rule}"
        test = load_test_set(name, split)
        assert np.array_equal(test["reference"], refs[rule][test_rows])
        assert np.array_equal(test["observed"], obs[test_rows])
        for method, spacing in ((("original", 0.0), ("spaced", MIN_SPACING)) if name == "mhs_all" else (("spaced", MIN_SPACING),)):
            q, k = B.calibrated_detector(x[train], obs[train], refs[rule][train], pilot, u_train, x[test_rows], obs[test_rows],
                                         test["probs"]["M3"], split, min_spacing=spacing, with_knots_removed=True)
            rows.append(risk_row(test, method, q, k))
    return rows


def main():
    B.JOBS = 2
    rows = []
    for dataset in ("mhs", "goemotions", "coco"):
        for split in (1, 2, 3):
            rows += split_rows(dataset, split)
    rows += llm_rows()
    pd.DataFrame(rows).to_csv(OUTPUTS / "knot_spacing.csv", index=False)


if __name__ == "__main__":
    main()

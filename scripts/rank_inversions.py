import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import OUTPUTS, detector_order, hard_predictions, load_test_set, splits


def gaps(scores):
    return np.array([scores[i] - scores[j] for i, j in combinations(range(len(scores)), 2)])


def main():
    rows = []
    for name, split in splits():
        t = load_test_set(name, split)
        y, obs = t["reference"], t["observed"]
        n = y.size
        idx = detector_order(t["self_confidence"], t["seed_key"])[:round(.05 * n)]
        review = obs.copy()
        review.flat[idx] = y.flat[idx]
        for rule in ("threshold_0.5", "per_label"):
            preds = list(hard_predictions(t, rule).values())
            reference, before, after = (np.array([np.count_nonzero(p == lab) for p in preds]) for lab in (y, obs, review))
            base = gaps(reference)
            d0, d5 = (before - reference) * 100 / n, (after - reference) * 100 / n
            rows.append(dict(config=name, split=split, rule=rule, models=len(preds), comparisons=np.count_nonzero(base),
                             inv0=np.sum(base * gaps(before) < 0), inv5=np.sum(base * gaps(after) < 0),
                             above=np.sum(d5 > 0), rose=np.sum(d5 > d0), farther=np.sum(abs(d5) > abs(d0)),
                             sensitivity=np.mean([p[y == 1].mean() for p in preds]), mean0=d0.mean(), mean5=d5.mean(),
                             rmse0=np.sqrt((d0 ** 2).mean()), rmse5=np.sqrt((d5 ** 2).mean())))
    pd.DataFrame(rows).to_csv(OUTPUTS / "rank_inversions.csv", index=False)


if __name__ == "__main__":
    main()

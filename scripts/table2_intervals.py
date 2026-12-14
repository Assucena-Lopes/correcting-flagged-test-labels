import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import CONFIGS, OUTPUTS, detector_order, hard_predictions, load_test_set, model_names

RESAMPLES = 2000
BUDGET = 0.05
ROWS = ("no review", "selective review")


def contributions(test, rule):
    yo, yr = test["observed"], test["reference"]
    n, n_labels = yo.shape
    predictions = hard_predictions(test, rule)
    order = detector_order(test["self_confidence"], test["seed_key"])
    k = int(round(BUDGET * yo.size))
    reviewed = yo.ravel().copy()
    reviewed[order[:k]] = yr.ravel()[order[:k]]
    labels = {"no review": yo, "selective review": reviewed.reshape(n, n_labels)}
    names = model_names(test)
    return {row: np.mean([((predictions[m] == lab).astype(float) - (predictions[m] == yr)).sum(1) for m in names], 0) / n_labels
            for row, lab in labels.items()}


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    out, by_split = [], []
    for rule in ("threshold_0.5", "per_label"):
        for name, splits in CONFIGS:
            resampled, point, per_split = ({row: [] for row in ROWS} for _ in range(3))
            for split in splits:
                test = load_test_set(name, split)
                c = contributions(test, rule)
                n = len(test["observed"])
                w = np.random.default_rng([5301, *test["seed_key"]]).multinomial(n, np.full(n, 1 / n), size=RESAMPLES) / n
                for row, v in c.items():
                    r = 100 * (w @ v)
                    resampled[row].append(r)
                    point[row].append(100 * v.mean())
                    per_split[row].append(np.percentile(r, [2.5, 97.5]))
                    by_split.append(dict(rule=rule, config=name, row=row, split=split, instances=n, deviation_pp=100 * float(v.mean()),
                                         low=float(per_split[row][-1][0]), high=float(per_split[row][-1][1])))
            for row in ROWS:
                low, high = np.percentile(np.mean(resampled[row], 0), [2.5, 97.5])
                low_mean, high_mean = np.mean(per_split[row], 0)
                out.append(dict(rule=rule, config=name, row=row, deviation_pp=float(np.mean(point[row])), low=float(low), high=float(high),
                                splits=len(splits), excludes_zero=bool(low > 0 or high < 0),
                                excludes_zero_in_each_split=bool(all(a > 0 or b < 0 for a, b in per_split[row])),
                                low_mean_of_splits=float(low_mean), high_mean_of_splits=float(high_mean),
                                width_ratio_mean_of_splits=float((high_mean - low_mean) / (high - low))))
    frame = pd.DataFrame(out)
    frame.to_csv(OUTPUTS / "table2_intervals.csv", index=False)
    pd.DataFrame(by_split).to_csv(OUTPUTS / "table2_intervals_by_split.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()

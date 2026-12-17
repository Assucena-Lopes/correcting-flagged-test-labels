import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.build import DATASET_INDEX, split_indices
from flagged_review.core import CONFIGS, DATASET_SIZES, OUTPUTS, dataset_of, detector_order, hard_predictions, load_test_set, model_names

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


def corpus_indices(name, splits):
    corpus = dataset_of(name)
    return corpus, {split: split_indices(DATASET_SIZES[corpus], split, corpus)[2] for split in splits}


def joint_weights(corpus, union):
    return np.random.default_rng([5721, DATASET_INDEX[corpus]]).multinomial(len(union), np.full(len(union), 1 / len(union)),
                                                                          size=RESAMPLES).astype(float)


def split_overlap():
    rows = []
    for name, splits in CONFIGS:
        if len(splits) < 2:
            continue
        corpus, idx = corpus_indices(name, splits)
        for a in splits:
            for b in splits:
                if a < b:
                    rows.append(dict(config=name, corpus=corpus, split_a=a, split_b=b, instances=len(idx[a]),
                                     shared=len(np.intersect1d(idx[a], idx[b])),
                                     shared_fraction=len(np.intersect1d(idx[a], idx[b])) / len(idx[a])))
    return pd.DataFrame(rows)


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    out, by_split = [], []
    weights = {}
    for rule in ("threshold_0.5", "per_label"):
        for name, splits in CONFIGS:
            resampled, point, per_split, joint = ({row: [] for row in ROWS} for _ in range(4))
            if len(splits) > 1:
                corpus, idx = corpus_indices(name, splits)
                union = np.unique(np.concatenate(list(idx.values())))
                if corpus not in weights:
                    weights[corpus] = joint_weights(corpus, union)
            for split in splits:
                test = load_test_set(name, split)
                c = contributions(test, rule)
                n = len(test["observed"])
                w = np.random.default_rng([5301, *test["seed_key"]]).multinomial(n, np.full(n, 1 / n), size=RESAMPLES) / n
                if len(splits) > 1:
                    assert len(idx[split]) == n
                    ws = weights[corpus][:, np.searchsorted(union, idx[split])]
                for row, v in c.items():
                    r = 100 * (w @ v)
                    resampled[row].append(r)
                    joint[row].append(100 * (ws @ v) / ws.sum(1) if len(splits) > 1 else r)
                    point[row].append(100 * v.mean())
                    per_split[row].append(np.percentile(r, [2.5, 97.5]))
                    by_split.append(dict(rule=rule, config=name, row=row, split=split, instances=n, deviation_pp=100 * float(v.mean()),
                                         low=float(per_split[row][-1][0]), high=float(per_split[row][-1][1])))
            for row in ROWS:
                low, high = np.percentile(np.mean(resampled[row], 0), [2.5, 97.5])
                low_mean, high_mean = np.mean(per_split[row], 0)
                low_joint, high_joint = np.percentile(np.mean(joint[row], 0), [2.5, 97.5])
                out.append(dict(rule=rule, config=name, row=row, deviation_pp=float(np.mean(point[row])), low=float(low), high=float(high),
                                splits=len(splits), excludes_zero=bool(low > 0 or high < 0),
                                excludes_zero_in_each_split=bool(all(a > 0 or b < 0 for a, b in per_split[row])),
                                low_mean_of_splits=float(low_mean), high_mean_of_splits=float(high_mean),
                                width_ratio_mean_of_splits=float((high_mean - low_mean) / (high - low)),
                                low_joint=float(low_joint), high_joint=float(high_joint),
                                excludes_zero_joint=bool(low_joint > 0 or high_joint < 0),
                                width_ratio_joint=float((high_joint - low_joint) / (high - low))))
    frame = pd.DataFrame(out)
    frame.to_csv(OUTPUTS / "table2_intervals.csv", index=False)
    pd.DataFrame(by_split).to_csv(OUTPUTS / "table2_intervals_by_split.csv", index=False)
    split_overlap().to_csv(OUTPUTS / "split_overlap.csv", index=False)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()

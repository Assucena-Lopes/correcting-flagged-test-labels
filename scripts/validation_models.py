import os

for _key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review import build as B
from flagged_review.core import OUTPUTS, detector_order, load_test_set

OUT = OUTPUTS / "validation_models"
PENALTIES = (0.1, 1., 10.)
NEIGHBOURS = (10, 25, 50, 100)
THRESHOLDS = np.arange(1, 102) / 100
CONFIGS = (("mhs", "all"), ("goemotions", "half"))


def candidates(x, y, train, valid, test):
    both = np.r_[valid, test]
    for c in PENALTIES:
        yield "LR", c, B.logistic(x[train], y[train], x[both], c)
    ix = NearestNeighbors(n_neighbors=max(NEIGHBOURS), metric="cosine", algorithm="brute").fit(x[train]).kneighbors(x[both], return_distance=False)
    for k in NEIGHBOURS:
        yield "KNN", k, y[train][ix[:, :k]].mean(1)


def scores_by_threshold(scores, observed):
    all_scores = np.sort(scores.ravel())
    positives = np.sort(scores[observed == 1])
    predicted = len(all_scores) - np.searchsorted(all_scores, THRESHOLDS)
    tp = len(positives) - np.searchsorted(positives, THRESHOLDS)
    return {"F1": 2 * tp / (predicted + len(positives)), "Acc": 1 - (predicted + len(positives) - 2 * tp) / len(all_scores)}


def main():
    B.JOBS = 3
    OUT.mkdir(parents=True, exist_ok=True)
    rows, grid = [], []
    for dataset, rule in CONFIGS:
        config = f"{dataset}_{rule}"
        d, labels, texts = B.load_mhs() if dataset == "mhs" else B.load_goemotions()
        key = "comment_id" if dataset == "mhs" else "id"
        x = B.load_embeddings(f"{dataset}_mpnet", texts.index)
        for split in (1, 2, 3):
            print(config, split, flush=True)
            obs, share = B.observed_and_others(d, labels, texts.index, split, key)
            train, valid, test_rows, _, _ = B.split_indices(len(obs), split, dataset)
            best = {}
            for family, param, scores in candidates(x, obs, train, valid, test_rows):
                for objective, values in scores_by_threshold(scores[:len(valid)], obs[valid]).items():
                    threshold = THRESHOLDS[np.flatnonzero(values == values.max())[-1]]
                    candidate = (values.max(), threshold, -param)
                    if (family, objective) not in best or candidate > best[family, objective][0]:
                        best[family, objective] = (candidate, scores[len(valid):] >= threshold)
                    grid.append(dict(config=config, split=split, family=family, parameter=param, objective=objective,
                                     threshold=threshold, validation=values.max()))
            test = load_test_set(config, split)
            y = test["reference"]
            assert np.array_equal(obs[test_rows], test["observed"])
            assert np.array_equal(B.REFERENCE_RULES[rule](share[test_rows]), y)
            order = detector_order(test["self_confidence"], test["seed_key"])
            reviewed = np.zeros_like(y, dtype=bool)
            reviewed.flat[order[:round(0.05 * y.size)]] = True
            revised = np.where(reviewed, y, obs[test_rows])
            uniform = 100 * np.sqrt(19 * (obs[test_rows] != y).sum()) / y.size
            for (family, objective), ((value, threshold, negparam), ph) in best.items():
                acc = (ph == y).mean()
                after = 100 * ((ph == revised).mean() - acc)
                rows.append(dict(config=config, split=split, family=family, objective=objective, parameter=-negparam, threshold=threshold,
                                 validation=value, reference_acc=100 * acc, above_negative=100 * (acc - 1 + y.mean()),
                                 predicted=100 * ph.mean(), sensitivity=ph[y == 1].mean(), micro_f1=2 * (ph * y).sum() / (ph.sum() + y.sum()),
                                 d0=100 * ((ph == obs[test_rows]).mean() - acc), d5=after, abs5=abs(after), uniform=uniform))
    pd.DataFrame(rows).to_csv(OUT / "tuned.csv", index=False)
    pd.DataFrame(grid).to_csv(OUT / "validation_grid.csv", index=False)
    pd.DataFrame(rows).groupby(["config", "family", "objective"]).mean(numeric_only=True).to_csv(OUT / "tuned_means.csv")


if __name__ == "__main__":
    main()

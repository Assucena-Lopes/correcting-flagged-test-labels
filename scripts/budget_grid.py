import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import OUTPUTS, detector_order, hard_predictions, load_test_set, splits

OUT = OUTPUTS / "budget_grid"
STEPS = 200


def split_rows(name, split):
    test = load_test_set(name, split)
    obs, y = test["observed"].ravel(), test["reference"].ravel()
    n = len(obs)
    f = obs != y
    scores = test["self_confidence"]
    order = detector_order(scores, test["seed_key"])
    assert not (scores == .5).any()
    cut = int((scores > .5).sum())
    v = test["probs"]["M3"].ravel() >= .5
    assert np.array_equal(v != obs, scores.ravel() > .5)
    ph = hard_predictions(test, "threshold_0.5")
    pred = np.stack([m.ravel() for m in ph.values()])
    per_label = np.stack([m.ravel() for m in hard_predictions(test, "per_label").values()])
    contributions = ((pred == obs).astype(np.int8) - (pred == y).astype(np.int8))[:, order]
    path = contributions.sum(1)[:, None] - np.column_stack([np.zeros(len(pred), int), np.cumsum(contributions, axis=1)])
    boundary = path[:, cut]
    sorted_adv = (f * (1 - 2 * (pred == v).astype(np.int8)))[:, order]
    steps = np.column_stack([np.zeros(len(pred), int), np.cumsum(sorted_adv, axis=1)])
    signs = np.sign(np.arange(n + 1) - cut)
    assert np.array_equal(path - boundary[:, None], signs * (steps - steps[:, [cut]]))
    at, first = round(.05 * n), round(.01 * n)
    p = path.sum(0)
    peaks = dict(config=name, split=split, cut_percent=100 * cut / n, first_max=100 * p.argmax() / n,
                 peak=100 * p.max() / n / len(pred), at_cut=100 * p[cut] / n / len(pred), at_five=100 * p[at] / n / len(pred))
    early = dict(config=name, split=split, disagree=100 * cut / n, observed=100 * obs.mean(),
                 first_against=(contributions[:, :first] < 0).sum(1).mean(), first_favor=(contributions[:, :first] > 0).sum(1).mean(),
                 gap_prevalence=100 * (np.mean(per_label == y, axis=1).mean() - 1 + y.mean()), at_cut=100 * boundary.mean() / n)
    uniform = 100 * np.sqrt(19 * f.sum()) / n
    cases = []
    for j, model in enumerate(ph):
        rest = contributions[j, at:]
        cases.append(dict(config=name, split=split, model=model, n=n, E=f.sum(), favor=(rest > 0).sum(), against=(rest < 0).sum(),
                          d0=100 * path[j, 0] / n, d5=100 * path[j, at] / n, uniform=uniform, audit_better=path[j, at] ** 2 > 19 * f.sum()))
    grid = []
    for half in range(STEPS + 1):
        b = half / STEPS
        ds = 100 * path[:, round(b * n)] / n
        grid.append(dict(config=name, split=split, budget=100 * b, deviation=ds.mean(), selective=np.sqrt(np.mean(ds ** 2)),
                         uniform=100 * np.sqrt((1 - b) / b * f.sum()) / n if b else np.nan))
    return peaks, early, cases, grid


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    peaks, early, cases, grid = [], [], [], []
    for name, split in splits():
        a, b, c, d = split_rows(name, split)
        peaks.append(a)
        early.append(b)
        cases += c
        grid += d
    for file, rows in (("at_5", cases), ("grid", grid), ("early", early), ("integer_peaks", peaks)):
        pd.DataFrame(rows).to_csv(OUT / f"{file}.csv", index=False)
    mean = pd.DataFrame(grid).groupby(["config", "budget"], sort=False).mean().reset_index()
    mean["ratio"] = mean.selective / mean.uniform
    mean.to_csv(OUT / "mean_grid.csv", index=False)
    mean.loc[mean.groupby("config", sort=False).deviation.idxmax()].set_index("config").to_csv(OUT / "grid_peaks.csv")
    z = pd.DataFrame(cases)
    print(f"{len(z)} cases of model and split, the uniform draw errs less in {int(z.audit_better.sum())}")


if __name__ == "__main__":
    main()

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import BUDGETS, OUTPUTS, design, load_test_set, splits

EPSILONS = (0, .0001, .001, .01, .05)


def main():
    rows = []
    for name, split in splits():
        test = load_test_set(name, split)
        f = test["observed"].ravel() != test["reference"].ravel()
        n = len(f)
        for eps in EPSILONS:
            q = np.clip(test["posterior_q"].ravel(), eps, 1 - eps)
            for b in BUDGETS:
                pi = design(np.sqrt(q * (1 - q)), b)
                assert np.isclose(pi.mean(), b) and np.min(pi) > 0
                rows.append(dict(config=name, split=split, budget=b * 100, epsilon=eps,
                                 guided=100 * np.sqrt((((1 - pi) / pi) * (f - q) ** 2).sum()) / n))
    pd.DataFrame(rows).to_csv(OUTPUTS / "posterior_clipping.csv", index=False)


if __name__ == "__main__":
    main()

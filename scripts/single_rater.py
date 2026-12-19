import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review import build as B
from flagged_review.core import OUTPUTS, detector_order, hard_predictions, load_test_set

CONFIGS = (("mhs", "all"), ("goemotions", "half"))


def main():
    rows = []
    for dataset, rule in CONFIGS:
        config = f"{dataset}_{rule}"
        d, labels, texts = B.load_mhs() if dataset == "mhs" else B.load_goemotions()
        key = "comment_id" if dataset == "mhs" else "id"
        for split in (1, 2, 3):
            obs, share = B.observed_and_others(d, labels, texts.index, split, key)
            _, _, test_rows, _, _ = B.split_indices(len(obs), split, dataset)
            test = load_test_set(config, split)
            y = test["reference"]
            assert np.array_equal(obs[test_rows], test["observed"])
            assert np.array_equal(B.REFERENCE_RULES[rule](share[test_rows]), y)
            order = detector_order(test["self_confidence"], test["seed_key"])
            reviewed = np.zeros_like(y, dtype=bool)
            reviewed.flat[order[:round(0.05 * y.size)]] = True
            revised = np.where(reviewed, y, obs[test_rows])
            for model, ph in hard_predictions(test, "threshold_0.5").items():
                target = (ph == y).mean()
                expected = np.where(ph, share[test_rows], 1 - share[test_rows])
                rows.append(dict(config=config, split=split, model=model, perfect=100 * ((ph == revised).mean() - target),
                                 single=100 * (np.where(reviewed, expected, ph == obs[test_rows]).mean() - target),
                                 audit_single=100 * (expected.mean() - target)))
    pd.DataFrame(rows).to_csv(OUTPUTS / "single_rater.csv", index=False)


if __name__ == "__main__":
    main()

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import detector_order, hard_predictions, load_test_set


def deviation(test, budget):
    preds = hard_predictions(test, "threshold_0.5")
    yo, yr = test["observed"].ravel(), test["reference"].ravel()
    labels = yo.copy()
    order = detector_order(test["self_confidence"], test["seed_key"])
    k = int(round(budget * yo.size))
    labels[order[:k]] = yr[order[:k]]
    return [100 * ((p.ravel() == labels).mean() - (p.ravel() == yr).mean()) for p in preds.values()]


def main():
    tests = [load_test_set("goemotions_half", s) for s in (1, 2, 3)]
    before = np.mean([d for t in tests for d in deviation(t, 0.0)])
    after = np.mean([d for t in tests for d in deviation(t, 0.05)])
    print(f"GoEmotions half, threshold 0.5, mean over 8 models and 3 splits")
    print(f"deviation without review:                       {before:+.2f} percentage points")
    print(f"deviation after reviewing 5% by self-confidence: {after:+.2f} percentage points")


if __name__ == "__main__":
    main()

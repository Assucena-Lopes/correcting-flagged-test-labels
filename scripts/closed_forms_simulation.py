import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import OUTPUTS

SCENARIOS = (("symmetric 10%", .5, .5, .1, .1), ("symmetric 5%, rare labels", .3, 1.5, .05, .05),
             ("asymmetric (0.3, 0.05)", .5, .5, .3, .05), ("omission 40%, rare labels", .3, 1.5, .4, 0.))


def scenario(rng, n, name, a, b, rho_pos, rho_neg):
    eta = rng.beta(a, b, n)
    y = (rng.random(n) < eta).astype(int)
    f = np.where(y == 1, rng.random(n) < rho_pos, rng.random(n) < rho_neg).astype(int)
    observed = y ^ f
    u = rho_neg + (1 - rho_pos - rho_neg) * eta
    p = y.mean()
    bayes = (eta > .5).astype(int)
    weak = (np.log(eta / (1 - eta)) + rng.normal(0, 1.5, n) > 0).astype(int)
    detector = (u > .5).astype(int)
    rows = []
    for model, h in (("bayes", bayes), ("weak", weak)):
        acc = (h == y).mean()
        tpr, tnr = (h[y == 1] == 1).mean(), (h[y == 0] == 0).mean()
        reviewed = h != observed
        labels = np.where(reviewed, y, observed)
        flagged = detector != observed
        labels_detector = np.where(flagged, y, observed)
        left = (f == 1) & ~flagged
        agreement = (h[left] == detector[left]).mean()
        row = dict(scenario=name, model=model, rho_pos=rho_pos, rho_neg=rho_neg, accuracy=acc, sensitivity=tpr, specificity=tnr,
                   bias_no_review_simulated=(h == observed).mean() - acc,
                   bias_no_review_predicted=rho_pos * p * (1 - 2 * tpr) + rho_neg * (1 - p) * (1 - 2 * tnr),
                   bias_disagreements_simulated=(h == labels).mean() - acc,
                   bias_disagreements_predicted=rho_pos * p * (1 - tpr) + rho_neg * (1 - p) * (1 - tnr),
                   bias_detector_review_simulated=(h == labels_detector).mean() - acc,
                   bias_detector_review_identity=left.mean() * (2 * agreement - 1))
        for budget in (.05, .2):
            s = rng.random(n) < budget
            row[f"random_review_{budget:g}_simulated"] = (h == np.where(s, y, observed)).mean() - acc
        rows.append(row)
    q = np.where(observed == 1, (1 - eta) * rho_neg / np.clip((1 - eta) * rho_neg + eta * (1 - rho_pos), 1e-12, None),
                 eta * rho_pos / np.clip(eta * rho_pos + (1 - eta) * (1 - rho_neg), 1e-12, None))
    order = np.argsort(-q, kind="mergesort")
    contribution = (f * ((bayes == observed).astype(int) - (bayes == y).astype(int)))[order]
    remaining = contribution.sum() - np.cumsum(contribution)
    peak = int(np.argmax(remaining)) + 1
    zero = int(np.argmax(remaining >= 0)) + 1 if (remaining >= 0).any() else -1
    path = dict(scenario=name, bayes_error=(bayes != y).mean(), errors_agreeing_with_bayes=(bayes[f == 1] == observed[f == 1]).mean(),
                start=contribution.sum() / n, crosses_zero_at=zero / n, peak=remaining.max() / n, peak_at=peak / n,
                disagreement_rate=np.mean(observed != bayes))
    return rows, path


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    rows, paths = [], []
    for s in SCENARIOS:
        r, p = scenario(rng, 2000000, *s)
        rows += r
        paths.append(p)
    pd.DataFrame(rows).to_csv(OUTPUTS / "closed_forms_simulation.csv", index=False)
    pd.DataFrame(paths).to_csv(OUTPUTS / "closed_forms_review_path.csv", index=False)
    t = pd.DataFrame(rows)
    print(t[t.model == "bayes"][["scenario", "bias_no_review_predicted", "bias_no_review_simulated", "bias_disagreements_predicted",
                                 "bias_disagreements_simulated", "sensitivity"]].round(4).to_string(index=False))
    print(pd.DataFrame(paths).round(4).to_string(index=False))


if __name__ == "__main__":
    main()

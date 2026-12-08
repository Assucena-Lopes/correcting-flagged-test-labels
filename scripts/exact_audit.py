import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import (BUDGETS, OUTPUTS, correctness, design, detector_order, load_test_set,
                                 pilot_instances, pilot_instances_distinct, splits)

KEPT = ((0.01, 0.01), (0.05, 0.05), (0.10, 0.10), (0.02, 0.03), (0.05, 0.15), (0.01, 0.04), (0.02, 0.08))


def risks(test, population):
    c = correctness(test, population)
    n, l, names = c["n"], c["l"], c["names"]
    N = n * l
    m_models = len(names)
    h, g, hq = (c[k].reshape(N, m_models) for k in ("h", "g", "hq"))
    truth = h.mean(0)
    d1, d3, d = h - g, h - hq, g - h
    per_instance = c["h"].mean(1)
    gw = np.sqrt(c["zz"] * (1 - c["zz"]))
    errors = int((c["yo"] != c["yr"]).sum())
    n_labels_all = test["observed"].shape[1]
    out = []

    def put(procedure, budget, risk, **extra):
        for t, m in enumerate(names):
            out.append(dict(config=test["name"], split=test["split"], population=population, procedure=procedure,
                            budget=budget, model=m, risk=float(risk[t]), rmse_pp=100 * float(np.sqrt(risk[t])), **extra))

    put("no_review", 0.0, (g.mean(0) - truth) ** 2)
    put("posterior_without_review", 0.0, (hq.mean(0) - truth) ** 2)
    for b in BUDGETS:
        pi = design(gw, b).ravel()
        m = max(int(round(b * n)), 2)
        put("uniform_draw", b, (1 - b) / b * (d1 ** 2).sum(0) / N ** 2)
        put("uniform_draw_posterior", b, (1 - b) / b * (d3 ** 2).sum(0) / N ** 2)
        put("guided_draw", b, (((1 - pi) / pi)[:, None] * d3 ** 2).sum(0) / N ** 2, sum_pi=float(pi.sum()))
        put("instance_sample", b, (1 - m / n) * per_instance.var(0, ddof=1) / m)
        put("random_review", b, ((1 - b) * d.mean(0)) ** 2 + b * (1 - b) * (d ** 2).sum(0) / N ** 2)
        put("simple_mean_approximate", b, (1 - b) / b * truth * (1 - truth) / N)
        for label, pilot in (("uniform_draw_same_cost", pilot_instances(test["name"])),
                             ("uniform_draw_same_cost_distinct", pilot_instances_distinct(test["name"]))):
            bp = min(1.0, (pilot * n_labels_all + b * N) / N)
            put(label, b, (1 - bp) / bp * (d1 ** 2).sum(0) / N ** 2, pilot_pairs=pilot * n_labels_all)
        touched = float((1 - np.prod(1 - design(gw, b), 1)).sum())
        out.append(dict(config=test["name"], split=test["split"], population=population, procedure="guided_draw_instances_touched",
                        budget=b, model="", risk=np.nan, rmse_pp=np.nan, instances=touched, fraction=touched / n))
    if population == "all":
        order = detector_order(test["self_confidence"], test["seed_key"])
        error = (test["observed"] != test["reference"]).ravel()
        for b1, b2 in KEPT:
            k = int(round(b1 * N))
            reviewed = np.zeros(N, bool)
            reviewed[order[:k]] = True
            remaining = int((error & ~reviewed).sum())
            pi = b2 / (1 - b1)
            risk = np.full(m_models, (1 - pi) / pi * remaining / N ** 2)
            put("kept_corrections", b1 + b2, risk, first_stage=b1, second_stage=b2, remaining_errors=remaining)
    q = np.where(c["yo"] == 1, 1 - c["zz"], c["zz"])
    factor = dict(predicted_variance_factor=float((q * (1 - q)).sum() / q.sum()),
                  observed_variance_factor=float(((c["yr"] - c["zz"]) ** 2).sum() / np.abs(c["yr"] - c["yo"]).sum()))
    return out, dict(config=test["name"], split=test["split"], population=population, n_instances=n, n_labels=l,
                     n_pairs=N, label_errors=errors, **factor)


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    rows, sizes = [], []
    for name, split in splits():
        test = load_test_set(name, split)
        for population in ("all", "mask"):
            r, s = risks(test, population)
            rows += r
            sizes.append(s)
        print(f"{name} split {split}", flush=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "exact_risk.csv.gz", index=False)
    pd.DataFrame(sizes).to_csv(OUTPUTS / "test_set_sizes.csv", index=False)


if __name__ == "__main__":
    main()

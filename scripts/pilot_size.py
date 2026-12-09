import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import (BUDGETS, DATA, LLM_FOLDS, OUTPUTS, correctness, design, load_test_set, pilot_instances,
                                 splits)

PILOTS = DATA / "pilot_posteriors"


def risks(test, q, pilot_total):
    t = dict(test, posterior_q=q, posterior_clean=test["observed"] + (1 - 2 * test["observed"]) * q)
    c = correctness(t, "all")
    n, l = c["n"], c["l"]
    N = n * l
    d3 = (c["h"] - c["hq"]).reshape(N, -1)
    d1 = (c["h"] - c["g"]).reshape(N, -1)
    d3i, d1i = (c["h"] - c["hq"]).sum(1), (c["h"] - c["g"]).sum(1)
    gw = np.sqrt(c["zz"] * (1 - c["zz"]))
    pilot_pairs = pilot_total * test["observed"].shape[1]
    out = {}
    for b in BUDGETS:
        pi = design(gw, b).ravel()
        out[("guided_draw", b)] = (((1 - pi) / pi)[:, None] * d3 ** 2).sum(0) / N ** 2
        out[("uniform_draw_posterior", b)] = (1 - b) / b * (d3 ** 2).sum(0) / N ** 2
        out[("uniform_draw", b)] = (1 - b) / b * (d1 ** 2).sum(0) / N ** 2
        bp = min(1., (pilot_pairs + b * N) / N)
        out[("uniform_draw_same_cost", b)] = (1 - bp) / bp * (d1 ** 2).sum(0) / N ** 2
    pii = design(np.sqrt((c["zz"] * (1 - c["zz"])).sum(1)), .05)
    out[("guided_instances", .05)] = (((1 - pii) / pii)[:, None] * d3i ** 2).sum(0) / N ** 2
    bi = min(1., (pilot_total + .05 * n) / n)
    out[("uniform_instances_same_cost", .05)] = (1 - bi) / bi * (d1i ** 2).sum(0) / N ** 2
    rows = []
    for (procedure, b), r in out.items():
        rows += [dict(config=test["name"], split=test["split"], pilot=pilot_total, pilot_pairs=pilot_pairs, procedure=procedure,
                      budget=b, model=m, risk=float(r[k]), rmse_pp=100 * float(np.sqrt(r[k]))) for k, m in enumerate(c["names"])]
    return rows, q


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    rows, degenerate = [], []
    for name, split in splits():
        test = load_test_set(name, split)
        candidates = [(pilot_instances(name), test["posterior_q"])]
        for f in sorted(PILOTS.glob(f"{name}_split{split}_pilot*.npz")):
            size = int(f.stem.rsplit("pilot", 1)[1])
            candidates.append((size * LLM_FOLDS if name == "llm_half" else size, np.load(f)["posterior_q"]))
        for total, q in candidates:
            r, _ = risks(test, q, total)
            rows += r
            z = test["observed"] + (1 - 2 * test["observed"]) * q
            dead = np.flatnonzero(((z < 1e-6) | (z > 1 - 1e-6)).all(0))
            degenerate.append(dict(config=name, split=split, pilot=total, degenerate_labels=len(dead),
                                   labels=" ".join(map(str, dead))))
    pd.DataFrame(rows).to_csv(OUTPUTS / "pilot_size.csv.gz", index=False)
    pd.DataFrame(degenerate).to_csv(OUTPUTS / "pilot_size_degenerate_labels.csv", index=False)


if __name__ == "__main__":
    main()

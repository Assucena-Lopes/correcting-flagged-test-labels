import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import (BUDGETS, DATA, LLM_FOLDS, OUTPUTS, correctness, design, load_test_set, pilot_instances,
                                 splits)

PILOTS = DATA / "pilot_posteriors"
SIMULATED_PILOT, SIMULATED_BUDGET, DRAWS = 200, 0.05, 2000


def srswor(variance, size, k):
    return (size - k) * variance / (k * (size - 1))


def regression_residual(y, x):
    xc = x - x.mean(0)
    var = (xc ** 2).mean(0)
    slope = np.where(var > 0, (xc * (y - y.mean(0))).mean(0) / np.where(var > 0, var, 1), 0.)
    return y - slope * x


def same_cost_sizes(n, n_labels, pilot_total, b):
    N = n * n_labels
    return int(round(min(1., (pilot_total * n_labels + b * N) / N) * N)), int(round(min(1., (pilot_total + b * n) / n) * n))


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
    h, g, hi = c["h"].reshape(N, -1), c["g"].reshape(N, -1), c["h"].mean(1)
    for b in BUDGETS:
        k, m = same_cost_sizes(n, l, pilot_total, b)
        out[("simple_mean_same_cost", b)] = srswor(h.var(0), N, k)
        out[("regression_same_cost", b)] = srswor(regression_residual(h, g).var(0), N, k)
        out[("instance_sample_same_cost", b)] = srswor(hi.var(0), n, m)
    rows = []
    for (procedure, b), r in out.items():
        rows += [dict(config=test["name"], split=test["split"], pilot=pilot_total, pilot_pairs=pilot_pairs, procedure=procedure,
                      budget=b, model=m, risk=float(r[k]), rmse_pp=100 * float(np.sqrt(r[k]))) for k, m in enumerate(c["names"])]
    return rows, q


def simulate(test, pilot_total):
    c = correctness(test, "all")
    n, l, names = c["n"], c["l"], c["names"]
    N = n * l
    h, g, hi = c["h"].reshape(N, -1), c["g"].reshape(N, -1), c["h"].mean(1)
    k, m = same_cost_sizes(n, l, pilot_total, SIMULATED_BUDGET)
    truth, g_mean = h.mean(0), g.mean(0)
    formula = {"simple_mean_same_cost": srswor(h.var(0), N, k), "regression_same_cost": srswor(regression_residual(h, g).var(0), N, k),
               "instance_sample_same_cost": srswor(hi.var(0), n, m)}
    est = {p: np.zeros((DRAWS, len(names))) for p in formula}
    rng = np.random.default_rng([5711, *test["seed_key"], pilot_total])
    for r in range(DRAWS):
        idx = rng.choice(N, k, replace=False)
        hs, gs = h[idx], g[idx]
        xc = gs - gs.mean(0)
        sxx = (xc ** 2).sum(0)
        slope = np.where(sxx > 0, (xc * (hs - hs.mean(0))).sum(0) / np.where(sxx > 0, sxx, 1), 0.)
        est["simple_mean_same_cost"][r] = hs.mean(0)
        est["regression_same_cost"][r] = hs.mean(0) + slope * (g_mean - gs.mean(0))
        est["instance_sample_same_cost"][r] = hi[rng.choice(n, m, replace=False)].mean(0)
    return [dict(config=test["name"], split=test["split"], pilot=pilot_total, procedure=p, budget=SIMULATED_BUDGET, model=name,
                 rmse_pp_simulated=100 * float(np.sqrt(((e[:, j] - truth[j]) ** 2).mean())),
                 bias_pp_simulated=100 * float((e[:, j] - truth[j]).mean()), rmse_pp_formula=100 * float(np.sqrt(formula[p][j])))
            for p, e in est.items() for j, name in enumerate(names)]


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    rows, degenerate, simulated = [], [], []
    for name, split in splits():
        test = load_test_set(name, split)
        candidates = [(pilot_instances(name), test["posterior_q"])]
        for f in sorted(PILOTS.glob(f"{name}_split{split}_pilot*.npz")):
            size = int(f.stem.rsplit("pilot", 1)[1])
            candidates.append((size * LLM_FOLDS if name == "llm_half" else size, np.load(f)["posterior_q"]))
        simulated += simulate(test, SIMULATED_PILOT * (LLM_FOLDS if name == "llm_half" else 1))
        for total, q in candidates:
            r, _ = risks(test, q, total)
            rows += r
            z = test["observed"] + (1 - 2 * test["observed"]) * q
            dead = np.flatnonzero(((z < 1e-6) | (z > 1 - 1e-6)).all(0))
            degenerate.append(dict(config=name, split=split, pilot=total, degenerate_labels=len(dead),
                                   labels=" ".join(map(str, dead))))
    pd.DataFrame(rows).to_csv(OUTPUTS / "pilot_size.csv.gz", index=False)
    pd.DataFrame(degenerate).to_csv(OUTPUTS / "pilot_size_degenerate_labels.csv", index=False)
    pd.DataFrame(simulated).to_csv(OUTPUTS / "pilot_size_simulated.csv.gz", index=False)


if __name__ == "__main__":
    main()

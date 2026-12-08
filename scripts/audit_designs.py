import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import BUDGETS, OUTPUTS, correctness, design, load_test_set, splits

UNIFORM_SHARES = (0.0, 0.1, 0.2, 0.4, 1.0)
INSTANCE_BUDGETS = BUDGETS + (0.5,)
BIN_EDGES = np.array([0, 0.01, 0.05, 0.2, 0.5, 1 + 1e-9])


def risk_pairs(residual, pi, n_pairs):
    sampled = pi > 0
    variance = (((1 - pi[sampled]) / pi[sampled])[:, None] * residual[sampled] ** 2).sum(0) / n_pairs ** 2
    bias = -residual[~sampled].sum(0) / n_pairs
    return variance + bias ** 2, bias


def risk_instances(residual, pi, n_pairs):
    return (((1 - pi) / pi)[:, None] * residual ** 2).sum(0) / n_pairs ** 2


def allocate(sizes, weights, total):
    x = np.zeros(len(sizes))
    free = np.ones(len(sizes), bool)
    for _ in range(100):
        rest = total - x[~free].sum()
        x[free] = rest * weights[free] / weights[free].sum()
        over = free & (x > sizes)
        if not over.any():
            break
        x[over] = sizes[over]
        free &= ~over
    k = np.clip(np.floor(x).astype(int), 2, sizes)
    r = int(total - k.sum())
    frac = x - np.floor(x)
    order = np.argsort(-frac) if r > 0 else np.argsort(frac)
    i = 0
    while r != 0 and i < 10 * len(sizes):
        h = order[i % len(sizes)]
        if r > 0 and k[h] < sizes[h]:
            k[h] += 1
            r -= 1
        elif r < 0 and k[h] > 2:
            k[h] -= 1
            r += 1
        i += 1
    return k


def strata(q, zz, budget, n_pairs, kind):
    label = np.digitize(q, BIN_EDGES) - 1
    groups = [[h] for h in range(len(BIN_EDGES) - 1) if (label == h).any()]
    u = zz * (1 - zz)
    while True:
        sizes = np.array([np.isin(label, g).sum() for g in groups], float)
        weights = sizes if kind == "proportional" else sizes * np.sqrt(np.array([u[np.isin(label, g)].mean() for g in groups]))
        expected = budget * n_pairs * weights / weights.sum()
        bad = np.flatnonzero(expected < 2)
        if len(bad) == 0 or len(groups) == 1:
            break
        h = bad[0]
        o = h - 1 if h > 0 else h + 1
        groups[min(h, o)] = groups[min(h, o)] + groups[max(h, o)]
        del groups[max(h, o)]
    out = np.full(len(q), -1)
    for k, g in enumerate(groups):
        out[np.isin(label, g)] = k
    return out, sizes, weights


def risk_stratified(residual, stratum, sizes, weights, budget, n_pairs):
    alloc = allocate(sizes.astype(int), weights, int(round(budget * n_pairs)))
    v = np.zeros(residual.shape[1])
    for h in range(len(sizes)):
        if alloc[h] >= sizes[h]:
            continue
        v += (sizes[h] / n_pairs) ** 2 * (1 - alloc[h] / sizes[h]) * residual[stratum == h].var(0, ddof=1) / alloc[h]
    return v, alloc


def run(test, population):
    c = correctness(test, population)
    n, l, names = c["n"], c["l"], c["names"]
    N = n * l
    zz, yo = c["zz"], c["yo"]
    d3 = (c["h"] - c["hq"]).reshape(N, -1)
    d1 = (c["h"] - c["g"]).reshape(N, -1)
    gw = np.sqrt(zz * (1 - zz))
    q = np.where(yo == 1, 1 - zz, zz).ravel()
    rows = []

    def put(part, procedure, budget, risk, bias=None, **extra):
        for t, m in enumerate(names):
            r = dict(config=test["name"], split=test["split"], population=population, part=part, procedure=procedure,
                     budget=budget, model=m, risk=float(risk[t]), rmse_pp=100 * float(np.sqrt(risk[t])), **extra)
            if bias is not None:
                r["bias_pp"] = 100 * float(bias[t])
            rows.append(r)

    for b in BUDGETS:
        for lam in UNIFORM_SHARES:
            pi = design(gw, b, lam).ravel()
            risk, bias = risk_pairs(d3, pi, N)
            sampled = pi > 0
            put("uniform_share", f"guided_draw_lambda_{lam:g}", b, risk, bias, uniform_share=lam,
                min_pi=float(pi[sampled].min()), fraction_pi_zero=float((~sampled).mean()))
        put("uniform_share", "uniform_draw_posterior", b, risk_pairs(d3, np.full(N, b), N)[0])
        put("uniform_share", "uniform_draw", b, risk_pairs(d1, np.full(N, b), N)[0])
    d3i, d1i = (c["h"] - c["hq"]).sum(1), (c["h"] - c["g"]).sum(1)
    per_instance = c["h"].mean(1)
    gi = np.sqrt((zz * (1 - zz)).sum(1))
    for b in INSTANCE_BUDGETS:
        put("instances", "uniform_instances_observed", b, risk_instances(d1i, np.full(n, b), N))
        put("instances", "uniform_instances_posterior", b, risk_instances(d3i, np.full(n, b), N))
        put("instances", "guided_instances", b, risk_instances(d3i, design(gi, b, 0.2), N))
        m = max(int(round(b * n)), 2)
        put("instances", "instance_sample", b, (1 - m / n) * per_instance.var(0, ddof=1) / m)
    for b in BUDGETS:
        for kind in ("proportional", "neyman"):
            stratum, sizes, weights = strata(q, zz.ravel(), b, N, kind)
            v, alloc = risk_stratified(d3, stratum, sizes, weights, b, N)
            put("stratified", f"stratified_{kind}", b, v, strata=len(sizes), allocation=" ".join(map(str, alloc)))
    return rows


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, split in splits():
        test = load_test_set(name, split)
        for population in ("all", "mask"):
            rows += run(test, population)
    pd.DataFrame(rows).to_csv(OUTPUTS / "design_risk.csv.gz", index=False)


if __name__ == "__main__":
    main()

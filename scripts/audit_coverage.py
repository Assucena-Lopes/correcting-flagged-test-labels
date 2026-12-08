import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import BUDGETS, OUTPUTS, Z95, correctness, design, load_test_set, splits

PAIR_DESIGNS = ("uniform_draw", "uniform_draw_posterior", "guided_draw")


def setup(test, population):
    c = correctness(test, population)
    n, l, names = c["n"], c["l"], c["names"]
    N, M = n * l, len(names)
    z = test["posterior_clean"]
    gw = np.sqrt(z * (1 - z))
    cols = c["cols"]
    residual_obs = (c["h"] - c["g"]).reshape(N, M)
    residual_post = (c["h"] - c["hq"]).reshape(N, M)
    return dict(c=c, n=n, l=l, N=N, M=M, names=names, cols=cols,
                pi_guided={b: design(gw, b)[:, cols].ravel() for b in BUDGETS},
                residual={"uniform_draw": residual_obs, "uniform_draw_posterior": residual_post, "guided_draw": residual_post},
                base={"uniform_draw": c["g"].reshape(N, M).mean(0), "uniform_draw_posterior": c["hq"].reshape(N, M).mean(0),
                      "guided_draw": c["hq"].reshape(N, M).mean(0)},
                truth=c["h"].reshape(N, M).mean(0), per_instance=c["h"].mean(1),
                errors=(c["yo"] != c["yr"]).ravel(), errors_per_instance=(c["yo"] != c["yr"]).sum(1))


def inclusion(s, procedure, budget):
    return np.full(s["N"], budget) if procedure != "guided_draw" else s["pi_guided"][budget]


def exact_variance(s, procedure, budget):
    if procedure == "instance_sample":
        m = max(int(round(budget * s["n"])), 2)
        return (1 - m / s["n"]) * s["per_instance"].var(0, ddof=1) / m
    pi = inclusion(s, procedure, budget)
    return (((1 - pi) / pi)[:, None] * s["residual"][procedure] ** 2).sum(0) / s["N"] ** 2


def run_one(name, split, population, repetitions):
    test = load_test_set(name, split)
    s = setup(test, population)
    N, n, M, key = s["N"], s["n"], s["M"], test["seed_key"]
    n_labels = test["observed"].shape[1]
    ii, jj = np.triu_indices(M, 1)
    true_diff = s["truth"][ii] - s["truth"][jj]
    procedures = PAIR_DESIGNS + ("instance_sample",)
    est = {(a, b): np.zeros((repetitions, M)) for a in procedures for b in BUDGETS}
    vhat = {k: np.zeros((repetitions, M)) for k in est}
    found = {k: np.zeros(repetitions, np.int64) for k in est}
    diff = {(a, b, q): np.zeros((4, len(ii))) for a in procedures for b in BUDGETS
            for q in (("normal",) if a != "instance_sample" else ("t", "normal"))}
    t_quantile = {b: stats.t.ppf(0.975, max(int(round(b * n)), 2) - 1) for b in BUDGETS}

    def add_difference(k, d_hat, v_d, z):
        lo, hi = d_hat - z * np.sqrt(v_d), d_hat + z * np.sqrt(v_d)
        cover = (true_diff >= lo - 1e-15) & (true_diff <= hi + 1e-15)
        excludes = (lo > 0) | (hi < 0)
        right = excludes & (np.sign(d_hat) == np.sign(true_diff)) & (true_diff != 0)
        diff[k] += np.stack([cover, right, excludes & ~right, ~excludes]).astype(float)

    for r in range(repetitions):
        u = np.random.default_rng([5002, *key, r]).random((n, n_labels))[:, s["cols"]].ravel()
        for b in BUDGETS:
            for a in PAIR_DESIGNS:
                pi = inclusion(s, a, b)
                idx = np.flatnonzero(u < pi)
                res = s["residual"][a][idx]
                w = 1 / pi[idx]
                e = s["base"][a] + (res * w[:, None]).sum(0) / N
                cw = (1 - pi[idx]) * w * w
                v = (res ** 2 * cw[:, None]).sum(0) / N ** 2
                est[(a, b)][r], vhat[(a, b)][r], found[(a, b)][r] = e, v, s["errors"][idx].sum()
                cov = (res * cw[:, None]).T @ res / N ** 2
                add_difference((a, b, "normal"), e[ii] - e[jj], np.maximum(cov[ii, ii] + cov[jj, jj] - 2 * cov[ii, jj], 0), Z95)
    for b in BUDGETS:
        m = max(int(round(b * n)), 2)
        for r in range(repetitions):
            sample = np.sort(np.random.default_rng([4903, *key, r]).permutation(n)[:m])
            ys = s["per_instance"][sample]
            e = ys.mean(0)
            cov = np.cov(ys, rowvar=False, ddof=1) * (1 - m / n) / m
            k = ("instance_sample", b)
            est[k][r], vhat[k][r], found[k][r] = e, np.diag(cov), s["errors_per_instance"][sample].sum()
            v_d = np.maximum(cov[ii, ii] + cov[jj, jj] - 2 * cov[ii, jj], 0)
            add_difference(("instance_sample", b, "t"), e[ii] - e[jj], v_d, t_quantile[b])
            add_difference(("instance_sample", b, "normal"), e[ii] - e[jj], v_d, Z95)
    base = dict(config=name, split=split, population=population)
    rows, rule20, rows_diff, paired = [], [], [], []
    for (a, b), e_all in est.items():
        v_exact = exact_variance(s, a, b)
        sd = np.sqrt(vhat[(a, b)])
        quantiles = (("normal", Z95),) if a != "instance_sample" else (("t", t_quantile[b]), ("normal", Z95))
        for qname, z in quantiles:
            lo, hi = e_all - z * sd, e_all + z * sd
            cover = (s["truth"] >= lo - 1e-15) & (s["truth"] <= hi + 1e-15)
            keep = found[(a, b)] >= 20
            for t, m in enumerate(s["names"]):
                rows.append(dict(base, procedure=a, quantile=qname, budget=b, model=m, repetitions=repetitions,
                                 coverage=cover[:, t].mean(), half_width_pp=100 * z * sd[:, t].mean(),
                                 fraction_vhat_zero=(vhat[(a, b)][:, t] <= 0).mean(),
                                 rmse_monte_carlo_pp=100 * np.sqrt(((e_all[:, t] - s["truth"][t]) ** 2).mean()),
                                 rmse_exact_pp=100 * np.sqrt(v_exact[t]), mean_errors_found=found[(a, b)].mean()))
                rule20.append(dict(base, procedure=a, quantile=qname, budget=b, model=m,
                                   fraction_discarded=1 - keep.mean(),
                                   coverage_kept=cover[keep, t].mean() if keep.any() else np.nan))
    for (a, b, qname), acc in diff.items():
        rows_diff.append(dict(base, procedure=a, quantile=qname, budget=b, model_pairs=len(ii), repetitions=repetitions,
                              coverage=acc[0].mean() / repetitions, excludes_zero_right_sign=acc[1].mean() / repetitions,
                              excludes_zero_wrong_sign=acc[2].mean() / repetitions, includes_zero=acc[3].mean() / repetitions))
    for b in BUDGETS:
        e4 = est[("guided_draw", b)] - s["truth"]
        for other in ("uniform_draw", "uniform_draw_posterior"):
            d = e4 ** 2 - (est[(other, b)] - s["truth"]) ** 2
            mu, se = d.mean(0), d.std(0, ddof=1) / np.sqrt(repetitions)
            paired += [dict(base, budget=b, contrast=f"guided_draw-{other}", model=m, mean_difference=mu[t],
                            ci_low=mu[t] - Z95 * se[t], ci_high=mu[t] + Z95 * se[t]) for t, m in enumerate(s["names"])]
    np.savez_compressed(OUTPUTS / "coverage_repetitions" / f"{name}_split{split}_{population}.npz", models=np.array(s["names"]),
                        **{f"{a}|{b}|estimate": est[(a, b)].astype(np.float32) for (a, b) in est},
                        truth=s["truth"])
    print(f"{population} {name} split {split}", flush=True)
    return rows, rule20, rows_diff, paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repetitions", type=int, default=2000)
    parser.add_argument("--populations", nargs="+", default=["all"])
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    (OUTPUTS / "coverage_repetitions").mkdir(parents=True, exist_ok=True)
    jobs = [(name, split, pop) for name, split in splits() for pop in args.populations
            if args.configs is None or name in args.configs]
    results = Parallel(n_jobs=args.jobs)(delayed(run_one)(name, split, pop, args.repetitions) for name, split, pop in jobs)
    for i, label in enumerate(("coverage", "coverage_rule20", "coverage_differences", "coverage_paired")):
        pd.DataFrame([row for res in results for row in res[i]]).to_csv(OUTPUTS / f"{label}{args.suffix}.csv", index=False)


if __name__ == "__main__":
    main()

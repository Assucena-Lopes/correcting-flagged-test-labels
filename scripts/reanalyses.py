import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from flagged_review.core import BUDGETS, CONFIGS, DATA, OUTPUTS, Z95, correctness, design, detector_order, load_test_set
from audit_designs import risk_stratified, strata
from exact_audit import KEPT

PILOT_POSITIVES = DATA / "pilot_positives" / "pilot_positives.npz"
REPS = 2000
GUARD_THRESHOLDS = (1, 5)
PAIRED = ("regression_observed", "uniform_draw", "difference_sample_mean", "simple_mean")


def load_pilot_positives():
    z = np.load(PILOT_POSITIVES)
    return {(name, split): z[f"{name}_split{split}"] for name, splits in CONFIGS for split in splits}


def guard_mask(test, positives, threshold):
    n, n_labels = test["observed"].shape
    if test["name"] == "llm_half":
        return positives[test["fold"]] < threshold
    return np.broadcast_to(positives < threshold, (n, n_labels)).copy()


def kept_setup(test, c):
    n_pairs = c["n_pairs"]
    yo, yr = test["observed"].ravel(), test["reference"].ravel()
    yh = np.stack([(test["probs"][m] >= .5).astype(int).ravel() for m in c["names"]], -1)
    h = (yh == yr[:, None]).astype(float)
    order = detector_order(test["self_confidence"], test["seed_key"])
    out = {}
    for b1, b2 in KEPT:
        k = int(round(b1 * n_pairs))
        reviewed = np.zeros(n_pairs, bool)
        reviewed[order[:k]] = True
        current = np.where(reviewed, yr, yo)
        gc = (yh == current[:, None]).astype(float)
        out[(b1, b2)] = dict(reviewed=reviewed, measured=gc.mean(0), d=h - gc, pi=b2 / (1 - b1),
                             remaining=int(((yo != yr) & ~reviewed).sum()))
    selective = {}
    for b in (.05, .10, .20):
        k = int(round(b * n_pairs))
        current = yo.copy()
        current[order[:k]] = yr[order[:k]]
        selective[b] = (yh == current[:, None]).astype(float).mean(0) - h.mean(0)
    return out, selective


def run_split(name, split, positives):
    t0 = time.time()
    test = load_test_set(name, split)
    c = correctness(test, "all")
    n, n_labels, names = c["n"], c["l"], c["names"]
    N, M = n * n_labels, len(names)
    key = test["seed_key"]
    h, g, hq = (c[k].reshape(N, M) for k in ("h", "g", "hq"))
    zz = c["zz"]
    truth = h.mean(0)
    gw = np.sqrt(zz * (1 - zz))
    base = dict(config=name, split=split)
    exact, mc_rows, info = [], [], dict(base)

    def put_exact(part, procedure, budget, risk, **extra):
        for t, m in enumerate(names):
            exact.append(dict(base, part=part, procedure=procedure, budget=budget, model=m,
                              rmse_pp=100 * float(np.sqrt(max(risk[t], 0))), **extra))

    for aux_name, x in (("observed", g), ("posterior", hq)):
        xc = x - x.mean(0)
        var = (xc ** 2).mean(0)
        lam = np.where(var > 0, (xc * (h - truth)).mean(0) / np.where(var > 0, var, 1), 0.)
        s2 = (h - lam * x).var(0)
        for b in BUDGETS:
            put_exact("regression", f"regression_{aux_name}", b, (1 - b) / (b * N) * s2)
    for b in BUDGETS:
        put_exact("regression", "uniform_draw", b, (1 - b) / b * ((h - g) ** 2).sum(0) / N ** 2)
        put_exact("regression", "simple_mean", b, (1 - b) / (b * N) * h.var(0))
        put_exact("regression", "difference_sample_mean", b, (1 - b) / (b * N) * (h - g).var(0))

    kept, selective = kept_setup(test, c)
    for (b1, b2), s in kept.items():
        risk = (1 - s["pi"]) / s["pi"] * (s["d"][~s["reviewed"]] ** 2).sum(0) / N ** 2
        put_exact("kept", f"kept_{b1:g}+{b2:g}", b1 + b2, risk, first_stage=b1, second_stage=b2,
                  remaining_errors=s["remaining"], expected_errors_found=s["pi"] * s["remaining"])
    for b, deviation in selective.items():
        put_exact("kept", "selective_review", b, deviation ** 2)

    q = np.where(c["yo"] == 1, 1 - zz, zz).ravel()
    d3 = h - hq
    stratified = {}
    for b in BUDGETS:
        stratum, sizes, weights = strata(q, zz.ravel(), b, N, "neyman")
        v, alloc = risk_stratified(d3, stratum, sizes, weights, b, N)
        put_exact("neyman", "stratified_neyman", b, v, strata=len(sizes))
        stratified[b] = dict(members=[np.flatnonzero(stratum == k) for k in range(len(sizes))], alloc=alloc,
                             sizes=sizes.astype(int))

    guards, guard_budget = {}, []
    for threshold in GUARD_THRESHOLDS:
        G = guard_mask(test, positives, threshold)
        Gf = G.ravel()
        x = np.where(Gf[:, None], g, hq)
        for b in BUDGETS:
            pi = np.full(N, float(b))
            if (~Gf).any():
                pi[~Gf] = design(gw.ravel()[~Gf], b)
            guards[(threshold, b)] = dict(pi=pi, x=x)
            if threshold == 1 and Gf.any():
                p0 = design(gw, b).ravel()
                guard_budget.append(dict(base, budget=b, guarded_labels=int(G.any(0).sum()), guarded_pairs=int(Gf.sum()), n_pairs=N,
                                         expected_reviews_over_Bn=float(pi.sum() / (b * N)),
                                         without_recomputation_over_Bn=float((p0[~Gf].sum() + b * Gf.sum()) / (b * N))))
            put_exact("guard", f"guided_draw_guard_lt{threshold}", b, (((1 - pi) / pi)[:, None] * (h - x) ** 2).sum(0) / N ** 2,
                      guarded_labels=int(G.any(0).sum()), guarded_pairs=int(G.sum()))
            put_exact("guard", f"uniform_draw_posterior_guard_lt{threshold}", b, (1 - b) / b * ((h - x) ** 2).sum(0) / N ** 2)
    for b in BUDGETS:
        pi = design(gw, b).ravel()
        put_exact("guard", "guided_draw", b, (((1 - pi) / pi)[:, None] * d3 ** 2).sum(0) / N ** 2)
        put_exact("guard", "uniform_draw_posterior", b, (1 - b) / b * (d3 ** 2).sum(0) / N ** 2)

    procedures = ["uniform_draw", "simple_mean", "regression_observed", "regression_posterior", "guided_draw_guard_lt1"]
    procedures += [f"kept_{b1:g}+{b2:g}" for b1, b2 in KEPT] + ["stratified_neyman", "difference_sample_mean"]
    est = {(p, b): np.zeros((REPS, M)) for p in procedures for b in (BUDGETS if not p.startswith("kept") else (0,))}
    vh = {k: np.zeros((REPS, M)) for k in est}
    found = {k: np.zeros(REPS) for k in est}
    errors = (c["yo"] != c["yr"]).ravel()

    def regression(idx, x):
        ns = len(idx)
        ys, xs = h[idx], x[idx]
        xm, ym = xs.mean(0), ys.mean(0)
        sxx = ((xs - xm) ** 2).sum(0)
        lam = np.where(sxx > 0, ((xs - xm) * (ys - ym)).sum(0) / np.where(sxx > 0, sxx, 1), 0.)
        e = lam * x.mean(0) + ym - lam * xm
        res = ys - lam * xs
        s2 = ((res - res.mean(0)) ** 2).sum(0) / max(ns - 2, 1)
        return e, (1 - ns / N) * s2 / ns, int((sxx <= 0).sum())

    gbar, hqbar = g.mean(0), hq.mean(0)
    smallest_sample = {b: N for b in BUDGETS}
    constant_auxiliary = 0
    for r in range(REPS):
        u = np.random.default_rng([5002, *key, r]).random((n, test["observed"].shape[1]))[:, c["cols"]].ravel()
        for b in BUDGETS:
            idx = np.flatnonzero(u < b)
            ns = len(idx)
            smallest_sample[b] = min(smallest_sample[b], ns)
            res = h[idx] - g[idx]
            k = ("uniform_draw", b)
            est[k][r] = gbar + res.sum(0) / b / N
            vh[k][r] = ((1 - b) / b ** 2 * res ** 2).sum(0) / N ** 2
            found[k][r] = errors[idx].sum()
            k = ("difference_sample_mean", b)
            est[k][r] = gbar + res.mean(0)
            vh[k][r] = np.nan
            found[k][r] = errors[idx].sum()
            ys = h[idx]
            k = ("simple_mean", b)
            est[k][r] = ys.mean(0)
            vh[k][r] = (1 - ns / N) * ys.var(0, ddof=1) / ns
            for aux_name, x in (("observed", g), ("posterior", hq)):
                k = (f"regression_{aux_name}", b)
                est[k][r], vh[k][r], constant = regression(idx, x)
                if aux_name == "observed":
                    constant_auxiliary += constant
            gd = guards[(1, b)]
            idx = np.flatnonzero(u < gd["pi"])
            res = h[idx] - gd["x"][idx]
            w = 1 / gd["pi"][idx]
            k = ("guided_draw_guard_lt1", b)
            est[k][r] = gd["x"].mean(0) + (res * w[:, None]).sum(0) / N
            vh[k][r] = (res ** 2 * ((1 - gd["pi"][idx]) * w * w)[:, None]).sum(0) / N ** 2
            found[k][r] = errors[idx].sum()
        for (b1, b2), s in kept.items():
            idx = np.flatnonzero(~s["reviewed"] & (u < s["pi"]))
            res = s["d"][idx]
            k = (f"kept_{b1:g}+{b2:g}", 0)
            est[k][r] = s["measured"] + res.sum(0) / s["pi"] / N
            vh[k][r] = ((1 - s["pi"]) / s["pi"] ** 2 * res ** 2).sum(0) / N ** 2
            found[k][r] = errors[idx].sum()
        rng = np.random.default_rng([6403, *key, r])
        for b in BUDGETS:
            st = stratified[b]
            e = hqbar.copy()
            v = np.zeros(M)
            for members, a, size in zip(st["members"], st["alloc"], st["sizes"]):
                if a >= size:
                    e += d3[members].sum(0) / N
                    continue
                pick = members[rng.choice(size, a, replace=False)]
                dd = d3[pick]
                e += size / N * dd.mean(0)
                v += (size / N) ** 2 * (1 - a / size) * dd.var(0, ddof=1) / a
            est[("stratified_neyman", b)][r], vh[("stratified_neyman", b)][r] = e, v
    for (p, b), e in est.items():
        interval = p != "difference_sample_mean"
        sd = np.sqrt(np.maximum(vh[(p, b)], 0))
        cover = (truth >= e - Z95 * sd - 1e-15) & (truth <= e + Z95 * sd + 1e-15)
        for t, m in enumerate(names):
            mc_rows.append(dict(base, procedure=p, budget=b, model=m, coverage=float(cover[:, t].mean()) if interval else np.nan,
                                rmse_mc_pp=100 * float(np.sqrt(((e[:, t] - truth[t]) ** 2).mean())),
                                bias_mc_pp=100 * float((e[:, t] - truth[t]).mean()),
                                half_width_pp=100 * Z95 * float(sd[:, t].mean()) if interval else np.nan,
                                fraction_vhat_zero=float((vh[(p, b)][:, t] <= 0).mean()) if interval else np.nan,
                                mean_errors_found=float(found[(p, b)].mean())))
    squared = {(p, b): ((est[(p, b)] - truth) ** 2).mean(1) for p in PAIRED for b in BUDGETS}
    info.update(seconds=time.time() - t0, n_pairs=N, label_errors=int(errors.sum()),
                guarded_labels_lt1=int(guard_mask(test, positives, 1).any(0).sum()),
                guarded_labels_lt5=int(guard_mask(test, positives, 5).any(0).sum()),
                **{f"smallest_sample_{b:g}": smallest_sample[b] for b in BUDGETS}, constant_auxiliary_samples=constant_auxiliary)
    print(f"{name} split {split}: {info['seconds']:.0f}s", flush=True)
    return exact, mc_rows, info, guard_budget, squared


def paired_differences(squared):
    rows = []
    for name, splits in CONFIGS:
        for b in BUDGETS:
            for other in PAIRED[1:]:
                diff, var = [], []
                for split in splits:
                    a, c = squared[(name, split)][(PAIRED[0], b)], squared[(name, split)][(other, b)]
                    ra, rc = np.sqrt(a.mean()), np.sqrt(c.mean())
                    diff.append(100 * (ra - rc))
                    linear = a / (2 * ra) - c / (2 * rc)
                    var.append(100 ** 2 * linear.var(ddof=1) / len(linear))
                d, se = float(np.mean(diff)), float(np.sqrt(np.sum(var)) / len(splits))
                rows.append(dict(config=name, budget=b, procedure=PAIRED[0], other=other, difference_pp=d, se_pp=se, z=d / se))
    return pd.DataFrame(rows)


def design_ceiling(positives):
    rows = []
    for name, splits in CONFIGS:
        for split in splits:
            test = load_test_set(name, split)
            zz = correctness(test, "all")["zz"]
            gw = np.sqrt(zz * (1 - zz)).ravel()
            Gf = guard_mask(test, positives[(name, split)], 1).ravel()
            for b in BUDGETS:
                guarded = np.full(gw.size, float(b))
                if (~Gf).any():
                    guarded[~Gf] = design(gw[~Gf], b)
                rows.append(dict(config=name, split=split, budget=b, n_pairs=gw.size,
                                 pairs_at_one=int((design(gw, b) >= 1).sum()), pairs_at_one_guard=int((guarded >= 1).sum())))
    return pd.DataFrame(rows)


def accuracy_vs_trivial():
    p = pd.read_csv(OUTPUTS / "model_panel.csv")
    p["trivial"] = 1 - p.prevalence_reference
    p["above"] = p.accuracy_reference > p.trivial
    rows = []
    for (config, rule), d in p.groupby(["config", "rule"]):
        trivial = d.groupby("split").trivial.first().mean()
        rows.append(dict(config=config, rule=rule, accuracy_mean=100 * d.accuracy_reference.mean(),
                         accuracy_min=100 * d.accuracy_reference.min(), accuracy_max=100 * d.accuracy_reference.max(),
                         trivial=100 * trivial, difference_pp=100 * (d.accuracy_reference.mean() - trivial),
                         models_above=int(d.above.sum()), models=len(d), sensitivity_mean=d.sensitivity.mean()))
    return pd.DataFrame(rows)


def regime():
    rows = []
    for name, splits in CONFIGS:
        per_split = []
        for split in splits:
            test = load_test_set(name, split)
            yo, yr = test["observed"].ravel(), test["reference"].ravel()
            accuracy = {m: float(((p.ravel() >= 0.5).astype(int) == yr).mean()) for m, p in test["probs"].items()}
            per_split.append(dict(denied=((yo == 1) & (yr == 0)).sum() / (yo == 1).sum(), never=float((yr == 0).mean()), accuracy=accuracy))
        by_model = {m: float(np.mean([s["accuracy"][m] for s in per_split])) for m in per_split[0]["accuracy"]}
        best = max(by_model, key=by_model.get)
        never = float(np.mean([s["never"] for s in per_split]))
        rows.append(dict(config=name, denied_fraction=float(np.mean([s["denied"] for s in per_split])), never_positive_accuracy=never,
                         panel_accuracy_mean=float(np.mean([np.mean(list(s["accuracy"].values())) for s in per_split])),
                         best_model=best, best_model_accuracy=by_model[best], best_minus_never_positive=by_model[best] - never,
                         best_is_reference_model=int(best == "M7")))
    return pd.DataFrame(rows)


def identity_check(exact, mc):
    checks = {}
    cov = pd.read_csv(OUTPUTS / "coverage.csv")
    a = mc[mc.procedure == "uniform_draw"].set_index(["config", "split", "budget", "model"]).coverage
    b = cov[(cov.procedure == "uniform_draw") & (cov.population == "all")].set_index(["config", "split", "budget", "model"]).coverage
    checks["coverage of the uniform draw against audit_coverage.py"] = float((a - b.reindex(a.index)).abs().max())
    risk = pd.read_csv(OUTPUTS / "exact_risk.csv.gz")
    risk = risk[risk.population == "all"]
    for procedure in ("guided_draw", "uniform_draw", "uniform_draw_posterior"):
        a = exact[exact.procedure == procedure].set_index(["config", "split", "budget", "model"]).rmse_pp
        b = risk[risk.procedure == procedure].set_index(["config", "split", "budget", "model"]).rmse_pp
        checks[f"exact error of {procedure} against exact_audit.py"] = float((a - b.reindex(a.index)).abs().max())
    index = ["config", "split", "first_stage", "second_stage", "model"]
    a = exact[exact.part == "kept"].dropna(subset=["first_stage"]).set_index(index).rmse_pp
    b = risk[risk.procedure == "kept_corrections"].set_index(index).rmse_pp
    checks["exact error of the corrections kept against exact_audit.py"] = float((a - b.reindex(a.index)).abs().max())
    for k, v in checks.items():
        print(f"max |difference|, {k}: {v:.1e}")
    if max(checks.values()) > 1e-12:
        raise SystemExit("identity check failed")


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    positives = load_pilot_positives()
    jobs = [(name, split) for name, splits in CONFIGS for split in splits]
    res = Parallel(n_jobs=4)(delayed(run_split)(name, split, positives[(name, split)]) for name, split in jobs)
    exact = pd.DataFrame([r for e, *_ in res for r in e])
    mc = pd.DataFrame([r for _, m, *_ in res for r in m])
    info = pd.DataFrame([i for _, _, i, *_ in res])
    exact.to_csv(OUTPUTS / "reanalyses_exact.csv.gz", index=False)
    mc.to_csv(OUTPUTS / "reanalyses_monte_carlo.csv.gz", index=False)
    info.drop(columns="seconds").to_csv(OUTPUTS / "reanalyses_info.csv", index=False)
    pd.DataFrame([r for *_, gb, _ in res for r in gb]).to_csv(OUTPUTS / "reanalyses_guard_budget.csv", index=False)
    paired_differences({job: sq for job, (*_, sq) in zip(jobs, res)}).to_csv(
        OUTPUTS / "reanalyses_paired_differences.csv", index=False)
    accuracy_vs_trivial().to_csv(OUTPUTS / "accuracy_vs_trivial.csv", index=False)
    regime().to_csv(OUTPUTS / "regime.csv", index=False)
    pd.DataFrame([dict(config=n, split=s, labels_without_pilot_positives=int((np.atleast_2d(v) == 0).any(0).sum()),
                       labels_below_5=int((np.atleast_2d(v) < 5).any(0).sum())) for (n, s), v in positives.items()]
                 ).to_csv(OUTPUTS / "pilot_positives.csv", index=False)
    design_ceiling(positives).to_csv(OUTPUTS / "design_ceiling.csv", index=False)
    identity_check(exact, mc)
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

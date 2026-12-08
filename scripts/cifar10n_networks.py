import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import DATA, OUTPUTS, design

SPLITS = (1, 2, 3)
BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.20)
REVIEW_BUDGETS = (0.0,) + BUDGETS
RANDOM_ORDERS, DRAWS, RESAMPLES, CHUNK = 50, 500, 2000, 100
OBSERVED_MODELS = ("resnet18_epoch12", "resnet18_epoch50", "resnet18_gce", "cnn4", "clip_logistic", "clip_knn")


def load(split):
    z = np.load(DATA / "cifar10n" / f"cifar10n_split{split}.npz")
    probs = {k[5:]: z[k] for k in z.files if k.startswith("prob_")}
    pred = {m: (z["knn_prediction"].astype(int) if m == "clip_knn" else np.argmax(p, 1)) for m, p in probs.items()}
    return dict(observed=z["observed"].astype(int), reference=z["reference"].astype(int), probs=probs, pred=pred,
                z=z["posterior_clean"], q=z["posterior_q"])


def run_split(split):
    t = load(split)
    yt, ct, probs, pred = t["observed"], t["reference"], t["probs"], t["pred"]
    n = len(yt)
    ar = np.arange(n)
    errors = yt != ct
    names = sorted(probs)
    orders = {("self_confidence_resnet18", 0): np.argsort(-(1 - probs["resnet18_epoch50"][ar, yt]), kind="stable"),
              ("self_confidence_clip", 0): np.argsort(-(1 - probs["clip_logistic"][ar, yt]), kind="stable")}
    for r in range(RANDOM_ORDERS):
        orders[("random", r)] = np.random.default_rng([5503, split, r]).permutation(n)
    favor = {m: pred[m] == yt for m in names}
    right = {m: pred[m] == ct for m in names}
    rows, contrib = [], {}
    for (detector, rep), order in orders.items():
        for b in REVIEW_BUDGETS:
            k = int(round(b * n))
            reviewed = np.zeros(n, bool)
            reviewed[order[:k]] = True
            labels = np.where(reviewed, ct, yt)
            remaining = errors & ~reviewed
            for m in names:
                d = (pred[m] == labels).astype(np.int8) - right[m]
                rows.append(dict(split=split, detector=detector, repetition=rep, budget=b, model=m, deviation=d.mean(),
                                 errors_in_favor=int((remaining & favor[m]).sum()), errors_against=int((remaining & right[m]).sum())))
                in_favor = (remaining & favor[m]).astype(np.float32)
                if detector != "random":
                    contrib[(detector, b, m)] = d
                    contrib[("in_favor", detector, b, m)] = in_favor
                else:
                    contrib[(detector, b, m)] = contrib.get((detector, b, m), 0) + d / RANDOM_ORDERS
                    contrib[("in_favor", detector, b, m)] = contrib.get(("in_favor", detector, b, m), 0) + in_favor / RANDOM_ORDERS
    z, q = t["z"], t["q"]
    g = np.stack([favor[m] for m in names]).astype(float)
    h = np.stack([right[m] for m in names]).astype(float)
    a = np.stack([z[ar, pred[m]] for m in names])
    truth = h.mean(1)
    pi_guided = {b: design(np.sqrt(q * (1 - q)), b) for b in BUDGETS}
    est = {(arm, b): np.zeros((DRAWS, len(names))) for arm in ("uniform_draw", "uniform_draw_posterior", "guided_draw", "image_sample") for b in BUDGETS}
    for r in range(DRAWS):
        u = np.random.default_rng([5504, split, r]).random(n)
        for b in BUDGETS:
            s = u < b
            est[("uniform_draw", b)][r] = g.mean(1) + (h - g)[:, s].sum(1) / b / n
            est[("uniform_draw_posterior", b)][r] = a.mean(1) + (h - a)[:, s].sum(1) / b / n
            s4 = u < pi_guided[b]
            est[("guided_draw", b)][r] = a.mean(1) + ((h - a)[:, s4] / pi_guided[b][s4]).sum(1) / n
            est[("image_sample", b)][r] = h[:, s].mean(1)
    arms = []
    for (arm, b), v in est.items():
        e = v - truth[None, :]
        arms += [dict(split=split, procedure=arm, budget=b, model=m, mean_error=float(e[:, i].mean()), mean_squared_error=float((e[:, i] ** 2).mean()))
                 for i, m in enumerate(names)]
    for arm, base in (("no_review", g.mean(1)), ("posterior_without_review", a.mean(1))):
        arms += [dict(split=split, procedure=arm, budget=0.0, model=m, mean_error=float(base[i] - truth[i]),
                      mean_squared_error=float((base[i] - truth[i]) ** 2)) for i, m in enumerate(names)]
    for b in BUDGETS:
        for i, m in enumerate(names):
            e = contrib[("self_confidence_resnet18", b, m)].mean()
            arms.append(dict(split=split, procedure="selective_review_resnet18", budget=b, model=m, mean_error=float(e), mean_squared_error=float(e ** 2)))
    factor = [dict(split=split, model=m, predicted_factor=float((a[i] * (1 - a[i])).sum() / np.where(favor[m], q, z[ar, pred[m]]).sum()),
                   observed_factor=float(((h[i] - a[i]) ** 2).sum() / ((h[i] - g[i]) ** 2).sum()),
                   expected_errors=float(q.sum()), label_errors=int(errors.sum())) for i, m in enumerate(names)]
    panel = [dict(split=split, model=m, accuracy_reference=float(right[m].mean()), accuracy_observed=float(favor[m].mean()),
                  label_error_rate=float(errors.mean())) for m in names]
    return rows, arms, factor, panel, contrib, names


def bootstrap(contrib_by_split, key, total=False):
    n = 10000

    def stat(w):
        values = []
        for c in contrib_by_split:
            v = w @ np.asarray(c[key], np.float32)
            values.append(v if total else v / w.sum(1))
        return np.mean(values, 0)
    point = stat(np.ones((1, n), np.float32))[0]
    reps = np.concatenate([stat(np.random.default_rng([5505, 3, c]).multinomial(n, np.full(n, 1 / n), size=CHUNK).astype(np.float32))
                           for c in range(RESAMPLES // CHUNK)])
    return point, reps


def interval(reps):
    lo, hi = np.nanpercentile(reps, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    out = OUTPUTS / "cifar10n"
    out.mkdir(parents=True, exist_ok=True)
    results = [run_split(s) for s in SPLITS]
    names = results[0][5]
    contribs = [r[4] for r in results]
    pd.DataFrame([x for r in results for x in r[0]]).to_csv(out / "selective_review.csv.gz", index=False)
    arms = pd.DataFrame([x for r in results for x in r[1]])
    arms.to_csv(out / "audit_procedures.csv", index=False)
    factor = pd.DataFrame([x for r in results for x in r[2]])
    panel = pd.DataFrame([x for r in results for x in r[3]])
    summary = []
    for m in names:
        row = dict(model=m, accuracy_reference=100 * panel[panel.model == m].accuracy_reference.mean(),
                   accuracy_observed=100 * panel[panel.model == m].accuracy_observed.mean())
        for label, key in (("deviation_no_review", ("self_confidence_clip", 0.0, m)), ("deviation_selective_5", ("self_confidence_resnet18", .05, m)),
                           ("deviation_random_5", ("random", .05, m)), ("deviation_selective_20", ("self_confidence_resnet18", .20, m))):
            p, reps = bootstrap(contribs, key)
            lo, hi = interval(reps)
            row.update({label: 100 * p, f"{label}_low": 100 * lo, f"{label}_high": 100 * hi})
        a5 = arms[(arms.model == m) & np.isclose(arms.budget, .05)]
        for proc in ("uniform_draw", "uniform_draw_posterior", "guided_draw", "image_sample", "selective_review_resnet18"):
            row[f"rmse_{proc}_5"] = 100 * np.sqrt(a5[a5.procedure == proc].mean_squared_error.mean())
        row["rmse_posterior_without_review"] = 100 * np.sqrt(arms[(arms.model == m) & (arms.procedure == "posterior_without_review")].mean_squared_error.mean())
        f = factor[factor.model == m]
        row.update(predicted_factor=f.predicted_factor.mean(), observed_factor=f.observed_factor.mean(),
                   expected_errors=f.expected_errors.mean(), label_errors=f.label_errors.mean())
        summary.append(row)
    pd.DataFrame(summary).to_csv(out / "summary_by_model.csv", index=False)
    above = []
    for m in OBSERVED_MODELS:
        for b in BUDGETS:
            p1, r1 = bootstrap(contribs, ("self_confidence_resnet18", b, m))
            p2, r2 = bootstrap(contribs, ("random", b, m))
            lo, hi = interval(r1 - r2)
            above.append(dict(model=m, budget=b, difference=100 * (p1 - p2), low=100 * lo, high=100 * hi))
    pd.DataFrame(above).to_csv(out / "selective_minus_random.csv", index=False)
    favor = []
    for detector in ("self_confidence_resnet18", "random"):
        for b in REVIEW_BUDGETS:
            p1, r1 = bootstrap(contribs, ("in_favor", detector, b, "resnet18_epoch50"), total=True)
            p2, r2 = bootstrap(contribs, ("in_favor", detector, b, "resnet18_reference"), total=True)
            lo, hi = interval(r1 - r2)
            favor.append(dict(order=detector, budget=b, difference=p1 - p2, low=lo, high=hi))
    pd.DataFrame(favor).to_csv(out / "errors_in_favor_observed_minus_reference.csv", index=False)
    panel.to_csv(out / "panel.csv", index=False)
    print(pd.DataFrame(summary).set_index("model").round(3).T.to_string())


if __name__ == "__main__":
    main()

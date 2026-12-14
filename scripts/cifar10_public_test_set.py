import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import DATA, OUTPUTS, design

RAW = DATA / "raw" / "cifar10"
CONSENSUS = ("plurality", "more_than_half", "two_thirds")


def reference():
    original = np.load(RAW / "cifar10_test_set_original_labels.npy").astype(int)
    counts = np.load(RAW / "cifar10h-counts.npy")
    n = len(original)
    candidate = np.zeros(n, bool)
    category = np.array([""] * n, dtype=object)
    guess = np.full(n, -1)
    for r in json.load(open(RAW / "cifar10_mturk.json")):
        v, i = r["mturk"], r["id"]
        candidate[i] = True
        guess[i] = r["our_guessed_label"]
        category[i] = ("not_error" if v["given"] >= 3 else "correctable" if v["guessed"] >= 3 else "multi_label" if v["both"] >= 3
                       else "neither" if v["neither"] >= 3 else "no_agreement")
    total, top_count, top = counts.sum(1), counts.max(1), counts.argmax(1)
    tie = (counts == top_count[:, None]).sum(1) > 1
    valid = {"plurality": ~tie, "more_than_half": top_count / total > .5, "two_thirds": top_count / total >= 2 / 3}
    published = original.copy()
    published[category == "correctable"] = guess[category == "correctable"]
    kept = ~np.isin(category, ["no_agreement", "neither", "multi_label"])
    return original, top, candidate, category, published, kept, valid


def null_draws(errors, candidate, original, seed, n_draws=2000):
    rng = np.random.default_rng([5101, seed])
    out = np.zeros((n_draws, len(original)), bool)
    for c in range(10):
        pool = np.flatnonzero(errors & (original == c))
        k = int((errors & candidate & (original == c)).sum())
        if k == 0:
            continue
        for d in range(n_draws):
            out[d, rng.choice(pool, k, replace=False)] = True
    return out


def main():
    preds = dict(np.load(DATA / "public_test_sets" / "cifar10_predictions.npz"))
    detector = preds.pop("detector")
    models = list(preds)
    original, top, candidate, category, published, kept, valid = reference()
    n = len(original)
    weights = np.random.default_rng(5102).multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
    summary, per_model = [], []
    for seed, name in enumerate(CONSENSUS):
        ok = valid[name]
        errors = ok & (top != original)
        cand = candidate & ok
        missed, caught = errors & ~cand, errors & cand
        pub = kept & ok
        null = null_draws(errors, cand, original, seed)
        n_ok = ok.sum()
        selected = np.where(cand, top, original)
        excess, null_sel, a_all, b_all, dev0, dev1 = [], [], [], [], [], []
        bk_all, excluded = [], ok & ~kept
        for m in models:
            p = preds[m]
            g = (p == original).astype(float)
            d = g - (p == top)
            i_sel = d[missed].sum() / n_ok
            i_null = (errors[None, :] & ~null).astype(float) @ d / n_ok
            excess.append(i_sel - i_null.mean())
            null_sel.append((i_sel, i_null))
            a_all.append(((p == published) & pub).astype(float))
            b_all.append(((p == top) & ok).astype(float))
            bk_all.append(((p == top) & pub).astype(float))
            dev0.append((p[ok] == original[ok]).mean() - (p[ok] == top[ok]).mean())
            dev1.append((p[ok] == selected[ok]).mean() - (p[ok] == top[ok]).mean())
            per_model.append(dict(consensus=name, model=m, deviation_no_review=dev0[-1], deviation_candidates_reviewed=dev1[-1],
                                  deviation_published=a_all[-1].sum() / pub.sum() - b_all[-1].sum() / n_ok, excess=excess[-1],
                                  deviation_published_kept=(a_all[-1].sum() - bk_all[-1].sum()) / pub.sum(),
                                  population_part=bk_all[-1].sum() / pub.sum() - b_all[-1].sum() / n_ok,
                                  reference_accuracy_kept=bk_all[-1].sum() / pub.sum(),
                                  reference_accuracy_excluded=float((p[excluded] == top[excluded]).mean()) if excluded.any() else np.nan,
                                  agrees_observed_missed=g[missed].mean(), agrees_observed_caught=g[caught].mean()))
        obs = np.mean([s for s, _ in null_sel])
        null_mean = np.mean([x for _, x in null_sel], 0)
        a_mean, b_mean = np.mean(a_all, 0), np.mean(b_all, 0)
        boot = weights @ a_mean / (weights @ pub) - weights @ b_mean / (weights @ ok)
        dev_pub = [r["deviation_published"] for r in per_model if r["consensus"] == name]
        bk_mean = np.mean(bk_all, 0)
        boot_kept = weights @ a_mean / (weights @ pub) - weights @ bk_mean / (weights @ pub)
        boot_population = weights @ bk_mean / (weights @ pub) - weights @ b_mean / (weights @ ok)
        mine = [r for r in per_model if r["consensus"] == name]
        dev0, dev1 = np.array(dev0), np.array(dev1)
        summary.append(dict(consensus=name, images=int(n_ok), label_errors=int(errors.sum()), candidates=int(cand.sum()), errors_caught=int(caught.sum()),
                            errors_missed=int(missed.sum()), validated_by_original_review=int((cand & (category != "not_error")).sum()),
                            corrected_in_published=int(((category == "correctable") & ok).sum()), excluded_in_published=int((~kept & ok).sum()),
                            mean_deviation_no_review=dev0.mean(), mean_deviation_candidates_reviewed=dev1.mean(),
                            models_deviation_increased=int((dev1 > dev0 + 1e-12).sum()), models_deviation_decreased=int((dev1 < dev0 - 1e-12).sum()),
                            mean_excess=float(np.mean(excess)), p_value=float((1 + (null_mean >= obs).sum()) / (1 + len(null_mean))),
                            mean_deviation_published=float(np.mean(dev_pub)), published_low=float(np.percentile(boot, 2.5)),
                            published_high=float(np.percentile(boot, 97.5)), models_published_positive=int(sum(v > 0 for v in dev_pub)),
                            images_kept=int(pub.sum()),
                            mean_deviation_published_kept=float(np.mean([r["deviation_published_kept"] for r in mine])),
                            published_kept_low=float(np.percentile(boot_kept, 2.5)), published_kept_high=float(np.percentile(boot_kept, 97.5)),
                            models_published_kept_positive=int(sum(r["deviation_published_kept"] > 0 for r in mine)),
                            mean_population_part=float(np.mean([r["population_part"] for r in mine])),
                            population_part_low=float(np.percentile(boot_population, 2.5)),
                            population_part_high=float(np.percentile(boot_population, 97.5)),
                            reference_accuracy_kept=float(np.mean([r["reference_accuracy_kept"] for r in mine])),
                            reference_accuracy_excluded=float(np.mean([r["reference_accuracy_excluded"] for r in mine])),
                            agrees_observed_missed=float(np.mean([r["agrees_observed_missed"] for r in per_model if r["consensus"] == name])),
                            agrees_observed_caught=float(np.mean([r["agrees_observed_caught"] for r in per_model if r["consensus"] == name]))))
    ok = valid["plurality"]
    idx = np.flatnonzero(ok)
    m_ok = len(idx)
    budget = candidate[ok].sum() / m_ok
    pyx = np.load(RAW / "cifar10_test_set_pyx.npy").astype(float)
    q = 1 - pyx[np.arange(n), original]
    pi_uniform, pi_guided = np.full(m_ok, budget), design(np.sqrt(q[idx]), budget)
    selected = np.where(candidate, top, original)
    g = {m: (preds[m][idx] == original[idx]).astype(float) for m in models}
    h = {m: (preds[m][idx] == top[idx]).astype(float) for m in models}
    est = {m: {"uniform": np.zeros(500), "guided": np.zeros(500)} for m in models}
    for r in range(500):
        u = np.random.default_rng([5104, r]).random(m_ok)
        su, sg = u < pi_uniform, u < pi_guided
        for m in models:
            est[m]["uniform"][r] = (g[m] + su * (h[m] - g[m]) / pi_uniform).mean()
            est[m]["guided"][r] = (g[m] + sg * (h[m] - g[m]) / pi_guided).mean()
    procedures = []
    for m in models:
        truth = h[m].mean()
        e_sel = (preds[m][idx] == selected[idx]).mean() - truth
        procedures.append(dict(model=m, selective_review=abs(e_sel), uniform_draw=np.sqrt(((est[m]["uniform"] - truth) ** 2).mean()),
                               draw_guided_by_public_score=np.sqrt(((est[m]["guided"] - truth) ** 2).mean())))
    out = OUTPUTS / "public_test_sets"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary).to_csv(out / "cifar10_summary.csv", index=False)
    pd.DataFrame(per_model).to_csv(out / "cifar10_models.csv", index=False)
    proc = pd.DataFrame(procedures)
    proc.to_csv(out / "cifar10_procedures.csv", index=False)
    pd.DataFrame([dict(budget_reviews=int(candidate[ok].sum()), expected_label_errors_in_sample=budget * int(((top != original) & ok).sum()),
                       **{k: 100 * proc[k].mean() for k in ("selective_review", "uniform_draw", "draw_guided_by_public_score")})]).to_csv(
        out / "cifar10_procedures_mean.csv", index=False)
    print(pd.DataFrame(summary).set_index("consensus").T.to_string())
    print((100 * proc.drop(columns="model").mean()).round(3).to_string())


if __name__ == "__main__":
    main()

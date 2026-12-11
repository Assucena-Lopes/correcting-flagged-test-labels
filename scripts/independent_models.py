"""Section 5.1 and Appendix D (Table D21): models and detectors independent of the panel.

Part A evaluates, with selective review by self-confidence, models that do not share the representation of the detector: the
labels of Qwen3-8B and Llama 3.1 8B (data/annotations) on the GoEmotions test texts that both annotated, and a zero-shot classifier
on CLIP ViT-L/14 on COCO. Part B replaces the detector: per-class thresholds of confident learning, the self-confidence of a
logistic regression on another representation, and the mean rank of the two self-confidences and of a nearest-neighbour score.
Reads data/test_sets, data/independent_models and data/annotations; writes outputs/independent_models/.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cleanlab.count import get_confident_thresholds
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import DATA, OUTPUTS, REVIEW_BUDGETS, load_test_set

INPUTS = DATA / "independent_models"
ANNOTATIONS = DATA / "annotations"
CONFIGS = ("goemotions_half", "coco_captions", "coco_instances")
RANDOM_ORDERS, BOOTSTRAP = 50, 2000
LLMS = (("qwen", "goemotions_qwen3_8b.jsonl"), ("llama", "goemotions_llama31_8b.jsonl"))


def order_of(score, key):
    tie = np.random.default_rng([4901, *key]).random(score.size)
    return np.lexsort((tie, -score.ravel()))


def restrict(order, mask_flat):
    """The order of the whole test set restricted to the pairs in the mask, as positions among those pairs."""
    sub = -np.ones(mask_flat.size, int)
    sub[mask_flat] = np.arange(mask_flat.sum())
    return sub[order[mask_flat[order]]]


def prevalence_rule(scores, prevalence):
    """In each category, the scores ranked first are positive, as many as the prevalence times the number of items."""
    n, n_labels = scores.shape
    y = np.zeros((n, n_labels), int)
    for j in range(n_labels):
        y[np.argsort(-scores[:, j], kind="stable")[:int(round(prevalence[j] * n))], j] = 1
    return y


def deviations(decisions, labels, reference, macro_cols):
    acc = (decisions == labels).mean((1, 2)) - (decisions == reference).mean((1, 2))

    def f1(y):
        tp, fp, fn = (decisions * y).sum((1, 2)), (decisions * (1 - y)).sum((1, 2)), ((1 - decisions) * y).sum((1, 2))
        micro = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
        d = decisions[:, :, macro_cols]
        tpj, fpj, fnj = (d * y[:, macro_cols]).sum(1), (d * (1 - y[:, macro_cols])).sum(1), ((1 - d) * y[:, macro_cols]).sum(1)
        return micro, (2 * tpj / np.maximum(2 * tpj + fpj + fnj, 1)).mean(1)

    micro, macro = f1(labels)
    micro0, macro0 = f1(reference)
    return acc, micro - micro0, macro - macro0


def load_config(name, split):
    t = load_test_set(name, split)
    extra = np.load(INPUTS / f"{name}_split{split}.npz")
    c = dict(name=name, split=split, key=t["seed_key"], observed=t["observed"], reference=t["reference"], probs=t["probs"],
             self_confidence=t["self_confidence"], kdn=extra["kdn"], u_train=extra["u_train"].astype(float),
             train_observed=extra["train_observed"].astype(int))
    if name == "goemotions_half":
        test_ids = extra["test_ids"]
        answers = {tag: {r["id"]: r for r in map(json.loads, open(ANNOTATIONS / f))} for tag, f in LLMS}
        rows = np.array([i for i, t_id in enumerate(test_ids) if t_id in answers["qwen"] and t_id in answers["llama"]])
        c["independent"] = {tag: np.array([answers[tag][test_ids[i]]["labels"] for i in rows], int) for tag, _ in LLMS}
        c["u_other"] = extra["u_other"]
    else:
        rows = np.arange(len(t["observed"]))
        c["independent"] = {"clip_zs": prevalence_rule(extra["clip_scores"], t["train_prevalence"])}
        c["u_other"] = t["probs"]["M9"]
    c["rows"] = rows
    return c


def detector_scores(c):
    observed, u_test, n_labels = c["observed"], c["probs"]["M3"], c["observed"].shape[1]
    thresholds = np.zeros((n_labels, 2))
    for j in range(n_labels):
        thresholds[j] = get_confident_thresholds(c["train_observed"][:, j], np.column_stack([1 - c["u_train"][:, j], c["u_train"][:, j]]))
    p_observed = np.where(observed == 1, u_test, 1 - u_test)
    threshold = np.where(observed == 1, thresholds[None, :, 1], thresholds[None, :, 0])
    s = {"self_confidence": c["self_confidence"], "kdn": c["kdn"], "confident_learning_per_class": threshold - p_observed,
         "self_confidence_other_representation": np.where(observed == 1, 1 - c["u_other"], c["u_other"])}
    rank = lambda x: rankdata(x.ravel()).reshape(x.shape)
    s["mean_rank"] = (rank(s["self_confidence"]) + rank(s["self_confidence_other_representation"]) + rank(s["kdn"])) / 3
    return s


def evaluate(c, models, detectors, part):
    n_full, n_labels = c["observed"].shape
    rows = c["rows"]
    mask = np.zeros((n_full, n_labels), bool)
    mask[rows] = True
    yo, yr = c["observed"][rows], c["reference"][rows]
    m, n_pairs = len(rows), len(rows) * n_labels
    names = list(models)
    decisions = np.stack([models[k] for k in names]).astype(int)
    macro_cols = np.flatnonzero(yr.sum(0) > 0)
    errors = (yo != yr).ravel()
    scores = detector_scores(c)
    orders = [(d, 0, order_of(scores[d], c["key"])) for d in detectors]
    orders += [("random", k, np.random.default_rng([4902, *c["key"], k]).permutation(n_full * n_labels)) for k in range(RANDOM_ORDERS)]
    out, contributions = [], {}
    flat = decisions.reshape(len(decisions), -1)
    for detector, rep, order in orders:
        sub = restrict(order, mask.ravel())
        for b in REVIEW_BUDGETS:
            k = int(round(b * n_pairs))
            y = yo.ravel().copy()
            y[sub[:k]] = yr.ravel()[sub[:k]]
            labels = y.reshape(m, n_labels)
            reviewed = np.zeros(n_pairs, bool)
            reviewed[sub[:k]] = True
            remaining = errors & ~reviewed
            acc, f1_micro, f1_macro = deviations(decisions, labels, yr, macro_cols)
            in_favor = (remaining[None, :] & (flat == yo.ravel()[None, :])).sum(1)
            against = (remaining[None, :] & (flat == yr.ravel()[None, :])).sum(1)
            r = dict(part=part, config=c["name"], split=c["split"], detector=detector, repetition=rep, budget=b, n_reviewed=k,
                     n_pairs=n_pairs, label_errors=int(errors.sum()), errors_fixed=int((errors & reviewed).sum()))
            for i, nm in enumerate(names):
                r.update({f"deviation_{nm}": float(acc[i]), f"errors_in_favor_{nm}": int(in_favor[i]), f"errors_against_{nm}": int(against[i]),
                          f"f1_micro_{nm}": float(f1_micro[i]), f"f1_macro_{nm}": float(f1_macro[i]),
                          f"identity_{nm}": float(abs(acc[i] - (in_favor[i] - against[i]) / n_pairs))})
            out.append(r)
            if rep == 0 and detector != "random" and b in (0.0, 0.05):
                contributions[(detector, b)] = ((decisions == labels[None]).astype(float) - (decisions == yr[None])).sum(2) / n_labels
    return out, contributions, names


def bootstrap(contributions, models, key):
    """Paired bootstrap over test items of the mean over the splits of the mean deviation of the given models."""
    reps = []
    for c, weights in contributions.values():
        v = c[key][models].mean(0)
        reps.append(weights @ v / weights.sum(1))
    return np.mean(reps, 0)


def main():
    out_dir = OUTPUTS / "independent_models"
    out_dir.mkdir(parents=True, exist_ok=True)
    review, described, decisions, intervals = [], [], [], []
    for name in CONFIGS:
        part_a, part_b = {}, {}
        for split in (1, 2, 3):
            c = load_config(name, split)
            panel = {k: (v >= .5).astype(int)[c["rows"]] for k, v in sorted(c["probs"].items())}
            models = dict(**c["independent"], **panel)
            rows_a, contrib_a, names = evaluate(c, models, ("self_confidence",), "A")
            rows_b, contrib_b, _ = evaluate(c, models, ("confident_learning_per_class", "self_confidence_other_representation", "mean_rank"), "B")
            review += rows_a + rows_b
            yr = c["reference"][c["rows"]]
            for nm, d in models.items():
                tp = int((d * yr).sum())
                described.append(dict(config=name, split=split, model=nm, predicted_positive_fraction=float(d.mean()),
                                      accuracy=float((d == yr).mean()), sensitivity=tp / max(1, int(yr.sum())), precision=tp / max(1, int(d.sum())),
                                      reference_prevalence=float(yr.mean()), n_items=len(c["rows"])))
            m = len(c["rows"])
            weights = np.random.default_rng([6201, *c["key"]]).multinomial(m, np.full(m, 1 / m), size=BOOTSTRAP).astype(np.float32)
            part_a[split], part_b[split] = (contrib_a, weights), (contrib_b, weights)
            print(f"{name} split {split}: {m} items", flush=True)
        independent = [names.index(k) for k in c["independent"]]
        panel_idx = [names.index(k) for k in names if k.startswith("M")]
        point = lambda key: np.mean([part_a[s][0][key][independent].mean(0).mean() for s in part_a])
        before, after = bootstrap(part_a, independent, ("self_confidence", 0.0)), bootstrap(part_a, independent, ("self_confidence", .05))
        difference = np.abs(after) - np.abs(before)
        decisions.append(dict(config=name, independent_models=",".join(c["independent"]), deviation_before=100 * point(("self_confidence", 0.0)),
                              deviation_after=100 * point(("self_confidence", .05)),
                              abs_difference=100 * (abs(point(("self_confidence", .05))) - abs(point(("self_confidence", 0.0)))),
                              abs_difference_low=100 * np.percentile(difference, 2.5), abs_difference_high=100 * np.percentile(difference, 97.5),
                              after_low=100 * np.percentile(after, 2.5), after_high=100 * np.percentile(after, 97.5)))
        groups = [("independent", independent), ("panel", panel_idx)] + [(nm, [i]) for i, nm in enumerate(names)]
        for label, idx in groups:
            for b in (0.0, 0.05):
                v = bootstrap(part_a, idx, ("self_confidence", b))
                intervals.append(dict(config=name, models=label, detector="self_confidence", budget=b, low=100 * np.percentile(v, 2.5),
                                      high=100 * np.percentile(v, 97.5)))
    pd.DataFrame(review).to_csv(out_dir / "review.csv.gz", index=False)
    pd.DataFrame(described).to_csv(out_dir / "models.csv", index=False)
    pd.DataFrame(decisions).to_csv(out_dir / "decision.csv", index=False)
    pd.DataFrame(intervals).to_csv(out_dir / "intervals.csv", index=False)
    worst = pd.DataFrame(review).filter(like="identity_").max().max()
    print(f"identity of Section 3: largest |direct - counted| {worst:.1e}")


if __name__ == "__main__":
    main()

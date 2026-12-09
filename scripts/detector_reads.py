import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import rankdata, spearmanr
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.build import JOBS, load_embeddings, load_goemotions, logistic, mask_labels, panel, split_indices
from flagged_review.core import OUTPUTS

BUDGETS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20)
DETECTORS = ("reads_text", "reads_same_annotator", "reads_other_annotator")
TEXT_MODELS = ["M1", "M2", "M3", "M4", "M5", "M6", "M8"]
RANDOM_ORDERS, RESAMPLES = 50, 2000


def roles(d, labels, ids, seed):
    r = np.random.default_rng(seed).random(len(d))
    rank = pd.Series(r, index=d.index).groupby(d.id).rank(method="first").values
    observed = d[rank == 1].set_index("id")[labels].reindex(ids).values.astype(int)
    reference = d[(rank >= 2) & (rank <= 4)].groupby("id")[labels].mean().reindex(ids).values
    other = d[rank == 5].set_index("id")[labels].reindex(ids).values.astype(int)
    return observed, (reference >= .5).astype(int), other


def with_other_labels(x_train, y_train, side_train, x_test, side_test):
    def one(j):
        t = y_train[:, j]
        if t.min() == t.max():
            return np.full(len(x_test), float(t.mean()))
        z, zt = np.hstack([x_train, np.delete(side_train, j, 1)]), np.hstack([x_test, np.delete(side_test, j, 1)])
        return LogisticRegression(max_iter=2000).fit(z, t).predict_proba(zt)[:, 1]
    return np.column_stack(Parallel(n_jobs=JOBS)(delayed(one)(j) for j in range(y_train.shape[1])))


def rank_auc(ranks, y):
    n1 = y.sum(0).astype(float)
    n0 = len(y) - n1
    ok = (n1 > 0) & (n0 > 0)
    return np.where(ok, ((ranks * y).sum(0) - n1 * (n1 + 1) / 2) / np.where(ok, n1 * n0, 1), np.nan)


def orders(scores, errors, n_pairs, seed):
    tie = np.random.default_rng([5401, seed]).random(n_pairs)
    for d in DETECTORS:
        yield d, 0, np.lexsort((tie, -scores[d].ravel()))
    yield "oracle", 0, np.lexsort((np.random.default_rng([5403, seed]).random(n_pairs), -errors.ravel().astype(float)))
    for k in range(RANDOM_ORDERS):
        yield "random", k, np.random.default_rng([5402, seed, k]).permutation(n_pairs)


def one_seed(seed, d, labels, ids, x):
    a, y, c = roles(d, labels, ids, seed)
    n, n_labels = a.shape
    train, _, test, _, _ = split_indices(n, seed, "goemotions")
    xt, xe, at, ae, yt, ye, ct, ce = x[train], x[test], a[train], a[test], y[train], y[test], c[train], c[test]
    probs = panel(xt, at, xe)
    probs["M7"] = logistic(xt, yt, xe, 1.)
    reads = {"reads_text": probs["M3"], "reads_same_annotator": with_other_labels(xt, at, at, xe, ae),
             "reads_other_annotator": with_other_labels(xt, at, ct, xe, ce)}
    probs["classifier_reading_annotator_labels"] = reads["reads_same_annotator"]
    scores = {k: np.where(ae == 1, 1 - u, u) for k, u in reads.items()}
    errors = ae != ye
    m = len(test)
    n_pairs_all = m * n_labels
    cols = mask_labels(ae, ye)
    names = sorted(probs)
    decisions = {k: (p >= .5).astype(int) for k, p in probs.items()}
    in_metric = np.zeros((m, n_labels), bool)
    in_metric[:, cols] = True
    flat = np.flatnonzero((errors & in_metric).ravel())
    row = flat // n_labels
    n_pairs = m * len(cols)
    favor = {k: decisions[k].ravel()[flat] == ae.ravel()[flat] for k in names}
    ranks = {k: rankdata(probs[k][:, cols], axis=0) for k in names}
    auc_reference = {k: rank_auc(ranks[k], ye[:, cols]).mean() for k in names}
    weights = np.random.default_rng([5404, seed]).multinomial(m, np.full(m, 1 / m), size=RESAMPLES).astype(np.float32)
    rows, per_text, fixed = [], {}, {}
    for detector, rep, order in orders(scores, errors, n_pairs_all, seed):
        position = np.empty(n_pairs_all, int)
        position[order] = np.arange(n_pairs_all)
        pf = position[flat]
        for b in BUDGETS:
            k = int(round(b * n_pairs_all))
            remaining = pf >= k
            if rep == 0 and detector != "random":
                fixed[(detector, b)] = flat[~remaining]
            labels_after = ae.ravel().copy()
            labels_after[order[:k]] = ye.ravel()[order[:k]]
            labels_after = labels_after.reshape(m, n_labels)
            for name in names:
                g = favor[name]
                n_f, n_a = int((g & remaining).sum()), int((~g & remaining).sum())
                auc_error = (np.nanmean(rank_auc(ranks[name], labels_after[:, cols])) - auc_reference[name]) if detector != "random" else np.nan
                rows.append(dict(split=seed, detector=detector, repetition=rep, budget=b, model=name, errors_in_favor=n_f, errors_against=n_a,
                                 errors_fixed=int((~remaining).sum()), remaining_errors=int(remaining.sum()), metric_pairs=n_pairs,
                                 deviation=(n_f - n_a) / n_pairs, auc_error=auc_error))
                if b == .05 and detector != "random":
                    per_text[(detector, name)] = np.bincount(row[remaining], weights=np.where(g[remaining], 1., -1.), minlength=m)
    k = int(round(.05 * n_pairs_all))
    accumulated = {name: np.zeros(m) for name in names}
    for rp in range(RANDOM_ORDERS):
        position = np.empty(n_pairs_all, int)
        position[np.random.default_rng([5402, seed, rp]).permutation(n_pairs_all)] = np.arange(n_pairs_all)
        remaining = position[flat] >= k
        for name in names:
            accumulated[name] += np.bincount(row[remaining], weights=np.where(favor[name][remaining], 1., -1.), minlength=m)
    for name in names:
        per_text[("random", name)] = accumulated[name] / RANDOM_ORDERS
    boot = {key: weights @ v / n_pairs for key, v in per_text.items()}
    only = []
    for first, second in (("reads_text", "reads_same_annotator"), ("reads_same_annotator", "reads_text")):
        group = np.setdiff1d(fixed[(first, .05)], fixed[(second, .05)])
        for name in names:
            g = decisions[name].ravel()[group] == ae.ravel()[group]
            only.append(dict(split=seed, group=f"{first} and not {second}", model=name, errors=len(group),
                             fraction_against=float((~g).mean()) if len(group) else np.nan))
    agreement = [dict(split=seed, model=name, detector=det, agreement=float((decisions[name][:, cols] == (reads[det][:, cols] >= .5)).mean()))
                 for name in names for det in DETECTORS]
    print(f"split {seed}: {m} test texts, {len(cols)} labels", flush=True)
    return rows, only, agreement, boot


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    out = OUTPUTS / "detector_reads"
    out.mkdir(parents=True, exist_ok=True)
    d, labels, texts = load_goemotions(min_raters=5)
    x = load_embeddings("goemotions_mpnet_min5", texts.index)
    rows, only, agreement, boots = [], [], [], []
    for seed in (1, 2, 3):
        r, o, a, b = one_seed(seed, d, labels, texts.index, x)
        rows += r
        only += o
        agreement += a
        boots.append(b)
    review = pd.DataFrame(rows)
    review.to_csv(out / "review.csv.gz", index=False)
    pd.DataFrame(only).to_csv(out / "errors_fixed_by_one_detector.csv", index=False)
    agreement = pd.DataFrame(agreement)
    agreement.to_csv(out / "agreement.csv", index=False)
    coupling = []
    for name in TEXT_MODELS + ["M7", "classifier_reading_annotator_labels"]:
        for det in DETECTORS:
            value = 100 * np.mean([b[(det, name)] - b[("random", name)] for b in boots], 0).mean()
            coupling.append(dict(model=name, detector=det, coupling=value,
                                 agreement=agreement[(agreement.model == name) & (agreement.detector == det)].agreement.mean()))
    coupling = pd.DataFrame(coupling)
    coupling.to_csv(out / "coupling.csv", index=False)
    rho = [dict(detector=det, models=label, spearman=spearmanr(g.agreement, g.coupling)[0])
           for label, subset in (("M1-M8", TEXT_MODELS + ["M7"]), ("M1-M8 and the classifier reading the labels", TEXT_MODELS + ["M7", "classifier_reading_annotator_labels"]))
           for det, g in coupling[coupling.model.isin(subset)].groupby("detector")]
    pd.DataFrame(rho).to_csv(out / "coupling_spearman.csv", index=False)
    print(pd.DataFrame(rho).to_string(index=False))


if __name__ == "__main__":
    main()

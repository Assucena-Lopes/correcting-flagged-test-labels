import json
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import DATA, OUTPUTS, design

RAW = DATA / "raw" / "imagenet"
CLIPS = ["clip_B32", "clip_B16", "clip_L14"]
N_IMAGES = 50000


def official_order():
    paths = json.load(open(RAW / "imagenet_val_set_index_to_filepath.json"))
    return np.array([int(re.search(r"ILSVRC2012_val_(\d{8})", p).group(1)) for p in paths]) - 1


def reference():
    number = official_order()
    raw_labels = np.load(RAW / "imagenet_val_set_original_labels.npy").astype(int)
    original = np.zeros(N_IMAGES, int)
    original[number] = raw_labels
    canon = np.arange(1000)
    for a, b in json.load(open(RAW / "class_update_config.json"))["eq_classes"].values():
        canon[a] = canon[b] = min(a, b)
    logits = np.concatenate([np.load(RAW / f"imagenet_val_set_pyx.part{k}_of_4.npy") for k in (1, 2, 3, 4)], 0)
    lg = np.zeros_like(logits)
    lg[number] = logits
    del logits
    lg = lg - lg.max(1, keepdims=True)
    p = np.exp(lg)
    p /= p.sum(1, keepdims=True)
    q = 1 - p[np.arange(N_IMAGES), original]
    del p, lg
    candidate = np.zeros(N_IMAGES, bool)
    for r in json.load(open(RAW / "imagenet_mturk.json")):
        candidate[r["id"] - 1] = True
    reimagenet, unsure = [None] * N_IMAGES, np.zeros(N_IMAGES, bool)
    for line in open(RAW / "reannotation.jsonl"):
        r = json.loads(line)
        i = int(re.search(r"(\d{8})", r["image_name"]).group(1)) - 1
        unsure[i] = -1 in r["reannotated_labels"]
        reimagenet[i] = {int(canon[x]) for x in r["reannotated_labels"] if x >= 0}
    real = [{int(canon[x]) for x in r} for r in json.load(open(RAW / "real.json"))]
    return dict(original=canon[original], raw_original=original, canon=canon, candidate=candidate, q=q,
                reimagenet=reimagenet, unsure=unsure, real=real)


def single_class(sets, usable):
    size = np.array([len(v) for v in sets])
    mask = usable & (size == 1)
    label = np.array([next(iter(v)) if len(v) == 1 else -1 for v in sets])
    return mask, label


def deviations(preds, ref, mask, y):
    o, c = ref["original"], ref["candidate"]
    n = mask.sum()
    errors = mask & (y != o)
    missed = errors & ~c
    rows = {}
    for m, p in preds.items():
        g, h = (p == o).astype(float), (p == y).astype(float)
        d = g - h
        rows[m] = dict(before=100 * d[mask].sum() / n, after=100 * d[missed].sum() / n, accuracy_reference=100 * h[mask].mean(),
                       accuracy_after_review=100 * (np.where(c, y, o)[mask] == p[mask]).mean(), accuracy_observed=100 * g[mask].mean())
    counts = dict(images=int(n), label_errors=int(errors.sum()), candidates=int((mask & c).sum()), errors_outside_candidates=int(missed.sum()))
    return pd.DataFrame(rows).T, counts


def procedures(preds, ref, mask, y, n_draws=500):
    idx = np.flatnonzero(mask)
    n = len(idx)
    o, yy, q = ref["original"][idx], y[idx], ref["q"][idx]
    names = list(preds)
    p = np.stack([preds[m][idx] for m in names])
    g, h = (p == o).astype(float), (p == yy).astype(float)
    truth = h.mean(1)
    k = int(ref["candidate"][idx].sum())
    order = np.argsort(-q, kind="stable")
    relabelled = o.copy()
    relabelled[order[:k]] = yy[order[:k]]
    e_public = (p == relabelled).mean(1) - truth
    pi_uniform, pi_guided = np.full(n, k / n), design(np.sqrt(q), k / n)
    e_random, e_uniform, e_guided = (np.zeros((n_draws, len(names))) for _ in range(3))
    for r in range(n_draws):
        s = np.random.default_rng([5203, k, r]).permutation(n)[:k]
        lab = o.copy()
        lab[s] = yy[s]
        e_random[r] = (p == lab).mean(1) - truth
        u = np.random.default_rng([5202, k, r]).random(n)
        e_uniform[r] = (g + (u < pi_uniform) * (h - g) / pi_uniform).mean(1) - truth
        e_guided[r] = (g + (u < pi_guided) * (h - g) / pi_guided).mean(1) - truth
    rows = []
    for j, m in enumerate(names):
        for proc, e in (("selective_review_by_public_score", e_public[j:j + 1]), ("random_review_simple_accuracy", e_random[:, j]),
                        ("uniform_draw", e_uniform[:, j]), ("draw_guided_by_public_score", e_guided[:, j])):
            rows.append(dict(reviews=k, model=m, procedure=proc, mean_error=100 * float(e.mean()), rmse=100 * float(np.sqrt((e ** 2).mean()))))
    return pd.DataFrame(rows)


def real_group(real, original, y, idx):
    out = []
    for i in idx:
        v = real[i]
        out.append("confirms" if v == {int(y[i])} else "both" if int(original[i]) in v and int(y[i]) in v else "original" if int(original[i]) in v else "other")
    return np.array(out)


def main():
    out = OUTPUTS / "public_test_sets"
    out.mkdir(parents=True, exist_ok=True)
    ref = reference()
    saved = dict(np.load(DATA / "public_test_sets" / "imagenet_predictions.npz"))
    preds = {m: ref["canon"][saved[m].astype(int)] for m in saved}
    nets = [m for m in preds if m not in CLIPS]
    s_re, y_re = single_class(ref["reimagenet"], ~ref["unsure"])
    s_real, y_real = single_class(ref["real"], np.ones(N_IMAGES, bool))
    agree = s_re & s_real & (y_re == y_real)
    both = s_re & s_real
    summary, per_model = [], []
    for name, mask, y in (("ReImageNet", s_re, y_re), ("ReaL", s_real, y_real), ("agreement images", agree, y_re),
                          ("single class in both, ReImageNet", both, y_re), ("single class in both, ReaL", both, y_real)):
        t, counts = deviations(preds, ref, mask, y)
        tn, tc = t.loc[nets], t.loc[CLIPS]
        change = tn.after - tn.before
        acc_ref, acc_obs, acc_after = tn.accuracy_reference, tn.accuracy_observed, tn.accuracy_after_review
        inverted = lambda measured: sum((measured[a] - measured[b]) * (acc_ref[a] - acc_ref[b]) < 0 for a, b in combinations(nets, 2))
        summary.append(dict(reference=name, **counts, deviation_before=tn.before.mean(), deviation_after=tn.after.mean(),
                            networks_positive_after=int((tn.after > 0).sum()), change_min=change.min(), change_max=change.max(),
                            clip_before=tc.before.mean(), clip_after=tc.after.mean(), max_network_accuracy=acc_ref.max(),
                            inverted_pairs_before=inverted(acc_obs), inverted_pairs_after=inverted(acc_after),
                            network_pairs=len(nets) * (len(nets) - 1) // 2, error_candidates_review=float(t.after.abs().mean())))
        per_model += [dict(reference=name, model=m, **r) for m, r in t.to_dict("index").items()]
    o, c = ref["original"], ref["candidate"]
    missed = np.flatnonzero(s_re & (y_re != o) & ~c)
    group = real_group(ref["real"], o, y_re, missed)
    n_re = s_re.sum()
    raters = np.load(RAW / "raters.npz")
    votes = raters["tensor"].sum(0)
    info = raters["info"]
    rated_image = np.array([int(re.search(r"(\d{8})", f).group(1)) - 1 for f in info[:, 0]])
    rated_label = ref["canon"][info[:, 1].astype(int)]
    rated = np.zeros(N_IMAGES, bool)
    rated[rated_image] = True
    tally = {}
    for i, lab, v in zip(rated_image, rated_label, votes):
        tally[(i, lab)] = tally.get((i, lab), 0) + v
    groups = []
    for gname in ("confirms", "both", "original", "other"):
        jj = missed[group == gname]
        status = []
        for i in jj:
            if not rated[i]:
                status.append("kept_without_human_review")
                continue
            v = tally.get((i, int(y_re[i])))
            status.append("class_not_proposed" if v is None else "rejected" if v[0] > v[1] + v[2] else "accepted" if v[2] > v[0] + v[1] else "mixed")
        st = pd.Series(status, dtype=object)
        groups.append(dict(group=gname, images=len(jj),
                           contribution_networks=100 * np.mean([((preds[m][jj] == o[jj]).astype(float) - (preds[m][jj] == y_re[jj])).sum() / n_re for m in nets]),
                           kept_without_human_review=int((st == "kept_without_human_review").sum()), rejected=int((st == "rejected").sum())))
    proc = pd.concat([procedures(preds, ref, s_re, y_re).assign(reference="ReImageNet"), procedures(preds, ref, agree, y_re).assign(reference="agreement images")])
    pd.DataFrame(summary).to_csv(out / "imagenet_summary.csv", index=False)
    pd.DataFrame(per_model).to_csv(out / "imagenet_models.csv", index=False)
    pd.DataFrame(groups).to_csv(out / "imagenet_missed_errors_by_real.csv", index=False)
    proc.to_csv(out / "imagenet_procedures.csv", index=False)
    pd.DataFrame([dict(images_rated_by_real=int(rated.sum()))]).to_csv(out / "imagenet_real_raters.csv", index=False)
    print(pd.DataFrame(summary).set_index("reference").T.to_string())
    print(pd.DataFrame(groups).to_string(index=False))
    print(proc.groupby(["reference", "procedure"])[["mean_error", "rmse"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()

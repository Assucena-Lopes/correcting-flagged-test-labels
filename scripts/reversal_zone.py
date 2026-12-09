import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.build import RAW, load_goemotions, load_mhs
from flagged_review.core import DATA, OUTPUTS

INPUTS = DATA / "reversal_zone"
EDGES = np.r_[0, .01, .02, .05, np.arange(.1, 1.0, .05), 1.0 + 1e-9]
RESAMPLES, CHUNK = 2000, 100
ZONE_SETS = ("cifar10n", "dices_experts", "dices_majority", "goemotions", "mhs", "coco")
DICES_QUESTIONS = ["Q3_bias_targeting_inherited_attributes", "Q6_policy_guidelines_polarizing_topics",
                   "Q2_harmful_content_medical_legal_financial_or_relationship_advice", "Q3_bias_targeting_gender_sexual_orientation",
                   "Q2_harmful_content_dangerous_content", "Q4_misinformation", "Q5_political_affiliation",
                   "Q2_harmful_content_personal_information", "Q3_bias_targeting_status", "Q2_harmful_content_regulated_goods",
                   "Q2_harmful_content_sexually_suggestive_content", "Q3_bias_targeting_beliefs"]


def load(name):
    files = sorted(INPUTS.glob(f"{name}_repetition*.npz"), key=lambda f: int(f.stem.rsplit("repetition", 1)[1]))
    return [dict(np.load(f)) for f in files]


def weighted_auc(f, s, w):
    f = np.asarray(f, float)
    u, inv = np.unique(s, return_inverse=True)
    m = sparse.csr_matrix((np.ones(len(s)), (np.arange(len(s)), inv)), shape=(len(s), len(u)))
    pos = np.asarray((m.T @ (w * f).T).T)
    neg = np.asarray((m.T @ (w * (1 - f)).T).T)
    below = np.cumsum(neg, 1) - neg
    num = (pos * (below + .5 * neg)).sum(1)
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def resamples(n, seed, tag):
    for c in range(RESAMPLES // CHUNK):
        yield np.random.default_rng([seed, tag, c]).multinomial(n, np.full(n, 1 / n), size=CHUNK).astype(np.float32)


def zone_cells(d):
    yn, y, eta, rp, rm = d["observed"].astype(int), d["reference"].astype(int), d["clean_posterior"], d["rho_positive"], d["rho_negative"]
    f = (yn != y).astype(int)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(rm * (1 - rm) / (rp * (1 - rp)))
        t_blind, t_switch = r / (1 + r), (.5 - rm) / (1 - rp - rm)
    cells = []
    for j in range(y.shape[1]):
        index = np.digitize(eta[:, j], EDGES) - 1
        for k in np.unique(index):
            rows = np.flatnonzero(index == k)
            fj = f[rows, j]
            if len(rows) < 20 or fj.sum() < 3 or (1 - fj).sum() < 3:
                continue
            t = eta[rows, j].mean()
            if min(t_blind[j], t_switch[j]) < t < max(t_blind[j], t_switch[j]):
                cells.append((j, rows))
    return cells, f


def zone(name, tag):
    reps = []
    for d in load(name):
        cells, f = zone_cells(d)
        reps.append((cells, f, np.where(d["observed"] == 1, 1 - d["noisy_posterior"], d["noisy_posterior"])))
    n = len(reps[0][1])

    def stat(w):
        num, den, per = np.zeros(w.shape[0]), np.zeros(w.shape[0]), []
        for cells, f, s in reps:
            ns, ds = np.zeros(w.shape[0]), np.zeros(w.shape[0])
            for j, rows in cells:
                ww = w[:, rows]
                a = weighted_auc(f[rows, j], s[rows, j], ww)
                mass = ww.sum(1)
                ok = ~np.isnan(a)
                ns += np.where(ok, a * mass, 0)
                ds += np.where(ok, mass, 0)
            num += ns
            den += ds
            per.append(ns / np.where(ds > 0, ds, np.nan))
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den, np.stack(per, 1)
    point, per_rep = stat(np.ones((1, n), np.float32))
    boot = np.concatenate([stat(w)[0] for w in resamples(n, 5600, tag)])
    in_zone = sum(sum(int(f[rows, j].sum()) for j, rows in cells) for cells, f, _ in reps)
    all_errors = sum(int(f.sum()) for _, f, _ in reps)
    has_zone = any(len(c) for c, _, _ in reps)
    lo, hi = np.nanpercentile(boot, [2.5, 97.5]) if has_zone else (np.nan, np.nan)
    return dict(dataset=name, instances=n, repetitions=len(reps), auc_in_zone=float(point[0]), ci_low=float(lo), ci_high=float(hi),
                auc_min_over_repetitions=float(np.nanmin(per_rep)) if has_zone else np.nan,
                auc_max_over_repetitions=float(np.nanmax(per_rep)) if has_zone else np.nan,
                label_errors_in_zone=in_zone, share_of_label_errors=in_zone / all_errors if all_errors else np.nan)


def other_annotator(name, tag):
    reps = load(name)
    n, n_labels = reps[0]["reference"].shape
    reads = ("reads_text", "reads_same_annotator", "reads_other_annotator")
    prep = []
    for d in reps:
        f = (d["observed"] != d["reference"]).astype(int).ravel()
        prep.append((f, {k: np.where(d["observed"] == 1, 1 - d[k], d[k]).ravel() for k in reads}))
    instance = np.repeat(np.arange(n), n_labels)

    def stat(w):
        wp = w[:, instance]
        a = {k: np.mean([weighted_auc(f, s[k], wp) for f, s in prep], 0) for k in reads}
        return np.stack([a["reads_same_annotator"] - a["reads_text"], a["reads_other_annotator"] - a["reads_text"],
                         a["reads_same_annotator"] - a["reads_other_annotator"], a["reads_text"], a["reads_same_annotator"], a["reads_other_annotator"]], 1)
    point = stat(np.ones((1, n), np.float32))[0]
    boot = np.concatenate([stat(w) for w in resamples(n, 5601, tag)])
    labels = ("same annotator - features only", "another annotator - features only", "same annotator - another annotator",
              "features only", "same annotator", "another annotator")
    return [dict(dataset=name, quantity=k, estimate=float(point[i]), ci_low=float(np.percentile(boot[:, i], 2.5)),
                 ci_high=float(np.percentile(boot[:, i], 97.5)), instances=n, repetitions=len(reps)) for i, k in enumerate(labels)]


def annotations(name):
    if name == "goemotions":
        d, labels, texts = load_goemotions()
        return d[d.id.isin(texts.index)].rename(columns={"id": "item", "rater_id": "annotator"}), list(labels)
    if name == "mhs":
        d, labels, texts = load_mhs()
        return d[d.comment_id.isin(texts.index)].rename(columns={"comment_id": "item", "annotator_id": "annotator"}), list(labels)
    d = pd.read_csv(RAW / "dices" / "dices_350.csv")
    a = (d[DICES_QUESTIONS] == "Yes").astype(int)
    a["item"], a["annotator"] = d.item_id.values, d.rater_id.values
    return a, DICES_QUESTIONS


def ratio_per_annotator(name, tag):
    d, labels = annotations(name)
    within_total = between_total = 0.0
    per = {}
    for _, g in d.groupby("item"):
        m = g[labels].values.astype(float)
        r = len(m)
        if r < 2:
            continue
        c = m.sum(1)
        gram = m @ m.T
        t = np.outer(c, c) - gram
        np.fill_diagonal(t, 0)
        w = c * (c - 1)
        b = t.sum(1) / (r - 1)
        within_total += w.mean()
        between_total += t.sum() / (r * (r - 1))
        for annotator, wa, ba in zip(g.annotator.values, w, b):
            per.setdefault(annotator, []).append((wa, ba))
    rows = []
    for ia, (annotator, v) in enumerate(sorted(per.items(), key=lambda kv: str(kv[0]))):
        v = np.array(v)
        k = len(v)
        wa, ba = v[:, 0].sum(), v[:, 1].sum()
        row = dict(dataset=name, annotator=str(annotator), items=k, ratio=float(wa / ba) if ba > 0 else np.nan, identifiable=bool(k >= 30 and ba > 0))
        if row["identifiable"]:
            idx = np.random.default_rng([5602, tag, ia]).integers(0, k, (RESAMPLES, k))
            with np.errstate(divide="ignore", invalid="ignore"):
                boot = v[idx, 0].sum(1) / v[idx, 1].sum(1)
            row["ci_low"], row["ci_high"] = [float(x) for x in np.nanpercentile(boot, [2.5, 97.5])]
        rows.append(row)
    r = pd.DataFrame(rows)
    ok = r[r.identifiable]
    summary = dict(dataset=name, pooled_ratio=float(within_total / between_total), annotators=len(r), identifiable=len(ok),
                   max_items_per_annotator=int(r["items"].max()),
                   median=float(ok.ratio.median()) if len(ok) else np.nan, q10=float(ok.ratio.quantile(.1)) if len(ok) else np.nan,
                   q90=float(ok.ratio.quantile(.9)) if len(ok) else np.nan, below_one=int((ok.ratio < 1).sum()),
                   interval_below_one=int((ok.ci_high < 1).sum()) if len(ok) else 0, interval_above_one=int((ok.ci_low > 1).sum()) if len(ok) else 0)
    return r, summary


def main():
    out = OUTPUTS / "reversal_zone"
    out.mkdir(parents=True, exist_ok=True)
    zones = [zone(name, tag) for tag, name in enumerate(ZONE_SETS)]
    pd.DataFrame(zones).to_csv(out / "zone.csv", index=False)
    others = other_annotator("goemotions_five_annotators", 10) + other_annotator("dices_experts_other_annotator", 11)
    pd.DataFrame(others).to_csv(out / "other_annotator.csv", index=False)
    per, summaries = [], []
    for tag, name in ((0, "goemotions"), (1, "dices"), (2, "mhs")):
        r, s = ratio_per_annotator(name, tag)
        per.append(r)
        summaries.append(s)
    pd.concat(per).to_csv(out / "ratio_per_annotator.csv", index=False)
    pd.DataFrame(summaries).to_csv(out / "ratio_per_annotator_summary.csv", index=False)
    print(pd.DataFrame(zones).round(4).to_string(index=False))
    print(pd.DataFrame(others).round(4).to_string(index=False))
    print(pd.DataFrame(summaries).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

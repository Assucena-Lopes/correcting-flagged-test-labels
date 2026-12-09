import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.build import RAW, load_coco, load_goemotions, load_mhs
from flagged_review.core import OUTPUTS

DICES_QUESTIONS = ["Q3_bias_targeting_inherited_attributes", "Q6_policy_guidelines_polarizing_topics",
                   "Q2_harmful_content_medical_legal_financial_or_relationship_advice", "Q3_bias_targeting_gender_sexual_orientation",
                   "Q2_harmful_content_dangerous_content", "Q4_misinformation", "Q5_political_affiliation",
                   "Q2_harmful_content_personal_information", "Q3_bias_targeting_status", "Q2_harmful_content_regulated_goods",
                   "Q2_harmful_content_sexually_suggestive_content", "Q3_bias_targeting_beliefs"]


def item_terms(groups):
    within, between = [], []
    for m in groups:
        m = np.asarray(m, float)
        r = len(m)
        if r < 2:
            continue
        c = m.sum(1)
        g = m @ m.T
        within.append(np.mean(c * (c - 1)))
        between.append(((np.outer(c, c) - g).sum() - (c * c - np.diag(g)).sum()) / (r * (r - 1)))
    return np.array(within), np.array(between)


def ratio_interval(within, between, resamples=2000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(within)
    idx = rng.integers(0, n, (resamples, n))
    boot = within[idx].sum(1) / between[idx].sum(1)
    return within.sum() / between.sum(), *np.quantile(boot, [.025, .975])


def control(n=40000, n_labels=8, seed=0):
    rng = np.random.default_rng(seed)
    component = rng.integers(0, 3, n)
    theta = rng.uniform(.05, .6, (3, n_labels))
    y = (rng.random((n, n_labels)) < theta[component]).astype(int)

    def annotate():
        return np.where(y == 1, rng.random(y.shape) > .4, rng.random(y.shape) < .02).astype(int)
    a, b = annotate(), annotate()
    return [np.stack([u, v]) for u, v in zip(a, b)]


def groups(name):
    if name == "goemotions":
        d, labels, texts = load_goemotions()
        d = d[d.id.isin(texts.index)]
        return [g[labels].values for _, g in d.groupby("id")]
    if name == "mhs":
        d, labels, texts = load_mhs()
        d = d[d.comment_id.isin(texts.index)]
        return [g[labels].values for _, g in d.groupby("comment_id")]
    if name == "dices":
        d = pd.read_csv(RAW / "dices" / "dices_350.csv")
        a = (d[DICES_QUESTIONS] == "Yes").astype(int)
        a["item_id"] = d.item_id.values
        return [g[DICES_QUESTIONS].values for _, g in a.groupby("item_id")]
    return list(load_coco()[3])


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("goemotions", "mhs", "dices", "coco", "control"):
        g = control() if name == "control" else groups(name)
        within, between = item_terms(g)
        r, lo, hi = ratio_interval(within, between)
        rows.append(dict(dataset=name, items=len(within), ratio=r, ci_low=lo, ci_high=hi))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "cooccurrence_ratio.csv", index=False)


if __name__ == "__main__":
    main()

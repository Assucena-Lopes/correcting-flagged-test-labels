import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import BUDGETS, CONFIGS, OUTPUTS, REVIEW_BUDGETS, detector_order, hard_predictions, load_test_set, model_names

ORDERS = 200
RULES = ("threshold_0.5", "per_label")
FAMILIES = (("M1", "M2", "M3", "M4"), ("M5",), ("M6",), ("M8",), ("M9",))


def reviewed_labels(yo, yr, order, k):
    labels = yo.copy()
    labels[order[:k]] = yr[order[:k]]
    return labels


def split_rows(rule, name, split):
    test = load_test_set(name, split)
    yo, yr = test["observed"].ravel(), test["reference"].ravel()
    n = yo.size
    wrong = yo != yr
    names = model_names(test)
    pred = {m: p.ravel() for m, p in hard_predictions(test, rule).items()}
    order = detector_order(test["self_confidence"], test["seed_key"])
    e = np.stack([(pred[m] == yo).astype(np.int8) - (pred[m] == yr).astype(np.int8) for m in names])
    total = e.sum(1).astype(float)
    terms = []
    for b in REVIEW_BUDGETS:
        k = int(round(b * n))
        labels = reviewed_labels(yo, yr, order, k)
        never_positive = 100 * float((yr - labels).mean())
        corrected = float(wrong[order[:k]].sum() / wrong.sum())
        for m in names:
            deviation = 100 * (float((pred[m] == labels).mean()) - float((pred[m] == yr).mean()))
            models = -200 * float((pred[m] * (yr - labels)).mean())
            assert abs(deviation - never_positive - models) < 1e-9
            terms.append(dict(rule=rule, config=name, split=split, budget=b, model=m, deviation_pp=deviation,
                              never_positive_pp=never_positive, models_pp=models, errors_corrected=corrected,
                              predicted_positive=float(pred[m].mean())))
    pos, neg = np.flatnonzero(yo == 1), np.flatnonzero(yo == 0)
    ks = [int(round(b * n)) for b in BUDGETS]
    dev_rep = np.zeros((ORDERS, len(ks), len(names)))
    corr_rep = np.zeros((ORDERS, len(ks)))
    for r in range(ORDERS):
        rng = np.random.default_rng([5311, *test["seed_key"], r])
        o = np.concatenate([rng.permutation(pos), rng.permutation(neg)])[:ks[-1]]
        ce = np.cumsum(e[:, o].astype(np.int64), 1)
        cf = np.cumsum(wrong[o])
        for j, k in enumerate(ks):
            dev_rep[r, j] = 100 * (total - ce[:, k - 1]) / n
            corr_rep[r, j] = cf[k - 1] / wrong.sum()
    control = []
    for j, (b, k) in enumerate(zip(BUDGETS, ks)):
        if k <= len(pos):
            expected = total - k * e[:, pos].mean(1)
        else:
            expected = total - e[:, pos].sum(1) - (k - len(pos)) * e[:, neg].mean(1)
        selective = 100 * (total - e[:, order[:k]].sum(1)) / n
        for i, m in enumerate(names):
            control.append(dict(rule=rule, config=name, split=split, budget=b, model=m, n_pairs=n, reviewed=k,
                                observed_positives=len(pos), deviation_control_pp=float(dev_rep[:, j, i].mean()),
                                deviation_control_expected_pp=float(100 * expected[i] / n),
                                mse_control=float((dev_rep[:, j, i] ** 2).mean()), deviation_self_confidence_pp=float(selective[i]),
                                corrected_control=float(corr_rep[:, j].mean()),
                                corrected_self_confidence=float(wrong[order[:k]].sum() / wrong.sum())))
    return terms, control


def subsets(terms):
    out = []
    for rule in RULES:
        for name, _ in CONFIGS:
            for b in (0.0, 0.05):
                sel = [x for x in terms if x["rule"] == rule and x["config"] == name and x["budget"] == b]
                splits = sorted({x["split"] for x in sel})

                def mean_of(keep):
                    return float(np.mean([np.mean([x["deviation_pp"] for x in sel if x["split"] == s and keep(x["model"])]) for s in splits]))

                by_family = []
                for s in splits:
                    mm = {x["model"]: x["deviation_pp"] for x in sel if x["split"] == s}
                    by_family.append(np.mean([np.mean([mm[m] for m in f if m in mm]) for f in FAMILIES if any(m in mm for m in f)]))
                per_model = {}
                for x in sel:
                    per_model.setdefault(x["model"], []).append(x["deviation_pp"])
                mm = {m: float(np.mean(v)) for m, v in per_model.items()}
                out.append(dict(rule=rule, config=name, budget=b, all_models=mean_of(lambda m: True),
                                without_M3=mean_of(lambda m: m != "M3"),
                                without_M1_to_M4=mean_of(lambda m: m not in ("M1", "M2", "M3", "M4")),
                                equal_weight_per_family=float(np.mean(by_family)), only_M7=mean_of(lambda m: m == "M7"),
                                lowest_model=min(mm.values()), highest_model=max(mm.values()),
                                lowest_model_name=min(mm, key=mm.get), highest_model_name=max(mm, key=mm.get)))
    return out


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    terms, control = [], []
    for rule in RULES:
        for name, splits in CONFIGS:
            for split in splits:
                t, c = split_rows(rule, name, split)
                terms += t
                control += c
    pd.DataFrame(terms).to_csv(OUTPUTS / "deviation_terms.csv.gz", index=False)
    pd.DataFrame(control).to_csv(OUTPUTS / "observed_label_control.csv.gz", index=False)
    panel = pd.DataFrame(subsets(terms))
    panel.to_csv(OUTPUTS / "panel_subsets.csv", index=False)
    frame = pd.DataFrame(terms)
    summary = (frame[frame.budget.isin([0.0, 0.05])]
               .groupby(["rule", "config", "budget", "split"])[["deviation_pp", "never_positive_pp", "models_pp"]].mean()
               .groupby(["rule", "config", "budget"]).mean())
    print(summary.round(3).to_string())
    print(panel[panel.budget == 0.05].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

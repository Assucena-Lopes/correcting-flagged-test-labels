import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.build import load_goemotions, observed_and_others, split_indices
from flagged_review.core import OUTPUTS, REVIEW_BUDGETS, detector_order, load_test_set


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    d, labels, texts = load_goemotions()
    ids = texts.index
    rows = []
    for split in (1, 2, 3):
        test = load_test_set("goemotions_half", split)
        yo, yr = test["observed"], test["reference"]
        n_test, n_labels = yo.shape
        _, _, te, _, _ = split_indices(len(ids), split, "goemotions")
        observed, _ = observed_and_others(d, labels, ids, split, "id")
        assert (observed[te] == yo).all()
        pick = pd.Series(np.random.default_rng(split).random(len(d)), index=d.index).groupby(d["id"]).rank(method="first").values == 1
        five = d.groupby("id").rater_id.nunique().reindex(ids).values == 5
        five_ids = ids[five]
        others = d[(~pick) & d["id"].isin(five_ids).values].copy()
        others["o"] = np.random.default_rng([4300, split]).random(len(others))
        others["rank"] = others.groupby("id").o.rank(method="first")
        share = lambda k: others[others["rank"] <= k].groupby("id")[labels].mean().reindex(five_ids).values
        s1, s3, s4 = share(1), share(3), share(4)
        references = {"one annotator": s1 >= .5, "half of three": s3 >= .5, "half of four": s4 >= .5, "three or more of four": s4 > .5}
        position = {t: i for i, t in enumerate(five_ids)}
        rows_test = np.flatnonzero(five[te])
        rs = np.array([position[t] for t in ids[te][rows_test]])
        refs = {k: v[rs].astype(int) for k, v in references.items()}
        assert (refs["half of four"] == yr[rows_test]).all()
        yo5 = yo[rows_test]
        ok = lambda y: (y.sum(0) >= 5) & (len(y) - y.sum(0) >= 5)
        cols = np.flatnonzero(ok(yo5) & np.all([ok(y) for y in refs.values()], 0))
        models = [m for m in sorted(test["probs"]) if m != "M7"]
        preds = {m: (test["probs"][m][rows_test] >= .5).astype(int) for m in models}
        n5 = len(rows_test)
        keep = np.zeros((n_test, n_labels), bool)
        keep[rows_test] = True
        keep = keep.ravel()
        new_index = -np.ones(n_test * n_labels, int)
        new_index[keep] = np.arange(n5 * n_labels)
        order = detector_order(test["self_confidence"], test["seed_key"])
        order5 = new_index[order[keep[order]]]
        position5 = np.empty(n5 * n_labels, int)
        position5[order5] = np.arange(n5 * n_labels)
        for name, y5 in refs.items():
            errors = np.flatnonzero((yo5 != y5)[:, cols].ravel())
            r, c = np.divmod(errors, len(cols))
            flat = r * n_labels + cols[c]
            pos = position5[flat]
            n_pairs = n5 * len(cols)
            for budget in REVIEW_BUDGETS:
                k = int(round(budget * n5 * n_labels))
                remaining = pos >= k
                for m in models:
                    favor = preds[m][:, cols].ravel()[errors] == yo5[:, cols].ravel()[errors]
                    n_f, n_a = int((favor & remaining).sum()), int((~favor & remaining).sum())
                    rows.append(dict(split=split, reference=name, budget=budget, model=m, errors_in_favor=n_f, errors_against=n_a,
                                     deviation=(n_f - n_a) / n_pairs, texts=n5, labels=len(cols)))
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUTS / "stricter_references.csv", index=False)
    s = out.groupby(["reference", "budget"])[["deviation", "errors_in_favor"]].mean()
    s["deviation"] *= 100
    print(s.loc[(slice(None), [0.0, 0.05]), :].round(3).to_string())


if __name__ == "__main__":
    main()

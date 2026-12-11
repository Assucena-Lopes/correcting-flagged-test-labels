"""Appendix D, binary labels (Table D20): hate speech in MHS and personal attacks on Wikipedia Talk Labels.

The six configurations of the paper repeated with one binary label per comment, with the same panel, detectors, budgets and audit
procedures. Reads data/binary_test_sets and writes outputs/binary/.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from flagged_review.core import BINARY_CONFIGS, BUDGETS, DATASET_SIZES, OUTPUTS, REVIEW_BUDGETS, dataset_of, load_test_set, split_sizes
import audit_coverage
import audit_designs
import exact_audit
import selective_review

T05 = "threshold_0.5"


def rms(s):
    return float(np.sqrt(np.mean(np.square(s))))


def run_all(out):
    sel, panel, risk, designs, sizes, cov = [], [], [], [], [], []
    for name, splits in BINARY_CONFIGS:
        for split in splits:
            t = load_test_set(name, split)
            for rule in (T05, "per_label"):
                sel += selective_review.deviation_rows(t, rule, "all", 50 if rule == T05 else 0)
            panel += selective_review.panel_rows(t)
            r, s = exact_audit.risks(t, "all")
            risk += r
            sizes.append(s)
            designs += audit_designs.run(t, "all")
            rows, _, _, _ = audit_coverage.run_one(name, split, "all", 2000)
            cov += rows
            print(f"{name} split {split}", flush=True)
    frames = dict(zip(("selective_review", "model_panel", "exact_risk", "design_risk", "test_set_sizes", "coverage"),
                      map(pd.DataFrame, (sel, panel, risk, designs, sizes, cov))))
    for label, frame in frames.items():
        frame.to_csv(out / f"{label}.csv.gz", index=False)
    return frames


def identity_check(sel):
    """Largest difference between the deviation computed directly and from the two counts of Section 3."""
    worst = 0.0
    for name, splits in BINARY_CONFIGS:
        for split in splits:
            t = load_test_set(name, split)
            yo, yr = t["observed"].ravel(), t["reference"].ravel()
            s = sel[(sel.config == name) & (sel.split == split) & (sel.rule == T05) & (sel.detector == "self_confidence")]
            order = np.lexsort((np.random.default_rng([4901, *t["seed_key"]]).random(yo.size), -t["self_confidence"].ravel()))
            for b in REVIEW_BUDGETS:
                k = int(round(b * yo.size))
                labels = yo.copy()
                labels[order[:k]] = yr[order[:k]]
                for m, p in t["probs"].items():
                    direct = ((p.ravel() >= .5) == labels).mean() - ((p.ravel() >= .5) == yr).mean()
                    worst = max(worst, abs(direct - s[np.isclose(s.budget, b) & (s.model == m)].deviation.iloc[0]))
    return worst


def summarize(f):
    sel, panel, risk, designs, sizes, cov = (f[k] for k in ("selective_review", "model_panel", "exact_risk", "design_risk", "test_set_sizes", "coverage"))
    t05 = sel[sel.rule == T05]
    rows, budget_rows = [], []
    for name, _ in BINARY_CONFIGS:
        n_train, _, n_test, n_pilot = split_sizes(DATASET_SIZES[dataset_of(name)])
        row = dict(config=name, comments=DATASET_SIZES[dataset_of(name)], training_comments=n_train, test_comments=n_test, pilot_comments=n_pilot)
        z = sizes[sizes.config == name]
        p = panel[(panel.config == name) & (panel.rule == T05)]
        prevalence_reference = float(p.groupby("split").prevalence_reference.first().mean())
        row.update(test_instances=float(z.n_instances.mean()), label_error_rate=100 * float((z.label_errors / z.n_pairs).mean()),
                   prevalence_observed=100 * float(p.groupby("split").prevalence_observed.first().mean()),
                   prevalence_reference=100 * prevalence_reference,
                   panel_accuracy_mean=100 * float(p.accuracy_reference.mean()), never_positive_accuracy=100 * (1 - prevalence_reference),
                   sensitivity_mean=float(p.sensitivity.mean()), reviews_5=.05 * float(z.n_pairs.mean()))
        sc = t05[(t05.config == name) & (t05.detector == "self_confidence")]
        for detector in ("self_confidence", "calibrated_detector", "random"):
            for b in REVIEW_BUDGETS:
                d = t05[(t05.config == name) & (t05.detector == detector) & np.isclose(t05.budget, b)]
                row[f"deviation_{detector}_{b:.0%}"] = 100 * float(d.groupby(["split", "repetition"]).deviation.mean().groupby("split").mean().mean())
                if detector != "random":
                    row[f"rmse_{detector}_{b:.0%}"] = 100 * float(d.groupby("split").deviation.apply(rms).mean())
        first = sc[np.isclose(sc.budget, 0)].set_index(["split", "model"]).join(
            sc[np.isclose(sc.budget, .01)].set_index(["split", "model"])[["errors_in_favor", "errors_against"]], rsuffix="_1")
        row["first_1_corrected_against"] = float((first.errors_against - first.errors_against_1).mean())
        row["first_1_corrected_in_favor"] = float((first.errors_in_favor - first.errors_in_favor_1).mean())
        pl = sel[(sel.config == name) & (sel.rule == "per_label") & (sel.detector == "self_confidence")]
        for b in (0.0, 0.05):
            d = pl[np.isclose(pl.budget, b)]
            row[f"per_label_deviation_{b:.0%}"] = 100 * float(d.deviation.mean())
            row[f"per_label_rmse_{b:.0%}"] = 100 * float(d.groupby("split").deviation.apply(rms).mean())
        for b in BUDGETS:
            r = risk[(risk.config == name) & np.isclose(risk.budget, b)]
            uniform = float(r[r.procedure == "uniform_draw"].groupby("split").rmse_pp.apply(rms).mean())
            guided = float(r[r.procedure == "guided_draw"].groupby("split").rmse_pp.apply(rms).mean())
            selective = row[f"rmse_self_confidence_{b:.0%}"]
            budget_rows.append(dict(config=name, budget=b, reviews=b * float(z.n_pairs.mean()), uniform=uniform, guided=guided,
                                    selective=selective, uniform_smaller=bool(uniform < selective)))
        row["budgets_uniform_smaller"] = sum(r["uniform_smaller"] for r in budget_rows if r["config"] == name)
        r5 = risk[(risk.config == name) & np.isclose(risk.budget, .05)]
        for proc in ("uniform_draw", "instance_sample", "uniform_draw_posterior", "guided_draw", "random_review", "uniform_draw_same_cost"):
            row[f"rmse_{proc}_5%"] = float(r5[r5.procedure == proc].groupby("split").rmse_pp.apply(rms).mean())
        ney = designs[(designs.config == name) & (designs.procedure == "stratified_neyman") & np.isclose(designs.budget, .05)]
        row["rmse_neyman_5%"] = float(ney.groupby("split").rmse_pp.apply(rms).mean())
        for b in BUDGETS:
            c = cov[(cov.config == name) & np.isclose(cov.budget, b) & ((cov.procedure != "instance_sample") | (cov["quantile"] == "t"))]
            for proc in ("uniform_draw", "uniform_draw_posterior", "guided_draw"):
                row[f"coverage_{proc}_{b:.0%}"] = 100 * float(c[c.procedure == proc].coverage.mean())
            row[f"errors_found_uniform_{b:.0%}"] = float(c[c.procedure == "uniform_draw"].mean_errors_found.mean())
        for b, label in ((0.0, "no_review"), (0.05, "after_5%")):
            inverted = compared = 0
            for split, d in sc[np.isclose(sc.budget, b)].groupby("split"):
                n_pairs = int(z[z.split == split].n_pairs.iloc[0])
                ref = (p[p.split == split].set_index("model").accuracy_reference * n_pairs).round().astype(int)
                d = d.set_index("model")
                measured = ref + d.errors_in_favor - d.errors_against
                for a, c in combinations(sorted(ref.index), 2):
                    if ref[a] != ref[c]:
                        compared += 1
                        inverted += (measured[a] - measured[c]) * (ref[a] - ref[c]) < 0
            row[f"inverted_pairs_{label}"] = inverted
            row["pairs_compared"] = compared
        rows.append(row)
    return pd.DataFrame(rows).set_index("config"), pd.DataFrame(budget_rows)


def main():
    out = OUTPUTS / "binary"
    out.mkdir(parents=True, exist_ok=True)
    (OUTPUTS / "coverage_repetitions").mkdir(parents=True, exist_ok=True)
    frames = run_all(out)
    summary, budgets = summarize(frames)
    summary.to_csv(out / "summary.csv")
    budgets.to_csv(out / "budget_comparison.csv", index=False)
    worst = identity_check(frames["selective_review"])
    print(f"identity of Section 3: largest |direct - counted| {worst:.1e}")
    pd.set_option("display.width", 250)
    print(summary.T.round(3).to_string())


if __name__ == "__main__":
    main()

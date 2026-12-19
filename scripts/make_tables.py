import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import CONFIG_NAMES, DISPLAY, OUTPUTS, llm_folds, pilot_instances, pilot_instances_distinct

TABLES = OUTPUTS / "tables"
T05, ALL = "threshold_0.5", "all"


def rms_then_mean(frame, value):
    inner = frame.groupby(["config", "split"])[value].apply(lambda s: float(np.sqrt(np.mean(np.square(s)))))
    return inner.groupby("config").mean()


def mean_by_config(frame, value):
    return frame.groupby("config")[value].mean()


class Table:
    def __init__(self, name):
        self.name, self.rows = name, []

    def add(self, row, series_or_dict, scale=1.0):
        for config, v in dict(series_or_dict).items():
            self.rows.append(dict(table=self.name, row=row, column=config, value=float(v) * scale))

    def frame(self):
        return pd.DataFrame(self.rows)

    def write(self):
        f = self.frame()
        f.to_csv(TABLES / f"{self.name}.csv", index=False)
        wide = f.pivot_table(index="row", columns="column", values="value", sort=False)
        cols = [c for c in CONFIG_NAMES if c in wide.columns] + [c for c in wide.columns if c not in CONFIG_NAMES]
        wide = wide[cols].rename(columns=DISPLAY)
        lines = ["| | " + " | ".join(wide.columns) + " |", "|---" * (len(wide.columns) + 1) + "|"]
        for r, vals in wide.iterrows():
            lines.append(f"| {r} | " + " | ".join("" if pd.isna(v) else f"{v:.4g}" if abs(v) < 1000 else f"{v:.0f}" for v in vals) + " |")
        (TABLES / f"{self.name}.md").write_text("\n".join(lines) + "\n")
        return f


def inverted_pairs(dev, panel, sizes, budget):
    out = {}
    for config in CONFIG_NAMES:
        total = compared = 0
        for split, d in dev[(dev.config == config) & (dev.budget == budget)].groupby("split"):
            n_pairs = int(sizes[(sizes.config == config) & (sizes.split == split)].n_pairs.iloc[0])
            p = panel[(panel.config == config) & (panel.split == split)].set_index("model").accuracy_reference
            reference = (p * n_pairs).round().astype(int)
            d = d.set_index("model")
            measured = reference + d.errors_in_favor - d.errors_against
            for a, b in combinations(sorted(p.index), 2):
                if reference[a] == reference[b]:
                    continue
                compared += 1
                if (measured[a] - measured[b]) * (reference[a] - reference[b]) < 0:
                    total += 1
        out[config] = (total, compared)
    return out


def main():
    TABLES.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(OUTPUTS / "selective_review.csv.gz")
    risk = pd.read_csv(OUTPUTS / "exact_risk.csv.gz")
    designs = pd.read_csv(OUTPUTS / "design_risk.csv.gz")
    panel = pd.read_csv(OUTPUTS / "model_panel.csv")
    sizes = pd.read_csv(OUTPUTS / "test_set_sizes.csv")
    kinds = pd.read_csv(OUTPUTS / "selective_review_error_kinds.csv")
    reach = pd.read_csv(OUTPUTS / "selective_review_instances.csv")
    sizes_all = sizes[sizes.population == ALL]

    def review(rule=T05, population=ALL, detector="self_confidence", budget=0.05):
        s = sel[(sel.rule == rule) & (sel.population == population) & (sel.detector == detector)]
        return s if budget is None else s[np.isclose(s.budget, budget)]

    def exact(procedure, budget=0.05, population=ALL):
        r = risk[(risk.procedure == procedure) & (risk.population == population)]
        return r if budget is None else r[np.isclose(r.budget, budget)]

    out = []

    t1 = Table("table1_configurations")
    t1.add("instances", mean_by_config(sizes_all, "n_instances"))
    t1.add("labels", mean_by_config(sizes_all, "n_labels"))
    t1.add("errors_percent", mean_by_config(sizes_all.assign(r=sizes_all.label_errors / sizes_all.n_pairs), "r"), 100)
    out.append(t1.write())

    t2 = Table("table2_selective_review")
    dev = review(budget=None)
    t2.add("deviation, no review", mean_by_config(review(budget=0.0), "deviation"), 100)
    t2.add("deviation, selective review", mean_by_config(review(), "deviation"), 100)
    t2.add("RMSE, no review", rms_then_mean(review(budget=0.0), "deviation"), 100)
    t2.add("RMSE, selective review", rms_then_mean(review(), "deviation"), 100)
    t2.add("remaining errors in favor, selective review", mean_by_config(review(), "errors_in_favor"))
    t2.add("remaining errors against, selective review", mean_by_config(review(), "errors_against"))
    p05 = panel[panel.rule == T05]
    inv0, inv5 = inverted_pairs(dev, p05, sizes_all, 0.0), inverted_pairs(dev, p05, sizes_all, 0.05)
    t2.add("inverted pairs, no review", {c: v[0] for c, v in inv0.items()})
    t2.add("inverted pairs, selective review", {c: v[0] for c, v in inv5.items()})
    t2.add("pairs of models compared", {c: v[1] for c, v in inv0.items()})
    t2.add("mean sensitivity, threshold 0.5", mean_by_config(p05, "sensitivity"))
    t2.add("mean sensitivity, per-label threshold", mean_by_config(panel[panel.rule == "per_label"], "sensitivity"))
    t2.add("per-label threshold: deviation, no review", mean_by_config(review("per_label", budget=0.0), "deviation"), 100)
    t2.add("per-label threshold: deviation, selective review", mean_by_config(review("per_label"), "deviation"), 100)
    t2.add("per-label threshold: RMSE, no review", rms_then_mean(review("per_label", budget=0.0), "deviation"), 100)
    t2.add("per-label threshold: RMSE, selective review", rms_then_mean(review("per_label"), "deviation"), 100)
    out.append(t2.write())

    reanalyses_file = OUTPUTS / "reanalyses_exact.csv.gz"
    rx = pd.read_csv(reanalyses_file) if reanalyses_file.exists() else None

    def reanalysis(procedure, budget=0.05):
        return rms_then_mean(rx[(rx.procedure == procedure) & np.isclose(rx.budget, budget)], "rmse_pp")

    t3 = Table("table3_audit")
    t3.add("selective review, self-confidence", rms_then_mean(review(), "deviation"), 100)
    t3.add("uniform draw", rms_then_mean(exact("uniform_draw"), "rmse_pp"))
    if rx is not None:
        t3.add("uniform draw, regression", reanalysis("regression_observed"))
    t3.add("instance sample", rms_then_mean(exact("instance_sample"), "rmse_pp"))
    t3.add("guided draw", rms_then_mean(exact("guided_draw"), "rmse_pp"))
    if rx is not None:
        t3.add("guided draw with the guard", reanalysis("guided_draw_guard_lt1"))
    ney = designs[(designs.procedure == "stratified_neyman") & (designs.population == ALL) & np.isclose(designs.budget, 0.05)]
    t3.add("uniform draw with the pilot and the 5% spent on the test set", rms_then_mean(exact("uniform_draw_same_cost"), "rmse_pp"))
    t3.add("same, LLM with the distinct texts of the pilot", rms_then_mean(exact("uniform_draw_same_cost_distinct"), "rmse_pp"))
    out.append(t3.write())

    t4 = Table("table4_budget")
    for b in (0.01, 0.02, 0.05, 0.10, 0.20):
        t4.add(f"selective review, self-confidence, {b:.0%}", rms_then_mean(review(budget=b), "deviation"), 100)
    for b in (0.01, 0.02, 0.05, 0.10, 0.20):
        t4.add(f"uniform draw, {b:.0%}", rms_then_mean(exact("uniform_draw", b), "rmse_pp"))
    kept = exact("kept_corrections", None)
    for label, b1, b2 in (("5% (2% and 3%)", 0.02, 0.03), ("10% (5% and 5%)", 0.05, 0.05), ("20% (10% and 10%)", 0.10, 0.10)):
        k = kept[np.isclose(kept.first_stage, b1) & np.isclose(kept.second_stage, b2)]
        t4.add(f"corrections kept, {label}", rms_then_mean(k, "rmse_pp"))
    out.append(t4.write())

    te = Table("tableD6_evaluation")
    te.add("deviation, no review", mean_by_config(review(budget=0.0), "deviation"), 100)
    te.add("deviation, selective review, self-confidence", mean_by_config(review(), "deviation"), 100)
    te.add("deviation, selective review, calibrated detector", mean_by_config(review(detector="calibrated_detector"), "deviation"), 100)
    te.add("RMSE, no review", rms_then_mean(review(budget=0.0), "deviation"), 100)
    te.add("RMSE, selective review, self-confidence", rms_then_mean(review(), "deviation"), 100)
    te.add("RMSE, selective review, calibrated detector", rms_then_mean(review(detector="calibrated_detector"), "deviation"), 100)
    for label, proc in (("random review, simple accuracy", "random_review"), ("uniform draw", "uniform_draw"),
                        ("instance sample", "instance_sample"), ("uniform draw with the posterior", "uniform_draw_posterior"),
                        ("guided draw", "guided_draw")):
        te.add(f"RMSE, {label}", rms_then_mean(exact(proc), "rmse_pp"))
    te.add("RMSE, posterior of the detector, without review", rms_then_mean(exact("posterior_without_review", 0.0), "rmse_pp"))
    out.append(te.write())

    tp = Table("tableD7_panel")
    tp.add("prevalence observed (%)", mean_by_config(p05.drop_duplicates(["config", "split"]), "prevalence_observed"), 100)
    tp.add("prevalence reference (%)", mean_by_config(p05.drop_duplicates(["config", "split"]), "prevalence_reference"), 100)
    never = p05.drop_duplicates(["config", "split"]).assign(v=lambda d: d.prevalence_reference - d.prevalence_observed)
    tp.add("never positive (pp)", mean_by_config(never, "v"), 100)
    g = p05.groupby("config")
    for col, label, scale in (("predicted_positive_fraction", "predicted positives (%)", 100),
                              ("accuracy_reference", "accuracy against the reference (%)", 100),
                              ("sensitivity", "sensitivity against the reference", 1)):
        tp.add(f"{label}, min", g[col].min(), scale)
        tp.add(f"{label}, max", g[col].max(), scale)
    out.append(tp.write())

    tm = Table("tableD8_by_model")
    d0 = review(budget=0.0).set_index(["config", "split", "model"]).deviation
    d5 = review().set_index(["config", "split", "model"]).deviation
    j = pd.DataFrame(dict(before=d0, after=d5)).reset_index()
    tm.add("cases", j.groupby("config").size())
    tm.add("measured accuracy rose", j.assign(v=j.after > j.before).groupby("config").v.sum())
    tm.add("more distant from the reference", j.assign(v=j.after.abs() > j.before.abs()).groupby("config").v.sum())
    tm.add("above the reference", j.assign(v=j.after > 0).groupby("config").v.sum())
    tm.add("inverted pairs, no review", {c: v[0] for c, v in inv0.items()})
    tm.add("inverted pairs, after review", {c: v[0] for c, v in inv5.items()})
    tm.add("pairs compared", {c: v[1] for c, v in inv0.items()})
    for row in ("cases", "measured accuracy rose", "more distant from the reference", "above the reference"):
        tm.rows.append(dict(table=tm.name, row=row, column="total", value=float(sum(r["value"] for r in tm.rows if r["row"] == row))))
    tm.rows.append(dict(table=tm.name, row="inverted pairs, no review", column="total", value=float(sum(v[0] for v in inv0.values()))))
    tm.rows.append(dict(table=tm.name, row="inverted pairs, after review", column="total", value=float(sum(v[0] for v in inv5.values()))))
    tm.rows.append(dict(table=tm.name, row="pairs compared", column="total", value=float(sum(v[1] for v in inv0.values()))))
    out.append(tm.write())

    tl = Table("tableD12_uniform_share")
    for lam in ("0", "0.1", "0.2", "0.4", "1"):
        x = designs[(designs.procedure == f"guided_draw_lambda_{lam}") & (designs.population == ALL) & np.isclose(designs.budget, 0.05)]
        tl.add(f"lambda {lam}", rms_then_mean(x, "rmse_pp"))
        if lam == "0":
            per_split = x.groupby(["config", "split"]).rmse_pp.apply(lambda s: float(np.sqrt(np.mean(np.square(s)))))
            for (c, s), v in per_split.items():
                tl.rows.append(dict(table=tl.name, row=f"lambda 0, split {s}", column=c, value=v))
    tl.add("uniform draw", rms_then_mean(exact("uniform_draw"), "rmse_pp"))
    out.append(tl.write())

    ti = Table("tableD15_instance_designs")
    for label, proc in (("guided, instances", "guided_instances"), ("uniform, with the posterior", "uniform_instances_posterior"),
                        ("uniform, with the observed label", "uniform_instances_observed"), ("instance sample", "instance_sample")):
        x = designs[(designs.procedure == proc) & (designs.population == ALL) & np.isclose(designs.budget, 0.05)]
        ti.add(label, rms_then_mean(x, "rmse_pp"))
    ti.add("guided by pair", rms_then_mean(exact("guided_draw"), "rmse_pp"))
    out.append(ti.write())

    tc = Table("tableD13_cost")
    pairs = mean_by_config(sizes_all, "n_pairs")
    labels = mean_by_config(sizes_all, "n_labels")
    inst = mean_by_config(sizes_all, "n_instances")
    pilot = pd.Series({c: pilot_instances(c) for c in CONFIG_NAMES})
    distinct = pd.Series({c: pilot_instances_distinct(c) for c in CONFIG_NAMES})
    touched = mean_by_config(exact("guided_draw_instances_touched"), "instances")
    tc.add("reviewed pairs, whole test set", pairs)
    tc.add("reviewed pairs, budget of 5%", 0.05 * pairs)
    tc.add("reviewed pairs, pilot", pilot * labels)
    tc.add("pilot / budget of 5%", pilot * labels / (0.05 * pairs))
    tc.add("pilot / budget of 5%, distinct", distinct * labels / (0.05 * pairs))
    tc.add("RMSE of the uniform draw with the pilot and the 5%", rms_then_mean(exact("uniform_draw_same_cost"), "rmse_pp"))
    tc.add("RMSE of the uniform draw with the pilot and the 5%, distinct", rms_then_mean(exact("uniform_draw_same_cost_distinct"), "rmse_pp"))
    tc.add("instances read, whole test set", inst)
    tc.add("instances read, guided draw", touched)
    tc.add("instances read, pilot", pilot)
    tc.add("(pilot + guided draw) / test set", (pilot + touched) / inst)
    tc.add("(pilot + guided draw) / test set, distinct", (distinct + touched) / inst)
    llm_fold_ratio = (pilot_instances("llm_half") / 5 + touched["llm_half"] / 5) / (inst["llm_half"] / 5)
    tc.rows.append(dict(table=tc.name, row="LLM, one fold: (pilot + guided draw) / test set", column="llm_half", value=llm_fold_ratio))
    tc.add("instances read, pilot, distinct", distinct)
    tc.add("reviewed pairs, pilot, distinct", distinct * labels)
    folds = llm_folds()
    pilots = [set(f["train"][f["pilot"]]) for f in folds]
    in_other = sum(sum(t in set().union(*(p for j, p in enumerate(pilots) if j != k)) for t in f["test"]) for k, f in enumerate(folds))
    tc.rows.append(dict(table=tc.name, row="LLM: pooled test texts in the pilot of another fold (%)", column="llm_half",
                        value=100 * in_other / sum(len(f["test"]) for f in folds)))
    out.append(tc.write())

    tn = Table("text_numbers")
    d1p = review(budget=0.01)
    first = d0.to_frame("x")
    a0 = review(budget=0.0).set_index(["config", "split", "model"])
    a1 = d1p.set_index(["config", "split", "model"])
    tn.add("errors against fixed in the first 1%", (a0.errors_against - a1.errors_against).groupby("config").mean())
    tn.add("errors in favor fixed in the first 1%", (a0.errors_in_favor - a1.errors_in_favor).groupby("config").mean())
    for b in (0.01, 0.02, 0.05, 0.10, 0.20):
        m = mean_by_config(review(budget=b), "deviation")
        tn.add(f"mean deviation positive at {b:.0%}", (m > 0).astype(int))
    per_split = review().groupby(["config", "split"]).deviation.mean()
    tn.add("splits with positive mean deviation at 5%", (per_split > 0).groupby("config").sum())
    fixed = review().drop_duplicates(["config", "split"]).assign(r=lambda d: d.errors_fixed / d.label_errors)
    tn.add("fraction of label errors corrected at 5%", mean_by_config(fixed, "r"))
    fixed20 = review(budget=0.2).drop_duplicates(["config", "split"]).assign(r=lambda d: d.errors_fixed / d.label_errors)
    tn.add("fraction of label errors corrected at 20%", mean_by_config(fixed20, "r"))
    for kind in ("observed_positive_denied", "reference_positive_omitted"):
        for b in (0.0, 0.05):
            k = kinds[(kinds.kind == kind) & np.isclose(kinds.budget, b)]
            tn.add(f"{kind}, budget {b:.0%}, errors", mean_by_config(k, "remaining_errors"))
            tn.add(f"{kind}, budget {b:.0%}, in favor", mean_by_config(k, "in_favor"))
            tn.add(f"{kind}, budget {b:.0%}, against", mean_by_config(k, "against"))
    r5 = reach[np.isclose(reach.budget, 0.05)]
    tn.add("fraction of instances reached by selective review at 5%", mean_by_config(r5, "fraction_reached"))
    tn.add("fraction of instances read by the guided draw at 5%", touched / inst)
    h1 = rms_then_mean(exact("uniform_draw"), "rmse_pp")
    h3 = rms_then_mean(exact("uniform_draw_posterior"), "rmse_pp")
    h4 = rms_then_mean(exact("guided_draw"), "rmse_pp")
    sc = rms_then_mean(review(), "deviation") * 100
    tn.add("selective review / uniform draw", sc / h1)
    ratios = pd.concat([100 * rms_then_mean(review(budget=b), "deviation") / rms_then_mean(exact("uniform_draw", b), "rmse_pp")
                        for b in (0.01, 0.02, 0.05, 0.10, 0.20)])
    read = 100 * (1 - 0.95 ** labels)
    for row, values in (("selective review / uniform draw, five budgets", ratios),
                        ("instances read by the uniform draw of pairs at 5% (%)", read)):
        tn.rows += [dict(table=tn.name, row=row, column=k, value=float(v)) for k, v in (("min", values.min()), ("max", values.max()))]
    tn.add("selective review / instance sample", sc / rms_then_mean(exact("instance_sample"), "rmse_pp"))
    tn.add("uniform draw / guided draw", h1 / h4)
    tn.add("selective review / guided draw", sc / h4)
    tn.add("uniform draw with the posterior / guided draw", h3 / h4)
    tn.add("uniform draw with the posterior / uniform draw - 1", h3 / h1 - 1)
    tn.add("Neyman / guided draw", rms_then_mean(ney, "rmse_pp") / h4)
    tn.add("guided draw / uniform draw same cost", h4 / rms_then_mean(exact("uniform_draw_same_cost"), "rmse_pp"))
    for lam in ("0.1", "0.4"):
        x = designs[(designs.procedure == f"guided_draw_lambda_{lam}") & (designs.population == ALL) & np.isclose(designs.budget, 0.05)]
        tn.add(f"lambda {lam} / lambda 0.2 - 1", rms_then_mean(x, "rmse_pp") / h4 - 1)
    zero = designs[(designs.procedure == "guided_draw_lambda_0") & (designs.population == ALL) & np.isclose(designs.budget, 0.05)]
    tn.add("lambda 0: maximum fraction of pairs with zero probability", zero.groupby("config").fraction_pi_zero.max())
    out.append(tn.write())


    tx = Table("text_numbers_appendix")
    rare_file = OUTPUTS / "mhs_all_rare_labels.csv"
    if rare_file.exists():
        rl = pd.read_csv(rare_file)
        tx.rows += [dict(table=tx.name, row="share of the guided-draw risk from rare labels", column=c, value=v)
                    for c, v in (("min", rl.share_rare.min()), ("max", rl.share_rare.max()))]
        s1 = rl[rl.split == 1].iloc[0]
        for k in ("share_top_label", "top_label_wrong_pairs", "top_label_errors"):
            tx.rows.append(dict(table=tx.name, row=f"split 1, {k}", column="mhs_all", value=float(s1[k])))
        tx.rows.append(dict(table=tx.name, row="without rare labels, guided / uniform with the posterior", column="mhs_all",
                            value=rl.guided_over_uniform_posterior_without_rare.mean()))
        tx.rows.append(dict(table=tx.name, row="without rare labels, guided / uniform", column="mhs_all",
                            value=rl.guided_over_uniform_without_rare.mean()))
    for label, proc in (("guided draw", "guided_draw"), ("uniform draw with the posterior", "uniform_draw_posterior"),
                        ("uniform draw", "uniform_draw"), ("instance sample", "instance_sample")):
        tx.add(f"mask, {label}", rms_then_mean(exact(proc, population="mask"), "rmse_pp"))
    tx.add("mask, posterior without review", rms_then_mean(exact("posterior_without_review", 0.0, "mask"), "rmse_pp"))
    m5 = review(population="mask")
    tx.add("mask, model trained on the reference after review", mean_by_config(m5[m5.model == "M7"], "deviation"), 100)
    tx.add("mask, other models after review", mean_by_config(m5[m5.model != "M7"], "deviation"), 100)
    a5 = review()
    tx.add("model trained on the reference after review", mean_by_config(a5[a5.model == "M7"], "deviation"), 100)
    m9 = a5[a5.model == "M9"]
    if len(m9):
        tx.add("COCO, M9 after review", mean_by_config(m9, "deviation"), 100)
        tx.add("COCO, models M1-M6 and M8 after review", mean_by_config(a5[a5.config.str.startswith("coco") & ~a5.model.isin(["M7", "M9"])], "deviation"), 100)
    below = a5[(a5.config == "mhs_all") & (a5.model.isin(["M1", "M2", "M3", "M4"])) & (a5.deviation < 0)]
    tx.rows.append(dict(table=tx.name, row="MHS all, linear models below the reference after review: cases", column="mhs_all", value=len(below)))
    tx.rows.append(dict(table=tx.name, row="MHS all, linear models below the reference after review: models", column="mhs_all", value=below.model.nunique()))
    pv = risk[(risk.population == ALL) & np.isclose(risk.budget, 0.05) & (risk.config == "mhs_all")].pivot_table(index=["split", "model"], columns="procedure", values="rmse_pp")
    tx.rows.append(dict(table=tx.name, row="MHS all: model and split combinations in which the guided draw has a larger exact RMSE than the uniform draw at 5%",
                        column="mhs_all", value=float((pv.guided_draw > pv.uniform_draw).sum())))
    sm = sizes[sizes.population == "mask"]
    tx.add("mask, predicted variance factor", mean_by_config(sm, "predicted_variance_factor"))
    tx.add("mask, observed variance factor", mean_by_config(sm, "observed_variance_factor"))
    f = mean_by_config(sm, "predicted_variance_factor") / mean_by_config(sm, "observed_variance_factor") - 1
    tx.add("mask, predicted / observed variance factor - 1", f)
    from scipy.stats import kendalltau
    for rule in (T05, "per_label"):
        taus = panel[panel.rule == rule].groupby(["config", "split"]).apply(
            lambda d: kendalltau(d.accuracy_observed, d.accuracy_reference)[0], include_groups=False).groupby("config").mean()
        tx.rows += [dict(table=tx.name, row=f"Kendall tau without review, {rule}", column=k, value=v)
                    for k, v in (("min", taus.min()), ("max", taus.max()))]
        tx.rows.append(dict(table=tx.name, row=f"Kendall tau without review, {rule}", column="llm_half", value=taus.loc["llm_half"]))
    out.append(tx.write())

    keys = ["config", "split", "model"]
    by_model = review()[keys + ["deviation"]].merge(exact("uniform_draw")[keys + ["rmse_pp"]], on=keys, validate="one_to_one")
    by_model = pd.DataFrame(dict(config=by_model.config, split=by_model.split, model=by_model.model,
                                 deviation_selective_pp=100 * by_model.deviation, rmse_uniform_pp=by_model.rmse_pp))
    by_model["uniform_below"] = by_model.rmse_uniform_pp < by_model.deviation_selective_pp.abs()
    by_model["selective_below"] = by_model.deviation_selective_pp.abs() < by_model.rmse_uniform_pp
    by_model = by_model.sort_values(keys, key=lambda c: c.map(CONFIG_NAMES.index) if c.name == "config" else c)
    by_model.to_csv(OUTPUTS / "uniform_draw_by_model.csv", index=False)
    tu = Table("text_uniform_draw_by_model")
    g = by_model.groupby("config")
    counts = {"cases, by model and split": g.size(),
              "uniform draw with 5%: exact RMSE below the absolute deviation after selective review": g.uniform_below.sum(),
              "selective review: absolute deviation below the exact RMSE of the uniform draw with 5%": g.selective_below.sum(),
              "ties": g.size() - g.uniform_below.sum() - g.selective_below.sum()}
    for row, v in counts.items():
        tu.add(row, v)
        tu.rows.append(dict(table=tu.name, row=row, column="total", value=float(v.sum())))
    every = g.uniform_below.all().astype(int)
    tu.add("uniform draw below in every case", every)
    tu.rows.append(dict(table=tu.name, row="configurations in which the uniform draw is below in every case", column="count", value=float(every.sum())))
    exceptions = by_model[by_model.selective_below]
    linear = ["M1", "M2", "M3", "M4"]
    lr = exceptions[exceptions.model.isin(linear)]
    zero = pd.Series(0, index=list(g.groups))
    tu.add("exceptions: splits with the model trained on the reference (M7)", exceptions[exceptions.model == "M7"].groupby("config").size().reindex(zero.index, fill_value=0))
    tu.add("exceptions: logistic regressions trained on the observed labels (M1 to M4)", lr.groupby("config").model.nunique().reindex(zero.index, fill_value=0))
    tu.add("exceptions: largest number of splits of one logistic regression trained on the observed labels",
           lr.groupby(["config", "model"]).size().groupby("config").max().reindex(zero.index, fill_value=0))
    tu.rows.append(dict(table=tu.name, row="exceptions: cases of the other models", column="total",
                        value=float((~exceptions.model.isin(linear + ["M7"])).sum())))
    out.append(tu.write())

    grid_dir = OUTPUTS / "budget_grid"
    if (grid_dir / "early.csv").exists():
        early = pd.read_csv(grid_dir / "early.csv")
        peaks = pd.read_csv(grid_dir / "grid_peaks.csv").set_index("config")
        integer = pd.read_csv(grid_dir / "integer_peaks.csv")
        tb = Table("budget_grid")
        tb.add("corrected in the first 1%: against", mean_by_config(early, "first_against"))
        tb.add("corrected in the first 1%: in favor", mean_by_config(early, "first_favor"))
        tb.add("disagreements of the detector (%)", mean_by_config(early, "disagree"))
        tb.add("grid budget with the largest mean deviation (%)", peaks.budget)
        tb.add("largest mean deviation on the grid", peaks.deviation)
        tb.rows.append(dict(table=tb.name, row="configurations whose grid budget with the largest mean deviation is within one point of 5%",
                            column="count", value=float(((peaks.budget - 5).abs() <= 1).sum())))
        tb.add("first integer cut with the largest mean deviation (%)", mean_by_config(integer, "first_max"))
        tb.add("mean deviation at the cut of the disagreements", mean_by_config(integer, "at_cut"))
        tb.add("largest mean deviation over the integer cuts", mean_by_config(integer, "peak"))
        out.append(tb.write())
    clip_file = OUTPUTS / "posterior_clipping.csv"
    if clip_file.exists():
        cl = pd.read_csv(clip_file)
        c5 = cl[np.isclose(cl.budget, 5)]
        tk = Table("posterior_clipping")
        for eps in sorted(c5.epsilon.unique()):
            tk.add(f"guided draw with 5%, posterior clipped at {eps:g}", mean_by_config(c5[c5.epsilon == eps], "guided"))
        out.append(tk.write())
    validation_file = OUTPUTS / "validation_models" / "tuned.csv"
    if validation_file.exists():
        tuned = pd.read_csv(validation_file)
        tv = Table("validation_models")
        measures = (("sensitivity", "sensitivity"), ("above_negative", "accuracy minus that of a classifier that never predicts a positive"),
                    ("d0", "deviation, no review"), ("d5", "deviation, selective review"), ("uniform", "RMSE of the uniform draw"))
        for (family, objective), part in tuned.groupby(["family", "objective"]):
            for col, measure in measures:
                tv.add(f"{family}, {objective}: {measure}", mean_by_config(part, col))
        tv.rows.append(dict(table=tv.name, row="fits", column="total", value=float(len(tuned))))
        tv.rows.append(dict(table=tv.name, row="fits with a positive deviation after review", column="total", value=float((tuned.d5 > 0).sum())))
        lr = tuned[(tuned.config == "goemotions_half") & (tuned.family == "LR") & (tuned.objective == "F1")]
        for _, r in lr.iterrows():
            tv.rows.append(dict(table=tv.name, row=f"LR, F1: deviation, selective review, split {int(r.split)}", column="goemotions_half", value=float(r.d5)))
        tv.rows.append(dict(table=tv.name, row="LR, F1: splits in which the absolute deviation is below the RMSE of the uniform draw",
                            column="goemotions_half", value=float((lr.abs5 < lr.uniform).sum())))
        f1 = tuned[tuned.objective == "F1"].groupby(["config", "family"])[["d0", "d5"]].mean()
        tv.add("F1: families whose mean deviation is closer to zero after review", (f1.d5.abs() < f1.d0.abs()).groupby("config").sum())
        out.append(tv.write())
    rater_file = OUTPUTS / "single_rater.csv"
    if rater_file.exists():
        sr = pd.read_csv(rater_file).groupby(["config", "split"])[["perfect", "single"]].mean().reset_index()
        ts = Table("single_rater")
        ts.add("deviation, perfect review", mean_by_config(sr, "perfect"))
        ts.add("deviation, one other rater", mean_by_config(sr, "single"))
        for _, r in sr.iterrows():
            ts.rows.append(dict(table=ts.name, row=f"deviation, one other rater, split {int(r.split)}", column=r.config, value=float(r.single)))
        out.append(ts.write())
    knot_file = OUTPUTS / "knot_spacing.csv"
    if knot_file.exists():
        ks = pd.read_csv(knot_file)
        tn2 = Table("knot_spacing")
        for _, r in ks.iterrows():
            tn2.rows.append(dict(table=tn2.name, row=f"{r.method}: RMSE of the guided draw with 5%, split {int(r.split)}", column=r.config, value=float(r.rmse)))
            tn2.rows.append(dict(table=tn2.name, row=f"{r.method}: knots removed, split {int(r.split)}", column=r.config, value=float(r.knots_removed)))
        spaced = ks[ks.method == "spaced"]
        tn2.add("spaced: RMSE of the guided draw with 5%", mean_by_config(spaced, "rmse"))
        others = spaced[spaced.config != "mhs_all"]
        tn2.rows.append(dict(table=tn2.name, row="other configurations: knots removed", column="total", value=float(others.knots_removed.sum())))
        original = rms_then_mean(exact("guided_draw"), "rmse_pp")
        refit = mean_by_config(others, "rmse")
        tn2.rows.append(dict(table=tn2.name, row="other configurations: RMSE different from the original at the third decimal", column="total",
                             value=float((refit.round(3) != original.reindex(refit.index).round(3)).sum())))
        out.append(tn2.write())

    co_file = OUTPUTS / "cooccurrence_ratio.csv"
    if co_file.exists():
        co = pd.read_csv(co_file).set_index("dataset")
        tr = Table("tableC1_cooccurrence")
        for k in ("ratio", "ci_low", "ci_high"):
            tr.add(k, co[k])
        out.append(tr.write())
    sim_file = OUTPUTS / "closed_forms_simulation.csv"
    if sim_file.exists():
        sm = pd.read_csv(sim_file)
        sm = sm[sm.model == "bayes"].set_index("scenario")
        ts = Table("tableC3_closed_forms")
        for k in ("bias_no_review_predicted", "bias_no_review_simulated", "bias_disagreements_predicted", "bias_disagreements_simulated", "sensitivity"):
            ts.add(k, sm[k])
        path = pd.read_csv(OUTPUTS / "closed_forms_review_path.csv").set_index("scenario")
        for k in ("crosses_zero_at", "peak", "peak_at", "disagreement_rate", "errors_agreeing_with_bayes", "bayes_error"):
            ts.add(k, path[k])
        out.append(ts.write())

    strict_file = OUTPUTS / "stricter_references.csv"
    if strict_file.exists():
        st = pd.read_csv(strict_file)
        tt = Table("appendixD_stricter_references")
        tt.add("deviation after 5%", st[np.isclose(st.budget, .05)].groupby("reference").deviation.mean(), 100)
        tt.add("errors in favor before review", st[st.budget == 0].groupby("reference").errors_in_favor.mean())
        out.append(tt.write())

    pilot_file = OUTPUTS / "pilot_size.csv.gz"
    if pilot_file.exists():
        ps = pd.read_csv(pilot_file)
        ps = ps[np.isclose(ps.budget, .05)]
        tq = Table("tableD14_pilot_size")
        for (config, pilot), g in ps.groupby(["config", "pilot"]):
            budget_pairs = 0.05 * float(sizes_all[sizes_all.config == config].n_pairs.mean())
            tq.rows.append(dict(table=tq.name, row=f"pilot {pilot}: pilot / budget", column=config, value=g.pilot_pairs.iloc[0] / budget_pairs))
            for proc, label in (("guided_draw", "guided draw"), ("uniform_draw_same_cost", "uniform draw, same total cost"), ("uniform_draw", "uniform draw"),
                                ("simple_mean_same_cost", "simple mean of pairs, same total cost"),
                                ("regression_same_cost", "regression on pairs, same total cost"),
                                ("instance_sample_same_cost", "instance sample, same total cost")):
                if not (g.procedure == proc).any():
                    continue
                tq.rows.append(dict(table=tq.name, row=f"pilot {pilot}: {label}", column=config,
                                    value=rms_then_mean(g[g.procedure == proc], "rmse_pp").iloc[0]))
        out.append(tq.write())
        without_detector = ["uniform_draw_same_cost", "simple_mean_same_cost", "regression_same_cost", "instance_sample_same_cost"]
        if set(without_detector) <= set(pd.read_csv(pilot_file).procedure.unique()):
            allp = pd.read_csv(pilot_file)
            ta = Table("text_pilot_alternatives")
            for budget, pilots in ((0.05, {"llm_half": 1000}), (0.20, {})):
                x = allp[np.isclose(allp.budget, budget)]
                agg = pd.DataFrame({p: x[x.procedure == p].groupby(["config", "pilot", "split"]).rmse_pp
                                    .apply(lambda v: float(np.sqrt(np.mean(np.square(v))))).groupby(["config", "pilot"]).mean()
                                    for p in ["guided_draw"] + without_detector})
                for pilot in (200, 1000):
                    chosen = agg[[pilots.get(cf, pilot) == pl if pilot == 200 else pl == pilot for cf, pl in agg.index]]
                    tag = f"{budget:.0%}, pilot of {pilot} instances" + (" (200 per fold in the LLM)" if pilot == 200 and budget == 0.05 else "")
                    for row, below in ((f"{tag}: guided draw below the uniform draw with the same total cost",
                                        chosen.guided_draw < chosen.uniform_draw_same_cost),
                                       (f"{tag}: guided draw below every procedure without a detector with the same total cost",
                                        chosen.guided_draw < chosen[without_detector].min(axis=1))):
                        ta.rows.append(dict(table=ta.name, row=row, column="count", value=float(below.sum())))
                        ta.rows += [dict(table=ta.name, row=row, column=cf, value=float(v)) for (cf, _), v in below.items()]
                    ta.rows.append(dict(table=ta.name, row=f"{tag}: configurations", column="count", value=float(len(chosen))))
            sim_file = OUTPUTS / "pilot_size_simulated.csv.gz"
            if sim_file.exists():
                sim = pd.read_csv(sim_file)
                for proc in ("simple_mean_same_cost", "regression_same_cost", "instance_sample_same_cost"):
                    y = sim[sim.procedure == proc]
                    ratio = rms_then_mean(y, "rmse_pp_simulated") / rms_then_mean(y, "rmse_pp_formula")
                    ta.rows.append(dict(table=ta.name, row=f"{proc}: largest difference between the simulated RMSE and the formula (%)",
                                        column="max", value=float(100 * (ratio - 1).abs().max())))
            out.append(ta.write())

    c10n = OUTPUTS / "cifar10n" / "summary_by_model.csv"
    if c10n.exists():
        sm = pd.read_csv(c10n).set_index("model")
        pn = pd.read_csv(OUTPUTS / "cifar10n" / "panel.csv")
        sr = pd.read_csv(OUTPUTS / "cifar10n" / "selective_minus_random.csv")
        ef = pd.read_csv(OUTPUTS / "cifar10n" / "errors_in_favor_observed_minus_reference.csv")
        nets = ["resnet18_epoch12", "resnet18_epoch50", "resnet18_gce", "cnn4"]
        tc = Table("section53_cifar10n")

        def mm(row, values):
            tc.rows.append(dict(table=tc.name, row=row, column="min", value=float(np.min(values))))
            tc.rows.append(dict(table=tc.name, row=row, column="max", value=float(np.max(values))))
        mm("label errors in the test set (%)", 100 * pn.groupby("split").label_error_rate.first())
        mm("accuracy of the networks trained from scratch (%)", sm.loc[nets, "accuracy_reference"])
        tc.add("accuracy against the reference (%)", sm.loc[["clip_logistic", "clip_knn"], "accuracy_reference"])
        mm("selective review minus random review (points)", sr.difference)
        tc.rows.append(dict(table=tc.name, row="combinations with the interval above zero", column="count", value=float((sr.low > 0).sum())))
        mm("deviation after 5% of selective review", sm.deviation_selective_5)
        for k in ("deviation_selective_20", "deviation_selective_20_low", "deviation_selective_20_high"):
            tc.rows.append(dict(table=tc.name, row=k, column="resnet18_epoch50", value=float(sm.loc["resnet18_epoch50", k])))
        tc.rows.append(dict(table=tc.name, row="networks with positive deviation after 20%", column="count", value=float((sm.loc[nets, "deviation_selective_20"] > 0).sum())))
        mm("RMSE of the guided draw at 5%", sm.rmse_guided_draw_5)
        mm("RMSE of the uniform draw at 5%", sm.rmse_uniform_draw_5)
        mm("RMSE of selective review at 5%", sm.rmse_selective_review_resnet18_5)
        mm("RMSE of the posterior without review", sm.rmse_posterior_without_review)
        tc.rows.append(dict(table=tc.name, row="models in which the image sample errs less than the uniform draw", column="count",
                            value=float((sm.rmse_image_sample_5 < sm.rmse_uniform_draw_5).sum())))
        tc.rows.append(dict(table=tc.name, row="sum of the error probabilities", column="mean", value=float(sm.expected_errors.iloc[0])))
        tc.rows.append(dict(table=tc.name, row="label errors", column="mean", value=float(sm.label_errors.iloc[0])))
        mm("predicted / observed variance factor - 1", sm.predicted_factor / sm.observed_factor - 1)
        e0 = ef[(ef.order == "self_confidence_resnet18") & (ef.budget == 0)].iloc[0]
        for k in ("difference", "low", "high"):
            tc.rows.append(dict(table=tc.name, row=f"errors in favor, network on observed minus on reference, {k}", column="count", value=float(e0[k])))
        out.append(tc.write())

    c10 = OUTPUTS / "public_test_sets" / "cifar10_summary.csv"
    if c10.exists():
        cs = pd.read_csv(c10).set_index("consensus")
        cp = pd.read_csv(OUTPUTS / "public_test_sets" / "cifar10_procedures_mean.csv").iloc[0]
        tf = Table("section53_cifar10")
        for col in cs.columns:
            tf.add(col, cs[col])
        for col in ("selective_review", "uniform_draw", "draw_guided_by_public_score", "expected_label_errors_in_sample"):
            tf.rows.append(dict(table=tf.name, row=col, column="plurality", value=float(cp[col])))
        out.append(tf.write())

    inet = OUTPUTS / "public_test_sets" / "imagenet_summary.csv"
    if inet.exists():
        isu = pd.read_csv(inet).set_index("reference")
        ti = Table("section53_imagenet")
        for col in isu.columns:
            ti.add(col, isu[col])
        ti.add("review raises the measured accuracy (points)", isu.deviation_after - isu.deviation_before)
        grp = pd.read_csv(OUTPUTS / "public_test_sets" / "imagenet_missed_errors_by_real.csv").set_index("group")
        for col in grp.columns:
            ti.add(f"missed ReImageNet errors: {col}", grp[col])
        ti.rows.append(dict(table=ti.name, row="images with a single class in both references on which the references disagree", column="images",
                            value=float(isu.loc["single class in both, ReImageNet", "images"] - isu.loc["agreement images", "images"])))
        ti.rows.append(dict(table=ti.name, row="images rated by ReaL", column="ReaL",
                            value=float(pd.read_csv(OUTPUTS / "public_test_sets" / "imagenet_real_raters.csv").images_rated_by_real.iloc[0])))
        out.append(ti.write())
        pr = pd.read_csv(OUTPUTS / "public_test_sets" / "imagenet_procedures.csv")
        tp = Table("tableD17_imagenet_procedures")
        for proc, g in pr.groupby("procedure"):
            tp.add(proc, g.groupby("reference").rmse.mean())
            tp.add(f"{proc}, mean error", g.groupby("reference").mean_error.mean())
        tp.add("review of the candidates", isu.loc[["ReImageNet", "agreement images"], "error_candidates_review"])
        out.append(tp.write())

    reads = OUTPUTS / "detector_reads" / "review.csv.gz"
    if reads.exists():
        rv = pd.read_csv(reads)
        text_models = ["M1", "M2", "M3", "M4", "M5", "M6", "M8"]
        dets = ["reads_text", "reads_same_annotator", "reads_other_annotator"]
        td = Table("section51_detector_reads")
        dev_text = rv[rv.model.isin(text_models)].groupby(["detector", "budget", "split", "repetition"]).deviation.mean().groupby(["detector", "budget"]).mean() * 100
        dev_clf = rv[rv.model == "classifier_reading_annotator_labels"].groupby(["detector", "budget"]).deviation.mean() * 100
        for b in (0.01, 0.02, 0.05, 0.10, 0.20):
            td.add(f"text-only models, deviation after {b:.0%}", {d: dev_text.loc[(d, b)] for d in dets})
            td.add(f"classifier reading the labels, deviation after {b:.0%}", {d: dev_clf.loc[(d, b)] for d in dets})
        fixed = rv[rv.model == "M3"].groupby(["detector", "budget"]).errors_fixed.mean()
        td.rows.append(dict(table=td.name, row="errors fixed at 5%, reads_text minus reads_same_annotator", column="count",
                            value=float(fixed.loc[("reads_text", .05)] - fixed.loc[("reads_same_annotator", .05)])))
        one = pd.read_csv(OUTPUTS / "detector_reads" / "errors_fixed_by_one_detector.csv")
        one = one[one.model.isin(text_models)].groupby(["group", "model"])[["errors", "fraction_against"]].mean()
        for group, g in one.groupby(level=0):
            td.rows += [dict(table=td.name, row=f"{group}: errors", column="count", value=float(g.errors.mean())),
                        dict(table=td.name, row=f"{group}: fraction against the text-only models", column="min", value=float(g.fraction_against.min())),
                        dict(table=td.name, row=f"{group}: fraction against the text-only models", column="max", value=float(g.fraction_against.max()))]
        r5 = rv[(rv.budget == .05) & rv.model.isin(text_models)].groupby(["detector", "split"])[["errors_against", "remaining_errors", "metric_pairs"]].mean().groupby("detector").mean()
        for d in ("reads_text", "reads_same_annotator"):
            for col in ("errors_against", "remaining_errors", "metric_pairs"):
                td.rows.append(dict(table=td.name, row=f"after 5%, {col}", column=d, value=float(r5.loc[d, col])))
            td.rows.append(dict(table=td.name, row="after 5%, fraction of remaining errors against", column=d, value=float(r5.loc[d, "errors_against"] / r5.loc[d, "remaining_errors"])))
        sp = pd.read_csv(OUTPUTS / "detector_reads" / "coupling_spearman.csv")
        sp = sp[sp.models == "M1-M8"]
        td.rows += [dict(table=td.name, row="Spearman correlation within each detector", column="min", value=float(sp.spearman.min())),
                    dict(table=td.name, row="Spearman correlation within each detector", column="max", value=float(sp.spearman.max()))]
        auc = rv[rv.model.isin(text_models) & rv.auc_error.notna()].groupby(["detector", "budget"]).auc_error.mean()
        td.rows.append(dict(table=td.name, row="macro-AUC error at 5%, reads_same_annotator minus reads_text", column="value",
                            value=float(100 * (auc.loc[("reads_same_annotator", .05)] - auc.loc[("reads_text", .05)]))))
        out.append(td.write())

    zone_file = OUTPUTS / "reversal_zone" / "zone.csv"
    if zone_file.exists():
        zn = pd.read_csv(zone_file).set_index("dataset")
        tz = Table("tableC4_reversal_zone")
        for col in ("instances", "repetitions", "auc_in_zone", "ci_low", "ci_high", "auc_min_over_repetitions", "auc_max_over_repetitions", "label_errors_in_zone"):
            tz.add(col, zn[col])
        tz.add("share of label errors in the zone (%)", zn.share_of_label_errors, 100)
        out.append(tz.write())
        ra = pd.read_csv(OUTPUTS / "reversal_zone" / "ratio_per_annotator_summary.csv").set_index("dataset")
        tr = Table("tableC2_ratio_per_annotator")
        for col in ("annotators", "identifiable", "median", "q10", "q90", "below_one", "interval_below_one", "interval_above_one", "max_items_per_annotator"):
            tr.add(col, ra[col])
        ok = ra[ra.identifiable > 0]
        for col in ("below_one", "interval_below_one", "interval_above_one"):
            tr.add(f"{col} (%)", ok[col] / ok.identifiable, 100)
        out.append(tr.write())
        oa = pd.read_csv(OUTPUTS / "reversal_zone" / "other_annotator.csv")
        to = Table("tableD10_other_annotator")
        for _, r in oa.iterrows():
            for col in ("estimate", "ci_low", "ci_high"):
                to.rows.append(dict(table=to.name, row=f"{r.quantity}: {col}", column=r.dataset, value=float(r[col])))
        out.append(to.write())

    coverage_file = OUTPUTS / "coverage.csv"
    if coverage_file.exists():
        cov = pd.read_csv(coverage_file)
        cov = cov[(cov.procedure != "instance_sample") | (cov["quantile"] == "t")]
        th = Table("tableD9_half_width")
        for proc in ("uniform_draw", "instance_sample", "uniform_draw_posterior", "guided_draw"):
            x = cov[(cov.procedure == proc) & np.isclose(cov.budget, 0.05)]
            th.add(proc, mean_by_config(x, "half_width_pp"))
        out.append(th.write())
        tv = Table("tableD11_coverage")
        for proc in ("uniform_draw", "instance_sample", "uniform_draw_posterior", "guided_draw"):
            for b in (0.01, 0.02, 0.05, 0.10, 0.20):
                m = mean_by_config(cov[(cov.procedure == proc) & np.isclose(cov.budget, b)], "coverage") * 100
                tv.rows.append(dict(table=tv.name, row=f"{proc}, {b:.0%}", column="min", value=m.min()))
                tv.rows.append(dict(table=tv.name, row=f"{proc}, {b:.0%}", column="max", value=m.max()))
        five = cov[cov.budget >= 0.05 - 1e-9]
        m = five.groupby(["config", "procedure", "budget"]).coverage.mean() * 100
        tv.rows.append(dict(table=tv.name, row="5% or more, all procedures", column="min", value=m.min()))
        tv.rows.append(dict(table=tv.name, row="5% or more, all procedures", column="max", value=m.max()))
        c5 = cov[np.isclose(cov.budget, 0.05)]
        tv.rows.append(dict(table=tv.name, row="5%, minimum over models and splits, instance sample", column="mhs_all",
                            value=100 * c5[(c5.procedure == "instance_sample") & (c5.config == "mhs_all")].coverage.min()))
        tv.rows.append(dict(table=tv.name, row="5%, minimum over models and splits, uniform draw", column="min",
                            value=100 * c5[c5.procedure == "uniform_draw"].coverage.min()))
        g12 = cov[(cov.procedure == "guided_draw") & (cov.config == "mhs_all") & cov.budget.isin([0.01, 0.02])]
        per_split = g12.groupby(["budget", "split"]).coverage.mean() * 100
        tv.rows.append(dict(table=tv.name, row="guided draw, 1% and 2%, MHS all, per split", column="min", value=per_split.min()))
        tv.rows.append(dict(table=tv.name, row="guided draw, 1% and 2%, MHS all, per split", column="max", value=per_split.max()))
        out.append(tv.write())
        dif = pd.read_csv(OUTPUTS / "coverage_differences.csv")
        dif = dif[(dif.procedure != "instance_sample") | (dif["quantile"] == "t")]
        td = Table("appendixD_coverage_differences")
        d5 = dif[np.isclose(dif.budget, 0.05)].groupby(["config", "procedure"]).agg(cov=("coverage", "mean"), wrong=("excludes_zero_wrong_sign", "mean")) * 100
        out_ge = d5.drop("goemotions_half", level=0)
        for label, frame in (("outside GoEmotions", out_ge), ("GoEmotions", d5.loc[["goemotions_half"]])):
            td.rows.append(dict(table=td.name, row=f"coverage at 5%, {label}", column="min", value=frame["cov"].min()))
            td.rows.append(dict(table=td.name, row=f"coverage at 5%, {label}", column="max", value=frame["cov"].max()))
        td.rows.append(dict(table=td.name, row="excludes zero with the wrong sign at 5%", column="max", value=d5.wrong.max()))
        td.rows.append(dict(table=td.name, row="excludes zero with the wrong sign at 5%: the largest is the uniform draw in GoEmotions",
                            column="flag", value=float(d5.wrong.idxmax() == ("goemotions_half", "uniform_draw"))))
        big = dif[dif.budget >= 0.1 - 1e-9].groupby(["config", "procedure", "budget"]).coverage.mean() * 100
        rest = big.drop("goemotions_half", level=0)
        rest = rest[~((rest.index.get_level_values(1) == "guided_draw") & rest.index.get_level_values(0).str.startswith("coco"))]
        td.rows.append(dict(table=td.name, row="coverage at 10% and 20%, outside GoEmotions and the guided draw of COCO", column="min", value=rest.min()))
        td.rows.append(dict(table=td.name, row="coverage at 10% and 20%, outside GoEmotions and the guided draw of COCO", column="max", value=rest.max()))
        for (c, b), v in big.xs("guided_draw", level=1).items():
            if c.startswith("coco"):
                td.rows.append(dict(table=td.name, row=f"guided draw, {b:.0%}", column=c, value=v))
        g20 = big.loc["goemotions_half"].xs(0.2, level=1)
        td.rows.append(dict(table=td.name, row="GoEmotions, 20%", column="min", value=g20.min()))
        td.rows.append(dict(table=td.name, row="GoEmotions, 20%", column="max", value=g20.max()))
        out.append(td.write())
        r20 = pd.read_csv(OUTPUTS / "coverage_rule20.csv")
        r20 = r20[(r20.procedure != "instance_sample") | (r20["quantile"] == "t")]
        tr = Table("appendixD_rule_of_20_errors")
        u1 = r20[(r20.procedure == "uniform_draw") & np.isclose(r20.budget, 0.01)]
        tr.add("fraction discarded at 1%, uniform draw", mean_by_config(u1, "fraction_discarded"))
        kept = r20[r20.procedure.isin(["uniform_draw", "uniform_draw_posterior"]) & np.isclose(r20.budget, 0.01)]
        kc = kept.groupby(["config", "procedure"]).coverage_kept.mean() * 100
        tr.rows.append(dict(table=tr.name, row="coverage of the repetitions kept at 1%", column="min", value=kc.min()))
        tr.rows.append(dict(table=tr.name, row="coverage of the repetitions kept at 1%", column="max", value=kc.max()))
        out.append(tr.write())
        pr = pd.read_csv(OUTPUTS / "coverage_paired.csv")
        tq = Table("appendixD_paired_squared_error")
        p5 = pr[np.isclose(pr.budget, 0.05)]
        tq.add("model and split combinations with the interval entirely in favor of the guided draw",
               p5.assign(v=p5.ci_high < 0).groupby("config").v.mean())
        out.append(tq.write())

    binary_file = OUTPUTS / "binary" / "summary.csv"
    if binary_file.exists():
        bs = pd.read_csv(binary_file).set_index("config")
        six = bs.loc[[c for c in bs.index if "unsure" not in c]]
        tb = Table("tableD20_binary")
        for row, col in (("test comments", "test_comments"), ("label errors (%)", "label_error_rate"),
                         ("prevalence, observed (%)", "prevalence_observed"), ("prevalence, reference (%)", "prevalence_reference"),
                         ("deviation, no review", "deviation_self_confidence_0%"), ("deviation, 5%", "deviation_self_confidence_5%"),
                         ("deviation, 20%", "deviation_self_confidence_20%"), ("RMSE with 5%, selective review", "rmse_self_confidence_5%"),
                         ("RMSE with 5%, uniform draw", "rmse_uniform_draw_5%"),
                         ("budgets in which the uniform draw has a smaller RMSE", "budgets_uniform_smaller")):
            tb.add(row, six[col])
        out.append(tb.write())
        bc = pd.read_csv(OUTPUTS / "binary" / "budget_comparison.csv")
        bc = bc[~bc.config.str.contains("unsure")]
        tg = Table("tableD22_binary_budgets")
        for b in (0.01, 0.02, 0.05, 0.10, 0.20):
            x = bc[np.isclose(bc.budget, b)].set_index("config")
            tg.add(f"{b:.0%}: selective review", x.selective)
            tg.add(f"{b:.0%}: uniform draw", x.uniform)
        out.append(tg.write())
        ta = Table("appendixD_binary")
        for row, col in (("comments", "comments"), ("training comments", "training_comments"), ("pilot comments", "pilot_comments"),
                         ("reviews with 5%", "reviews_5"),
                         ("first 1%, label errors corrected against the models", "first_1_corrected_against"),
                         ("first 1%, label errors corrected in favor of the models", "first_1_corrected_in_favor"),
                         ("per-label threshold, deviation after 5%", "per_label_deviation_5%"),
                         ("panel mean accuracy against the reference (%)", "panel_accuracy_mean"),
                         ("accuracy of the classifier that never predicts a positive (%)", "never_positive_accuracy"),
                         ("panel mean sensitivity", "sensitivity_mean"), ("RMSE with 5%, guided draw", "rmse_guided_draw_5%"),
                         ("coverage of the uniform draw with 5% (%)", "coverage_uniform_draw_5%"),
                         ("label errors in the sample of the uniform draw with 5%", "errors_found_uniform_5%"),
                         ("coverage of the uniform draw with 1% (%)", "coverage_uniform_draw_1%")):
            ta.add(row, six[col])
        counts = {"deviation rises with 5%": (six["deviation_self_confidence_5%"] > six["deviation_self_confidence_0%"]).sum(),
                  "deviation positive after 5%": (six["deviation_self_confidence_5%"] > 0).sum(),
                  "deviation positive after 20%": (six["deviation_self_confidence_20%"] > 0).sum(),
                  "RMSE with the threshold 0.5 decreases with 5%": (six["rmse_self_confidence_5%"] < six["rmse_self_confidence_0%"]).sum(),
                  "per-label threshold, deviation positive after 5%": (six["per_label_deviation_5%"] > 0).sum(),
                  "per-label threshold, RMSE increases with 5%": (six["per_label_rmse_5%"] > six["per_label_rmse_0%"]).sum()}
        for row, v in counts.items():
            ta.rows.append(dict(table=ta.name, row=f"{row} (configurations)", column="count", value=float(v)))
        for corpus in ("mhs", "wiki"):
            ta.rows.append(dict(table=ta.name, row="budgets in which the uniform draw has a smaller RMSE, three references", column=corpus,
                                value=float(six[six.index.str.startswith(corpus)].budgets_uniform_smaller.sum())))
        unsure = bs.loc["mhs_hatespeech_unsure_half"]
        for row, col in (("unsure as positive, deviation, no review", "deviation_self_confidence_0%"),
                         ("unsure as positive, deviation, 5%", "deviation_self_confidence_5%")):
            ta.rows.append(dict(table=ta.name, row=row, column="mhs_hatespeech_unsure_half", value=float(unsure[col])))
        out.append(ta.write())

    independent_dir = OUTPUTS / "independent_models"
    if (independent_dir / "review.csv.gz").exists():
        rv = pd.read_csv(independent_dir / "review.csv.gz")
        md = pd.read_csv(independent_dir / "models.csv")
        iv = pd.read_csv(independent_dir / "intervals.csv")
        dc = pd.read_csv(independent_dir / "decision.csv").set_index("config")
        groups = {"goemotions_half": ("panel", "qwen", "llama"), "coco_captions": ("panel", "clip_zs"), "coco_instances": ("panel", "clip_zs")}

        def members(config, group):
            return sorted(c[len("deviation_"):] for c in rv.columns if c.startswith("deviation_M")
                          and rv.loc[rv.config == config, c].notna().any()) if group == "panel" else [group]

        def review_mean(config, group, column, detector="self_confidence", budget=0.05, part="A"):
            x = rv[(rv.config == config) & (rv.part == part) & (rv.detector == detector) & np.isclose(rv.budget, budget)]
            return float(x[[f"{column}_{m}" for m in members(config, group)]].mean(axis=1).mean())

        def model_mean(config, group, column):
            return float(md[(md.config == config) & md.model.isin(members(config, group))][column].mean())

        tt = Table("tableD21_independent")
        ta = Table("appendixD_independent")
        for config, names in groups.items():
            for group in names:
                tt.rows += [dict(table=tt.name, row=f"{group}: {row}", column=config, value=v) for row, v in (
                    ("sensitivity", model_mean(config, group, "sensitivity")),
                    ("deviation, no review", 100 * review_mean(config, group, "deviation", budget=0.0)),
                    ("deviation, 5%", 100 * review_mean(config, group, "deviation")),
                    ("interval with 5%, low", float(iv[(iv.config == config) & (iv.models == group) & np.isclose(iv.budget, .05)].low.iloc[0])),
                    ("interval with 5%, high", float(iv[(iv.config == config) & (iv.models == group) & np.isclose(iv.budget, .05)].high.iloc[0])),
                    ("errors that remain in favor", review_mean(config, group, "errors_in_favor")),
                    ("errors that remain against", review_mean(config, group, "errors_against")))]
                ta.rows += [dict(table=ta.name, row=f"{group}: {row}", column=config, value=v) for row, v in (
                    ("predicted positives (%)", 100 * model_mean(config, group, "predicted_positive_fraction")),
                    ("precision", model_mean(config, group, "precision")),
                    ("F1 micro deviation, no review", 100 * review_mean(config, group, "f1_micro", budget=0.0)),
                    ("F1 micro deviation, 5%", 100 * review_mean(config, group, "f1_micro")))]
                for detector in ("confident_learning_per_class", "self_confidence_other_representation", "mean_rank"):
                    ta.rows.append(dict(table=ta.name, row=f"{group}: deviation with 5%, {detector}", column=config,
                                        value=100 * review_mean(config, group, "deviation", detector=detector, part="B")))
            sc5 = rv[(rv.config == config) & (rv.part == "A") & (rv.detector == "self_confidence") & np.isclose(rv.budget, .05)]
            ta.rows += [dict(table=ta.name, row="test items per split", column=config, value=float(md[md.config == config].groupby("split").n_items.first().mean())),
                        dict(table=ta.name, row="reviews with 5%", column=config, value=float(sc5.n_reviewed.mean())),
                        dict(table=ta.name, row="label errors that remain after 5%", column=config, value=float((sc5.label_errors - sc5.errors_fixed).mean())),
                        dict(table=ta.name, row="reference prevalence (%)", column=config, value=100 * float(md[md.config == config].groupby("split").reference_prevalence.first().mean()))]
            for detector, part in (("self_confidence", "A"), ("confident_learning_per_class", "B"), ("self_confidence_other_representation", "B"), ("mean_rank", "B")):
                x = rv[(rv.config == config) & (rv.part == part) & (rv.detector == detector) & np.isclose(rv.budget, .05)]
                ta.rows.append(dict(table=ta.name, row=f"label errors corrected with 5%, {detector}", column=config, value=float(x.errors_fixed.mean())))
            for col in ("deviation_before", "deviation_after", "after_low", "after_high", "abs_difference", "abs_difference_low", "abs_difference_high"):
                ta.rows.append(dict(table=ta.name, row=f"independent models: {col}", column=config, value=float(dc.loc[config, col])))
        sc5 = rv[(rv.config == "goemotions_half") & (rv.part == "A") & (rv.detector == "self_confidence") & np.isclose(rv.budget, .05)]
        uniform = 100 * np.sqrt((1 - .05) / .05 * sc5.label_errors) / sc5.n_pairs
        ta.rows += [dict(table=ta.name, row="language models: largest absolute deviation after 5% in a split", column="goemotions_half",
                         value=100 * float(sc5[["deviation_qwen", "deviation_llama"]].abs().max().max())),
                    dict(table=ta.name, row="uniform draw of 5% of these pairs: RMSE by split", column="min", value=float(uniform.min())),
                    dict(table=ta.name, row="uniform draw of 5% of these pairs: RMSE by split", column="max", value=float(uniform.max()))]
        for split, s, u in zip(sc5.split, sc5.itertuples(), uniform):
            ta.rows += [dict(table=ta.name, row=f"qwen: deviation with 5%, split {split}", column="goemotions_half", value=100 * float(s.deviation_qwen)),
                        dict(table=ta.name, row=f"llama: deviation with 5%, split {split}", column="goemotions_half", value=100 * float(s.deviation_llama)),
                        dict(table=ta.name, row=f"uniform draw of 5% of these pairs: RMSE, split {split}", column="goemotions_half", value=float(u))]
        out.append(tt.write())
        out.append(ta.write())

    if rx is not None:
        mc = pd.read_csv(OUTPUTS / "reanalyses_monte_carlo.csv.gz")
        info = pd.read_csv(OUTPUTS / "reanalyses_info.csv")
        budgets = (0.01, 0.02, 0.05, 0.10, 0.20)
        R, G, N = "regression_observed", "guided_draw_guard_lt1", "stratified_neyman"

        def simulated(procedure, budget=0.05):
            return rms_then_mean(mc[(mc.procedure == procedure) & np.isclose(mc.budget, budget)], "rmse_mc_pp")

        def coverage(procedure, budget=0.05):
            return 100 * mean_by_config(mc[(mc.procedure == procedure) & np.isclose(mc.budget, budget)], "coverage")

        def kept_name(b1, b2):
            return f"kept_{b1:g}+{b2:g}"

        def kept_label(b1, b2):
            return f"{100 * (b1 + b2):g}% ({100 * b1:g}% and {100 * b2:g}%)"

        def over(fn, procedure, chosen=budgets):
            return pd.concat([fn(procedure, b) for b in chosen])

        def min_max(table, row, values):
            table.rows += [dict(table=table.name, row=row, column=k, value=float(v)) for k, v in (("min", values.min()), ("max", values.max()))]

        def count(table, row, value):
            table.rows.append(dict(table=table.name, row=row, column="count", value=float(value)))

        tr = Table("tableD23_reanalyses")
        for row, procedure in (("uniform draw, residuals averaged over the sample", "difference_sample_mean"),
                               ("uniform draw, simple mean", "simple_mean"), ("uniform draw, regression", R),
                               ("uniform draw, regression with the posterior", "regression_posterior"), ("Neyman stratification", N),
                               ("guided draw", "guided_draw"), ("guided draw with the guard", G)):
            tr.add(f"RMSE, {row}", reanalysis(procedure))
        for row, procedure in (("uniform draw, regression", R), ("Neyman stratification", N), ("guided draw with the guard", G)):
            tr.add(f"coverage (%), {row}", coverage(procedure))
        out.append(tr.write())

        kept_order = ((0.01, 0.01), (0.02, 0.03), (0.01, 0.04), (0.05, 0.05), (0.02, 0.08), (0.10, 0.10), (0.05, 0.15))
        tk = Table("tableD24_kept")
        for b1, b2 in kept_order:
            tk.add(f"RMSE, {kept_label(b1, b2)}", rms_then_mean(rx[rx.procedure == kept_name(b1, b2)], "rmse_pp"))
        for b1, b2 in kept_order:
            tk.add(f"coverage (%), {kept_label(b1, b2)}", 100 * mean_by_config(mc[mc.procedure == kept_name(b1, b2)], "coverage"))
        out.append(tk.write())

        tq = Table("text_reanalyses")
        uniform = {b: reanalysis("uniform_draw", b) for b in budgets}
        simple = {b: reanalysis("simple_mean", b) for b in budgets}
        regression = {b: reanalysis(R, b) for b in budgets}
        count(tq, "regression: combinations with design error not above the uniform draw and the simple mean",
              sum((regression[b] <= np.minimum(uniform[b], simple[b]) + 1e-12).sum() for b in budgets))
        count(tq, "regression: combinations with simulated RMSE below the uniform draw and the simple mean",
              sum((simulated(R, b) < np.minimum(simulated("uniform_draw", b), simulated("simple_mean", b))).sum() for b in budgets))
        min_max(tq, "regression: simulated RMSE / design error, five budgets", pd.concat([simulated(R, b) / regression[b] for b in budgets]))
        tq.add("5%: uniform draw / regression", uniform[0.05] / regression[0.05])
        tq.add("5%: simple mean / regression", simple[0.05] / regression[0.05])
        tq.add("5%: selective review / regression", reanalysis("selective_review") / regression[0.05])
        min_max(tq, "regression: coverage (%), 5% or more", over(coverage, R, (0.05, 0.10, 0.20)))
        for b in (0.01, 0.02):
            tq.add(f"regression: coverage (%), {b:.0%}", coverage(R, b))
        count(tq, "regression with the posterior: configurations with a smaller error than with the observed label",
              (reanalysis("regression_posterior") < regression[0.05]).sum())
        guarded = info.groupby("config").guarded_labels_lt1
        tq.add("guard: labels guarded, total over the splits", guarded.sum())
        tq.add("guard: splits with a guarded label", info.assign(g=info.guarded_labels_lt1 > 0).groupby("config").g.sum())
        for split in (1, 2, 3):
            s = info[info.split == split].set_index("config").guarded_labels_lt1
            tq.add(f"guard: labels guarded, split {split}", s)
        guided, guard = {b: reanalysis("guided_draw", b) for b in budgets}, {b: reanalysis(G, b) for b in budgets}
        tq.add("guard, 5%: uniform draw / guided draw with the guard", uniform[0.05] / guard[0.05])
        min_max(tq, "guard: uniform draw / guided draw with the guard, five budgets", pd.concat([uniform[b] / guard[b] for b in budgets]))
        min_max(tq, "guard: coverage (%), 5% or more", over(coverage, G, (0.05, 0.10, 0.20)))
        min_max(tq, "guard: coverage (%), five budgets", over(coverage, G))
        tq.add("guard, 5%: change of the error of the guided draw (%)", 100 * (guard[0.05] / guided[0.05] - 1))
        lt5 = reanalysis("guided_draw_guard_lt5")
        tq.add("guard on fewer than 5 positives, 5%: RMSE", lt5)
        count(tq, "guard on fewer than 5 positives, 5%: configurations below the uniform draw", (lt5 < uniform[0.05]).sum())
        tq.add("Neyman, 5%: simulated RMSE / exact error", simulated(N) / reanalysis(N))
        min_max(tq, "Neyman: coverage (%), 5% or more", over(coverage, N, (0.05, 0.10, 0.20)))
        tq.add("Neyman: coverage (%), 1%", coverage(N, 0.01))
        kept_risk = {(b1, b2): rms_then_mean(rx[rx.procedure == kept_name(b1, b2)], "rmse_pp") for b1, b2 in kept_order}
        kept_coverage = {(b1, b2): 100 * mean_by_config(mc[mc.procedure == kept_name(b1, b2)], "coverage") for b1, b2 in kept_order}
        min_max(tq, "corrections kept: coverage (%), all divisions", pd.concat(kept_coverage.values()))
        count(tq, "corrections kept: combinations of configuration and division", sum(len(v) for v in kept_coverage.values()))
        tq.add("corrections kept, 5% (2% and 3%) / selective review, 5%", kept_risk[(0.02, 0.03)] / reanalysis("selective_review"))
        tq.add("corrections kept, 5% (2% and 3%) / uniform draw, 5%", kept_risk[(0.02, 0.03)] / uniform[0.05])
        for (b1, b2), b in (((0.02, 0.03), 0.05), ((0.05, 0.05), 0.10)):
            count(tq, f"corrections kept, {kept_label(b1, b2)}: configurations below selective review alone",
                  (kept_risk[(b1, b2)] < reanalysis("selective_review", b)).sum())
        for b1, b2 in ((0.01, 0.01), (0.02, 0.03), (0.01, 0.04), (0.05, 0.05), (0.10, 0.10)):
            tq.add(f"corrections kept, {kept_label(b1, b2)}: below the uniform draw of the same budget",
                   (kept_risk[(b1, b2)] < uniform[round(b1 + b2, 2)]).astype(int))
        for b1, b2 in kept_order:
            count(tq, f"corrections kept, {kept_label(b1, b2)}: configurations below the uniform draw of the same budget",
                  (kept_risk[(b1, b2)] < uniform[round(b1 + b2, 2)]).sum())

        size = {b: reanalysis("difference_sample_mean", b) for b in budgets}
        min_max(tq, "difference divided by the sample size: first-order error below the exact error of the one divided by nB (%)",
                pd.concat([100 * (1 - size[b] / uniform[b]) for b in budgets]))
        min_max(tq, "difference divided by the sample size: simulated RMSE below that of the one divided by nB (%)",
                pd.concat([100 * (1 - simulated("difference_sample_mean", b) / simulated("uniform_draw", b)) for b in budgets]))
        count(tq, "regression: combinations with first-order error below the two differences and the simple mean",
              sum((regression[b] < np.minimum(np.minimum(uniform[b], size[b]), simple[b])).sum() for b in budgets))
        four = ("uniform_draw", "difference_sample_mean", "simple_mean", R)
        first_order = {(p, b): reanalysis(p, b) for p in four for b in budgets}
        min_max(tq, "four estimators on the uniform draw: simulated RMSE / first-order error",
                pd.concat([simulated(p, b) / first_order[(p, b)] for p in four for b in budgets]))
        count(tq, "regression: combinations with simulated RMSE below the other three",
              sum((simulated(R, b) < pd.concat([simulated(p, b) for p in four[:3]], axis=1).min(axis=1)).sum() for b in budgets))
        paired_file = OUTPUTS / "reanalyses_paired_differences.csv"
        if paired_file.exists():
            pdiff = pd.read_csv(paired_file)
            count(tq, "regression: combinations with each paired difference more than five standard errors from zero",
                  (pdiff.groupby(["config", "budget"]).z.max() < -5).sum())
        tq.rows.append(dict(table=tq.name, row="regression: smallest sample drawn (pairs)", column="min",
                            value=float(info.filter(like="smallest_sample_").min().min())))
        count(tq, "regression: samples with a constant auxiliary variable", info.constant_auxiliary_samples.sum())
        guard_budget_file = OUTPUTS / "reanalyses_guard_budget.csv"
        if guard_budget_file.exists():
            gb = pd.read_csv(guard_budget_file)
            tq.rows.append(dict(table=tq.name, row="guard: expected number of reviewed pairs equal to Bn in every split and budget",
                                column="flag", value=float((gb.expected_reviews_over_Bn - 1).abs().max() < 1e-9)))
            min_max(tq, "guard: without the recomputation, excess of the expected number of reviewed pairs (%)",
                    100 * (gb.without_recomputation_over_Bn - 1))
        selective_by_budget = {b: 100 * rms_then_mean(review(budget=b), "deviation") for b in budgets}
        count(tq, "regression: combinations with first-order error below selective review", sum(
            (regression[b] < selective_by_budget[b]).sum() for b in budgets))
        count(tq, "uniform draw: combinations with exact error below selective review", sum(
            (rms_then_mean(exact("uniform_draw", b), "rmse_pp") < selective_by_budget[b]).sum() for b in budgets))
        count(tq, "combinations of configuration and budget", sum(len(selective_by_budget[b]) for b in budgets))
        ceiling_file = OUTPUTS / "design_ceiling.csv"
        if ceiling_file.exists():
            dc = pd.read_csv(ceiling_file)
            dc["share"] = 100 * dc[["pairs_at_one", "pairs_at_one_guard"]].max(axis=1) / dc.n_pairs
            low, high = dc[dc.budget < 0.15], dc[np.isclose(dc.budget, 0.20)]
            count(tq, "guided draw, 1% to 10%: pairs with probability one, with or without the guard",
                  low[["pairs_at_one", "pairs_at_one_guard"]].to_numpy().sum())
            tq.add("guided draw, 20%: largest share of the pairs with probability one, with or without the guard (%)",
                   high.groupby("config").share.max())
            tq.rows.append(dict(table=tq.name, row="guided draw, 20%: largest share of the pairs with probability one, with or without the guard (%)",
                                column="max", value=float(high.share.max())))
            count(tq, "guided draw, 20%: configurations with a pair with probability one", (high.groupby("config").share.max() > 0).sum())
        out.append(tq.write())

        if paired_file.exists():
            td26 = Table("tableD26_uniform_draw_estimators")
            names26 = (("difference, sum / nB", "uniform_draw"), ("difference, sum / |s|", "difference_sample_mean"),
                       ("simple mean", "simple_mean"), ("regression", R))
            for b in budgets:
                for label, procedure in names26:
                    td26.add(f"{b:.0%}: {label}, first order", first_order[(procedure, b)])
                    td26.add(f"{b:.0%}: {label}, simulated", simulated(procedure, b))
                smallest = pd.concat({p: simulated(p, b) for _, p in names26[:3]}, axis=1).idxmin(axis=1)
                x = pdiff[np.isclose(pdiff.budget, b)].set_index(["config", "other"])
                td26.add(f"{b:.0%}: regression minus the smallest of the other three",
                         pd.Series({c: x.loc[(c, o), "difference_pp"] for c, o in smallest.items()}))
                td26.add(f"{b:.0%}: standard error of the difference", pd.Series({c: x.loc[(c, o), "se_pp"] for c, o in smallest.items()}))
            out.append(td26.write())

        regime_file, trivial_file = OUTPUTS / "regime.csv", OUTPUTS / "accuracy_vs_trivial.csv"
        tg = Table("appendixD_panel_regime")
        if regime_file.exists():
            rg = pd.read_csv(regime_file).set_index("config")
            for row, col, scale in (("observed positives denied by the reference (%)", "denied_fraction", 100),
                                    ("accuracy of the classifier that never predicts a positive (%)", "never_positive_accuracy", 100),
                                    ("best model minus the classifier that never predicts a positive (points)", "best_minus_never_positive", 100),
                                    ("mean accuracy of the panel (%)", "panel_accuracy_mean", 100),
                                    ("best model is the one trained on the reference", "best_is_reference_model", 1)):
                tg.add(row, rg[col], scale)
        if trivial_file.exists():
            av = pd.read_csv(trivial_file)
            tg.add("per-label threshold: mean accuracy of the panel minus the classifier that never predicts a positive (points)",
                   av[av.rule == "per_label"].set_index("config").difference_pp)
        if tg.rows:
            out.append(tg.write())

    intervals_file = OUTPUTS / "table2_intervals.csv"
    if intervals_file.exists():
        iv2 = pd.read_csv(intervals_file)
        tv = Table("tableD25_intervals")
        for rule, title in ((T05, "threshold 0.5"), ("per_label", "per-label threshold")):
            for row in ("no review", "selective review"):
                x = iv2[(iv2.rule == rule) & (iv2.row == row)].set_index("config")
                tv.add(f"{title}, {row}: deviation", x.deviation_pp)
                tv.add(f"{title}, {row}: interval, low", x.low)
                tv.add(f"{title}, {row}: interval, high", x.high)
        tv.rows.append(dict(table=tv.name, row="intervals that exclude zero, also in each split", column="count",
                            value=float((iv2.excludes_zero & iv2.excludes_zero_in_each_split).sum())))
        if "low_mean_of_splits" in iv2.columns:
            tv.rows.append(dict(table=tv.name, row="mean of the limits of the splits: width / width with independent splits", column="max",
                                value=float(iv2.width_ratio_mean_of_splits.max())))
            tv.rows.append(dict(table=tv.name, row="mean of the limits of the splits: intervals that exclude zero", column="count",
                                value=float(((iv2.low_mean_of_splits > 0) | (iv2.high_mean_of_splits < 0)).sum())))
            x = iv2[(iv2.rule == T05) & (iv2.row == "selective review")].set_index("config")
            tv.add("threshold 0.5, selective review: mean of the limits of the splits, low", x.low_mean_of_splits)
            tv.add("threshold 0.5, selective review: mean of the limits of the splits, high", x.high_mean_of_splits)
        by_split_file = OUTPUTS / "table2_intervals_by_split.csv"
        if by_split_file.exists():
            bs = pd.read_csv(by_split_file)
            tv.rows.append(dict(table=tv.name, row="intervals of each split that exclude zero", column="count",
                                value=float(((bs.low > 0) | (bs.high < 0)).sum())))
            tv.rows.append(dict(table=tv.name, row="intervals of each split", column="count", value=float(len(bs))))
        if "low_joint" in iv2.columns:
            for rule, title in ((T05, "threshold 0.5"), ("per_label", "per-label threshold")):
                for row in ("no review", "selective review"):
                    x = iv2[(iv2.rule == rule) & (iv2.row == row)].set_index("config")
                    tv.add(f"{title}, {row}: joint interval, low", x.low_joint)
                    tv.add(f"{title}, {row}: joint interval, high", x.high_joint)
            several = iv2[iv2.splits > 1]
            for k, v in (("min", several.width_ratio_joint.min()), ("max", several.width_ratio_joint.max())):
                tv.rows.append(dict(table=tv.name, row="joint resampling: width / width with independent splits", column=k, value=float(v)))
            tv.rows.append(dict(table=tv.name, row="joint resampling: intervals that exclude zero", column="count",
                                value=float(iv2.excludes_zero_joint.sum())))
        overlap_file = OUTPUTS / "split_overlap.csv"
        if overlap_file.exists():
            ov = pd.read_csv(overlap_file)
            for k, v in (("min", ov.shared_fraction.min()), ("max", ov.shared_fraction.max())):
                tv.rows.append(dict(table=tv.name, row="test instances shared by two splits of a corpus (%)", column=k, value=float(100 * v)))
        out.append(tv.write())

    terms_file = OUTPUTS / "deviation_terms.csv.gz"
    if terms_file.exists():
        dt = pd.read_csv(terms_file)
        ctl = pd.read_csv(OUTPUTS / "observed_label_control.csv.gz")
        subs = pd.read_csv(OUTPUTS / "panel_subsets.csv")

        def split_mean(frame, value):
            return frame.groupby(["config", "split"])[value].mean().groupby("config").mean()

        def terms(rule, budget):
            return dt[(dt.rule == rule) & np.isclose(dt.budget, budget)]

        def control(rule, budget=0.05):
            return ctl[(ctl.rule == rule) & np.isclose(ctl.budget, budget)]

        rules = ((T05, "threshold 0.5"), ("per_label", "per-label threshold"))
        t27 = Table("tableD27_deviation_terms")
        t27.add("never positive, no review", split_mean(terms(T05, 0.0), "never_positive_pp"))
        t27.add("never positive, 5%", split_mean(terms(T05, 0.05), "never_positive_pp"))
        for rule, title in rules:
            t27.add(f"models, {title}, no review", split_mean(terms(rule, 0.0), "models_pp"))
            t27.add(f"models, {title}, 5%", split_mean(terms(rule, 0.05), "models_pp"))
        out.append(t27.write())

        c5 = control(T05)
        t28 = Table("tableD28_observed_label_control")
        t28.add("observed positives (%)", split_mean(c5, "observed_positives") / split_mean(c5, "n_pairs"), 100)
        for rule, title in rules:
            c = control(rule)
            t28.add(f"deviation, {title}, observed label", split_mean(c, "deviation_control_pp"))
            t28.add(f"deviation, {title}, self-confidence", split_mean(c, "deviation_self_confidence_pp"))
        t28.add("errors corrected, observed label (%)", split_mean(c5, "corrected_control"), 100)
        t28.add("errors corrected, self-confidence (%)", split_mean(c5, "corrected_self_confidence"), 100)
        out.append(t28.write())

        two = ["mhs_all", "llm_half"]
        never5 = split_mean(terms(T05, 0.05), "never_positive_pp")
        models5 = split_mean(terms(T05, 0.05), "models_pp")
        s5 = subs[(subs.rule == T05) & np.isclose(subs.budget, 0.05)].set_index("config")
        sp = subs[(subs.rule == "per_label") & np.isclose(subs.budget, 0.05)].set_index("config")
        tt = Table("text_deviation_terms")
        tt.add("Section 5.1: classifier that never predicts a positive, after the review of 5%", never5)
        tt.add("Appendix D: classifier that never predicts a positive, after the review of 5%", never5[two])
        tt.add("Appendix D: term of the decisions of the models, threshold 0.5, after the review of 5%", models5[two])
        tt.add("Appendix D: review by the observed label, threshold 0.5, 5%", split_mean(c5, "deviation_control_pp")[two])
        tt.add("Appendix D: review in self-confidence order, threshold 0.5, 5%", split_mean(c5, "deviation_self_confidence_pp")[two])
        tt.add("Appendix D, threshold 0.5, 5%: without M3", s5.without_M3)
        tt.add("Appendix D, threshold 0.5, 5%: without M1 to M4", s5.without_M1_to_M4)
        tt.add("Appendix D, threshold 0.5, 5%: equal weight per family", s5.equal_weight_per_family)
        tt.add("Appendix D, threshold 0.5, 5%: only M7", s5.only_M7[two])
        larger = (split_mean(terms("per_label", 0.05), "models_pp").abs() > models5.abs()).sum()
        fewer = (split_mean(c5, "corrected_control") < split_mean(c5, "corrected_self_confidence")).sum()
        positive = min(int((sp[c] > 0).sum()) for c in ("without_M3", "without_M1_to_M4", "equal_weight_per_family", "only_M7"))
        for row, value in (("per-label threshold, after the review of 5%: configurations with a larger term of the models than with the threshold 0.5", larger),
                           ("review by the observed label, 5%: configurations where it corrects fewer label errors than self-confidence", fewer),
                           ("per-label threshold, 5%: configurations with a positive mean deviation, smallest over the three cases and M7", positive)):
            tt.rows.append(dict(table=tt.name, row=row, column="count", value=float(value)))
        out.append(tt.write())

    pd.concat(out).to_csv(TABLES / "all_tables.csv", index=False)


if __name__ == "__main__":
    main()

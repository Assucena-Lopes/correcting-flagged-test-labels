# Correcting only flagged test labels can overstate classifier accuracy

Code and data to reproduce the experiments of the paper *Correcting only flagged test labels can overstate classifier accuracy* (Assucena Lopes, Humberto Brandão, Elaine R. Faria and Ricardo Cerri), submitted to *Data Mining and Knowledge Discovery* in the Journal Track of ECML PKDD 2027. The tag `v2.0-dami-submission` identifies the version that accompanies the submission; it supersedes the earlier tags `v1.0` to `v1.9`. It corresponds to the submitted manuscript of 46 pages, with Tables 1 to 7 in the main text and Tables A1, C2 to C10, D11 to D18 and E19 to E22 in Appendices A to E. Compared with `v1.9`, it adds the grid of review budgets (Appendix C.8, Table C9), the validation-selected models and the review by a single other rater (Appendix C.9, Table C10), the clipped posterior and the minimum spacing of the spline knots (Appendix D.4), and it maps every value to the numbering of this manuscript.

The paper asks two questions. (Q1) How much does selective review of the flagged test labels change the measured accuracy of a fixed model, and its distance to the accuracy against the reference? (Q2) With the same review budget, how precisely does an audit by random sampling estimate that accuracy, and when does it pay off to review a pilot sample of the training set to calibrate the detector that guides the sampling?

## Quick start

Python 3.11 is required.

```bash
git clone https://github.com/Assucena-Lopes/correcting-flagged-test-labels.git
cd correcting-flagged-test-labels
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python scripts/fetch_data.py test_sets
python scripts/check_goemotions.py
```

The last command prints the result that opens the paper: in GoEmotions, at the decision threshold 0.5 and with the same predictions, the mean deviation of the measured accuracy from the reference accuracy goes from -1.40 percentage points without review to +1.74 points after the 5% most suspicious pairs by self-confidence are reviewed.

`./reproduce.sh` regenerates every table and figure of the main text (all the values of Tables 1 to 6 and Figure 1; Table 7 has no computed values) and most appendix tables from the saved predictions, and compares them with the values printed in the manuscript. The comparison reports how many values it checked, how many were reproduced, how many are known differences and how many were not checked because their scripts were not part of the run (the raw-data analyses, the level B analyses and the public test sets of Section 5.3 need the commands of the sections below); it exits with an error if any other difference appears. It took about an hour on an 8-core laptop, most of it in the coverage simulation, in the reanalyses of the audit (Tables D12, D15 and D16) and in the analysis of the models outside the panel (Table 3).

### Names in the code

The code and the table files keep the names of earlier versions of the manuscript. The uniform audit of the manuscript is the `uniform_draw`, the guided audit is the `guided_draw`, the safeguard is the `guard`, a setting is a configuration, and the label mask is `population = mask`. The table files are named after earlier table numbers (for example, `tableD24_kept` holds Table D12); the map below gives the correspondence.

## Three levels of reproduction

| Level | Starts from | What it recomputes | Time |
|---|---|---|---|
| A | saved predictions (`data/test_sets`, `data/pilot_posteriors`) | every number derived from the fixed predictions: deviations, exact errors of the audit designs, coverage of the intervals, pilot size | minutes |
| B | frozen embeddings and labels (`data/embeddings`, `data/raw`, `data/annotations`) | the model panel, the self-confidence scores, the calibrated detector and the pilot subsamples, that is, the files of level A; the validation-selected models, the review by a single other rater and the refits of the calibrated detector of Appendices C.9 and D.4 | about 1 hour |
| C | raw images and texts, local language models | the embeddings and the language-model annotations of level B | several hours |

Level A uses the predictions that produced the reported results. Level B rebuilds them: in the environment where this release was prepared (macOS on Apple silicon, Python 3.11.9 and the pinned versions), the 16 test sets rebuilt by `scripts/build_test_sets.py` are bit-identical to the saved ones. In another environment, floating-point differences of the linear algebra libraries can appear: in an independent rebuild of the first split of MHS, the probabilities differed by at most 2.4e-6 and no decision at the threshold 0.5 changed. Level C is documented, and its verification status is given below.

## Data

### What `scripts/fetch_data.py` downloads

| Argument | Content | Source |
|---|---|---|
| `test_sets` | per configuration and split: observed and reference labels of the test pairs, probabilities of the nine models, self-confidence, posterior of the calibrated detector, training prevalence, seed key | release asset of this repository |
| `pilot_posteriors` | posterior of the calibrated detector refitted on nested subsamples of the pilot (200, 500, 825 and 1000 instances) | release asset of this repository |
| `embeddings` | frozen sentence embeddings of GoEmotions (texts with four or more annotators, and separately those with five) and MHS, and CLIP image embeddings of the 20000 COCO images | release asset of this repository |
| `public_test_sets` | Section 5.3 and Appendices E.2 to E.4: test-set probabilities of the seven CIFAR-10N models per annotator draw, with the calibrated posterior; predictions of the 33 CIFAR-10 models and of the 30 ImageNet models | release asset of this repository |
| `reversal_zone` | per repetition, observed and reference labels, clean posterior, noisy posterior and noise rates of CIFAR-10N, DICES, GoEmotions, MHS and COCO, and self-confidence scores; in this manuscript, only the number of GoEmotions texts with four or more annotators (Section 4) is checked from it | release asset of this repository |
| `binary_test_sets` | Table 6 and Appendix E.1: the same content as `test_sets` for the hate speech item of MHS and the personal attack label of Wikipedia Talk Labels | release asset of this repository |
| `wiki_embeddings` | Appendix E.1: frozen sentence embeddings of the 115864 Wikipedia comments (level B) | release asset of this repository |
| `independent_models` | Table 3 and Appendix C.7: per configuration and split, the inputs of the models and detectors outside the panel that the test sets do not hold: the kDN score of the test pairs, the out-of-fold probabilities and observed labels of the training set (thresholds of confident learning), the probabilities of a logistic regression on `nomic-embed-text` embeddings (GoEmotions), the zero-shot CLIP ViT-L/14 scores of the test images (COCO) and the ids of the GoEmotions test texts | release asset of this repository |
| `pilot_positives` | Tables 4 and D15 and Appendix D.4, safeguard of the guided audit: per configuration and split (per fold in the LLM), the number of reference positives of each label among the instances of the pilot, which the test sets do not hold; rebuilt from the raw labels by `scripts/build_pilot_positives.py` | release asset of this repository |
| `raw` | GoEmotions, Measuring Hate Speech, COCO 2017 annotations, the COCO caption synonym list and DICES | official sources, checked by SHA-256 |
| `raw_public` | Section 5.3: original labels, candidates and out-of-sample probabilities of Northcutt et al. (2021) for CIFAR-10 and ImageNet, CIFAR-10H counts, ReaL labels and ReaL rater answers | official sources, checked by SHA-256 |
| `raw_wiki` | Appendix E.1: comments and annotations of Wikipedia Talk Labels: Personal Attacks (Figshare 4054689) | official source, checked by SHA-256 |
| `reimagenet` | Section 5.3 and Appendix E.4: ReImageNet re-annotation, revision `b276020` of `vrg-prague/ReImageNet` | Hugging Face; requires `hf auth login` with an account that accepted the dataset terms |

Every download is checked against the SHA-256 recorded in `scripts/fetch_data.py`. The raw files delivered by the official sources were byte-identical to those used in the experiments when this release was prepared.

`data/annotations/` holds the language-model annotations of 3000 GoEmotions texts: `goemotions_qwen3_8b.jsonl` (the LLM configuration) and `goemotions_llama31_8b.jsonl`; in Table 3 the labels of both models are evaluated as predictions. Each line has the text id, the 28 binary labels, the logit difference between the tokens 1 and 0 for each emotion and the greedy token. The texts themselves are not included; they come from GoEmotions.

### The six configurations

| Configuration | Observed label | Reference | Test instances | Labels |
|---|---|---|---|---|
| `goemotions_half` | one annotator, drawn per text | half or more of the other annotators | 3861 | 28 |
| `mhs_any` | one annotator, drawn per comment | at least one of the other annotators | 1184 | 29 |
| `mhs_all` | one annotator, drawn per comment | all the other annotators | 1184 | 29 |
| `coco_captions` | categories mentioned in one of five captions | mention in at least one of the other four captions | 4000 | 80 |
| `coco_instances` | categories mentioned in one of five captions | instance annotation | 4000 | 80 |
| `llm_half` | Qwen3-8B, greedy decoding | half or more of the annotators other than one drawn with seed 1 | 3000 | 28 |

GoEmotions uses the 19306 texts with four or more annotators; MHS uses the comments with four to six annotators and the seven target groups plus the subgroups with prevalence of 2% or more; COCO uses 20000 images of `train2017` with five captions, drawn with seed 0. Each configuration has three splits (20% test, 10% validation, 70% training), each with its own draw of the annotator or caption; the validation part is used only by the validation-selected models of Appendix C.9. The LLM configuration has five folds, pooled as split 0. The pilot is a reviewed sample of the training set: min(2000, 20% of the training set) instances, that is, 2000 in GoEmotions and COCO and 829 in MHS, and 500 texts per fold in the LLM configuration.

The panel has nine models: logistic regressions with C = 0.01, 0.1, 1 and 10 (M1 to M4), 25 nearest neighbours (M5), a multilayer perceptron (M6), a logistic regression trained on the reference labels (M7), a logistic regression on 64 principal components (M8) and, in COCO only, a logistic regression on CLIP ViT-L/14 (M9). All models except M7 are trained on the observed labels. The decision threshold is 0.5; the per-label threshold of the sensitivity analysis makes the predicted positives of each label equal to its observed proportion in the training set.

### Binary labels (Table 6 and Appendix E.1)

| Configuration | Observed label | Reference | Test instances |
|---|---|---|---|
| `mhs_hatespeech_half`, `_any`, `_all` | hate speech item of one annotator, drawn per comment ("yes" positive; "no" and "unsure" negative) | half or more, at least one or all of the other annotators | 1184 |
| `mhs_hatespeech_unsure_half` | as above, with "unsure" also positive (sensitivity analysis) | half or more of the other annotators | 1184 |
| `wiki_attack_half`, `_any`, `_all` | personal attack label of one annotator, drawn per comment | half or more, at least one or all of the other annotators | 23173 |

MHS uses the same 5920 comments, annotator draws and sentence embeddings as `mhs_any` and `mhs_all`; Wikipedia uses the 115864 comments of Wulczyn, Thain and Dixon (2017), with a median of 10 annotators, and the same sentence encoder. Each has three splits (20% test, 10% validation, 70% training) and a pilot of min(2000, 20% of the training set) comments; the panel, the detectors, the budgets and the audit procedures are those of the six configurations.

## Protocol details that the code preserves

- **Deviation.** For fixed predictions, the deviation is the measured accuracy minus the accuracy against the reference, computed exactly as the number of unreviewed label errors in favor of the model minus those against it, divided by the number of pairs. `scripts/check_goemotions.py` recomputes it independently by relabelling.
- **Selective review.** Pairs are reviewed in decreasing order of self-confidence or of the calibrated posterior, with ties broken by a fixed random key; the budget is the fraction of all test pairs.
- **Audit by random sampling.** The exact error of each design is computed from the design itself, without simulation (`scripts/exact_audit.py`, `scripts/audit_designs.py`); the coverage of the 95% interval is simulated with 2000 draws per split (`scripts/audit_coverage.py`).
- **Keeping the corrections.** The first part of the budget is reviewed in self-confidence order and the second part is drawn uniformly among the pairs that were not reviewed, with inclusion probability equal to the second part divided by the unreviewed fraction (`kept_corrections` in `scripts/exact_audit.py` and `kept_*` in `scripts/reanalyses.py`).
- **Pilot already available versus paid.** The guided audit and the Neyman stratification take the pilot as already available. The rows `uniform_draw_same_cost` give the uniform audit the pilot pairs in addition to the 5% budget, which is the comparison in which the pilot is paid (`scripts/exact_audit.py`, `scripts/pilot_size.py`). In `scripts/pilot_size.py`, the rows `simple_mean_same_cost`, `regression_same_cost` and `instance_sample_same_cost` give the same total cost to the simple mean of the sampled pairs, to the regression estimator and to a sample of as many instances as the pilot plus the budget (Table D18); a simulation of 2000 draws per split checks their errors (`outputs/pilot_size_simulated.csv.gz`).
- **Populations.** The main population is all the test pairs. The label mask (labels with five or more positives and negatives under both labelings) depends on the reference and is used only for sensitivity analyses (`population = mask` in the outputs).

## Map from the paper to the code

All commands run from the repository root. Level A inputs are `data/test_sets` (TS) and `data/pilot_posteriors` (PP). `scripts/make_tables.py` reads the intermediate outputs and writes each table file to `outputs/tables/<name>.csv` (long format) and `.md`. The column `location` of `paper_values.csv` gives, for every value, the item of the manuscript (table, section or appendix) and the line of the LaTeX source where it is printed.

### Tables and figures

| Paper item | Table file | Command | Intermediate output | Inputs |
|---|---|---|---|---|
| Table 1 (test sets) | `table1_configurations` | `python scripts/exact_audit.py` | `outputs/test_set_sizes.csv` | TS |
| Table 2 (selective review) | `table2_selective_review` | `python scripts/selective_review.py` | `outputs/selective_review.csv.gz`, `outputs/model_panel.csv` | TS |
| Figure 1 | `outputs/figures/figure1.pdf`, data in `outputs/figures/figure1_figure2_curves.csv` | `python scripts/make_figures.py` | | outputs of `selective_review.py` |
| Table 3 (models outside the panel) and Table C8 | `tableD21_independent`, `appendixD_independent` | `python scripts/independent_models.py` | `outputs/independent_models/` | TS, `independent_models`, `data/annotations` |
| Table 4 (audit at 5%) | `table3_audit`, `tableD6_evaluation`, `tableD23_reanalyses`, `text_uniform_draw_by_model` | `python scripts/exact_audit.py`, `python scripts/audit_designs.py`, `python scripts/reanalyses.py` | `outputs/exact_risk.csv.gz`, `outputs/design_risk.csv.gz`, `outputs/reanalyses_exact.csv.gz`, `outputs/uniform_draw_by_model.csv` | TS, `pilot_positives`, outputs of `selective_review.py` |
| Table 5 (total budget of 10%) and Table D11 (budgets) | `table4_budget` | as Table 4 | as Table 4 | TS |
| Table 6 and Table E19 (binary labels) | `tableD20_binary` | `python scripts/binary_experiments.py` | `outputs/binary/` | `binary_test_sets` |
| Table 7 (scope) | no computed values | | | |
| Table A1 (closed forms by simulation) | `tableC3_closed_forms` | `python scripts/closed_forms_simulation.py` | `outputs/closed_forms_simulation.csv`, `outputs/closed_forms_review_path.csv` | none |
| Table C2 (prevalence and panel) | `tableD7_panel` | `python scripts/selective_review.py` | `outputs/model_panel.csv` | TS |
| Table C3 (outcomes by model and split) | `tableD8_by_model` | `python scripts/selective_review.py`; `python scripts/rank_inversions.py` recounts the inversions independently (`outputs/rank_inversions.csv`) | `outputs/selective_review.csv.gz` | TS |
| Table C4 (decision thresholds) | `table2_selective_review` | `python scripts/selective_review.py` | as Table 2 | TS |
| Table C5 (bootstrap intervals) | `tableD25_intervals` | `python scripts/table2_intervals.py` | `outputs/table2_intervals.csv`, `outputs/table2_intervals_by_split.csv`, `outputs/split_overlap.csv` | TS |
| Tables C6 and C7 (components of the deviation, observed positives first) | `tableD27_deviation_terms`, `tableD28_observed_label_control` | `python scripts/deviation_terms.py` | `outputs/deviation_terms.csv.gz`, `outputs/observed_label_control.csv.gz`, `outputs/panel_subsets.csv` | TS |
| Table C9 (first 1%, detector disagreements, budget with the largest deviation) | `budget_grid` | `python scripts/budget_grid.py` | `outputs/budget_grid/` | TS |
| Table C10 (validation-selected models) | `validation_models` | `python scripts/validation_models.py` (level B) | `outputs/validation_models/` | TS, `raw`, `embeddings` |
| Table D12 (corrections kept) | `tableD24_kept` | `python scripts/reanalyses.py` | `outputs/reanalyses_exact.csv.gz`, `outputs/reanalyses_monte_carlo.csv.gz` | TS |
| Table D13 (half-width and coverage) | `tableD9_half_width`, `tableD11_coverage` | `python scripts/audit_coverage.py` | `outputs/coverage.csv` | TS |
| Table D14 (additional procedures) | `tableD6_evaluation` | `python scripts/exact_audit.py` | `outputs/exact_risk.csv.gz` | TS |
| Tables D15 and D16 (exploratory comparisons, estimators on the uniform sample) | `tableD23_reanalyses`, `tableD26_uniform_draw_estimators` | `python scripts/reanalyses.py` | `outputs/reanalyses_*.csv*` | TS, `pilot_positives` |
| Table D17 (pilot cost) | `tableD13_cost` | `python scripts/exact_audit.py` | `outputs/exact_risk.csv.gz` | TS |
| Table D18 (pilot size) | `tableD14_pilot_size`, `tableD13_cost` | `python scripts/pilot_size.py` | `outputs/pilot_size.csv.gz`, `outputs/pilot_size_simulated.csv.gz` | TS, PP |
| Table E20 (binary labels by budget) | `tableD22_binary_budgets` | `python scripts/binary_experiments.py` | `outputs/binary/` | `binary_test_sets` |
| Tables E21 and E22 (ImageNet) | `section53_imagenet`, `tableD17_imagenet_procedures` | `python scripts/imagenet_public_test_set.py` | `outputs/public_test_sets/imagenet_*.csv` | `public_test_sets`, `raw_public`, `reimagenet` |

### Numbers in the text

| Paper item | Table file | Command | Inputs |
|---|---|---|---|
| Abstract, Sections 1 and 4 to 6: counts and ratios | `text_numbers`, `text_reanalyses` and the table files above | as the tables they come from | TS |
| Section 4: GoEmotions texts with four or more annotators | `tableC4_reversal_zone` | `python scripts/reversal_zone.py` | `reversal_zone`, `raw` |
| Section 5.1 and Appendix C.6: what the detector reads | `section51_detector_reads` | `python scripts/detector_reads.py` | `embeddings`, `raw` |
| Section 5.1 and Appendix C.3: the classifier that never predicts a positive | `appendixD_panel_regime` | `python scripts/reanalyses.py` | TS |
| Appendix C.5: the panel by subset of models | `text_deviation_terms` | `python scripts/deviation_terms.py` | TS |
| Appendix C.6: stricter references | `appendixD_stricter_references` | `python scripts/stricter_references.py` | TS, `raw` |
| Appendix C.9 and Section 6: review by a single other rater | `single_rater` | `python scripts/single_rater.py` (level B) | TS, `raw` |
| Section 5.2 and Appendix D.1: the uniform audit against selective review by model and split (one row per configuration, split and model; the five folds of the LLM count as one split) | `text_uniform_draw_by_model` | `python scripts/make_tables.py`, after `selective_review.py` and `exact_audit.py` | `outputs/uniform_draw_by_model.csv` |
| Section 5.2 and Appendix D.3: coverage of the difference between two models | `appendixD_coverage_differences` | `python scripts/audit_coverage.py` | TS |
| Section 5.2 and Appendices D.2, D.4 and D.5: reanalyses of the audit, safeguard, pairs whose inclusion probability reaches one | `text_reanalyses` | `python scripts/reanalyses.py` | TS, `pilot_positives` |
| Appendix D.4: MHS all with rare labels, the label mask, Kendall tau and the variance factor | `text_numbers_appendix` | `python scripts/mhs_all_rare_labels.py`, `python scripts/exact_audit.py` | TS |
| Appendix D.4: posterior clipped to [0.01, 0.99] | `posterior_clipping` | `python scripts/posterior_clipping.py` | TS |
| Section 5.2 and Appendix D.4: minimum spacing of the spline knots | `knot_spacing` | `python scripts/knot_spacing.py` (level B) | TS, `raw`, `embeddings` |
| Section 5.3 and Appendix E.1: binary labels | `appendixD_binary` | `python scripts/binary_experiments.py` | `binary_test_sets` |
| Section 5.3 and Appendix E.2: networks trained from scratch on CIFAR-10N | `section53_cifar10n` | `python scripts/cifar10n_networks.py` | `public_test_sets` |
| Section 5.3 and Appendices B.2 and E.3: CIFAR-10 public test set | `section53_cifar10` | `python scripts/cifar10_public_test_set.py` | `public_test_sets`, `raw_public` |
| Section 5.3 and Appendix E.4: ImageNet | `section53_imagenet`, `tableD17_imagenet_procedures` | `python scripts/imagenet_public_test_set.py` | `public_test_sets`, `raw_public`, `reimagenet` |

`python scripts/check_against_paper.py` compares every table file with the values printed in the manuscript (`paper_values.csv`) at the printed precision and writes `outputs/check_against_paper.csv`. In `paper_values.csv`, the column `printed` is in the unit of the table file (for example, a deviation printed as 0.178 points is 0.00178 when the table file holds a fraction), the column `as_printed` is the number as it appears in the manuscript, and the column `location` gives where it appears. A value printed in several places is one row with all its locations.

Some scripts and table files belong to earlier versions of the manuscript and are kept because they still run: `scripts/cooccurrence_ratio.py` (`tableC1_cooccurrence`), the tables of `scripts/reversal_zone.py` other than the count of Section 4 (`tableC2_ratio_per_annotator`, `tableC4_reversal_zone`, `tableD10_other_annotator`), `tableD12_uniform_share`, `tableD15_instance_designs`, `text_pilot_alternatives`, `appendixD_rule_of_20_errors`, `appendixD_paired_squared_error` and `outputs/figures/figure2.pdf`. None of their values is printed in this manuscript.

### Section 5.3: networks trained from scratch and two public test sets

```bash
python scripts/fetch_data.py public_test_sets raw_public
python scripts/cifar10n_networks.py
python scripts/cifar10_public_test_set.py
hf auth login
python scripts/fetch_data.py reimagenet
python scripts/imagenet_public_test_set.py
python scripts/make_tables.py && python scripts/check_against_paper.py
```

The CIFAR-10N analysis starts from the test-set probabilities of the seven models of each annotator draw (ResNet-18 at epochs 12 and 50, ResNet-18 with the generalized cross-entropy, a four-layer network, a ResNet-18 trained on the clean labels, and a logistic regression and a nearest-neighbour classifier on CLIP) and from the posterior calibrated on 2000 reviewed training images. The CIFAR-10 and ImageNet analyses start from the predictions of the 33 and 30 models and from the published candidates and probabilities of Northcutt et al. (2021); no image is read. ReImageNet requires a Hugging Face account that accepted the dataset terms.

### Appendices A and C from the raw data

```bash
python scripts/fetch_data.py raw embeddings reversal_zone
python scripts/closed_forms_simulation.py
python scripts/stricter_references.py
python scripts/detector_reads.py
python scripts/reversal_zone.py
python scripts/make_tables.py && python scripts/check_against_paper.py
```

### Validation-selected models, a single other rater and the spline knots (level B)

```bash
python scripts/fetch_data.py test_sets raw embeddings
python scripts/validation_models.py
python scripts/single_rater.py
python scripts/knot_spacing.py
python scripts/make_tables.py && python scripts/check_against_paper.py
```

`validation_models.py` refits the logistic regressions and the nearest-neighbour classifier of GoEmotions and MHS all on the training part of each split, selects the parameter and the threshold by accuracy or F1 on the observed labels of the validation part, and evaluates the selected models on the test pairs (Table C10). `single_rater.py` computes, in GoEmotions and MHS all, the deviation when each pair reviewed by self-confidence receives the label of one other annotator drawn at random instead of the reference, in expectation over the draw (Appendix C.9). `knot_spacing.py` refits the calibrated detector of the six configurations with a minimum spacing of 0.01 logit units between the spline knots (in MHS all, also without it) and computes the exact RMSE of the guided audit with 5% of the pairs (Appendix D.4).

### Binary labels from the embeddings (level B)

```bash
python scripts/fetch_data.py raw raw_wiki embeddings wiki_embeddings binary_test_sets
python scripts/build_binary_test_sets.py
```

`build_binary_test_sets.py` writes `data/binary_test_sets_rebuilt/` and prints the largest difference between each rebuilt test set and the saved one.

### Rebuilding the saved predictions (level B)

```bash
python scripts/fetch_data.py raw embeddings
python scripts/build_test_sets.py
```

`build_test_sets.py` writes `data/test_sets_rebuilt/` and `data/pilot_posteriors/`, and prints the largest difference between each rebuilt test set and the saved one. `python scripts/build_pilot_positives.py` counts the reference positives of each label in the pilot of each split from the raw labels, writes `data/pilot_positives_rebuilt/` and compares it with the released `pilot_positives`. The self-confidence scores of the training pairs are rounded to float32 before the calibrated detector is fitted, as in the original run, where they were cached in that precision; the language-model configuration was not cached and stays in float64.

### Recomputing embeddings and annotations (level C)

```bash
pip install -r requirements-embeddings.txt
python scripts/compute_embeddings.py --output data/embeddings_recomputed
python scripts/annotate_with_llm.py --model qwen3:8b --output data/annotations/recomputed_qwen3_8b.jsonl
```

`compute_embeddings.py` encodes the texts with `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` and the COCO images with `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` and `openai/clip-vit-large-patch14`; it downloads the 20000 COCO images from `images.cocodataset.org`. `annotate_with_llm.py` needs a local [Ollama](https://ollama.com) server with the models `qwen3:8b` and `llama3.1:8b`; the prompt, the greedy decoding and the label extraction are in the script.

## Verification status

`paper_values.csv` holds 1661 values, which cover 1825 numbers printed in the manuscript. With the commands above, all 1661 are reproduced at the printed precision.

| Item | Status |
|---|---|
| Tables 1, 2, 4 and 5, Figure 1, Tables C2 to C4, C9, D11, D13, D14, D17 and D18, and the counts and ratios of Sections 5.1 and 5.2 and Appendices C and D | regenerated from the saved predictions (level A); identical to the outputs of the original analyses |
| Saved predictions of the six configurations | rebuilt from the embeddings and labels (level B): the 16 test sets are bit-identical in the environment of this release; elsewhere, differences of the order of 1e-6 can appear |
| Pilot-size posteriors | rebuilt from the embeddings and labels (level B); the risks they give equal the original ones exactly |
| Table C10 and Appendix C.9 (validation-selected models, a single other rater) and Appendix D.4 (minimum spacing of the spline knots) | recomputed from the embeddings and labels (level B); identical to the outputs of the original analyses, up to 1.2e-9. With the pinned libraries, the refitted posterior equals the saved one (difference 0) in every fit in which no knot is removed; the small differences from the archive mentioned in Appendix D.4 (at most 6.0e-4, in the first split of COCO captions) came from the environment of the original analysis |
| Table A1 (closed forms), stricter references and what the detector reads (Section 5.1 and Appendix C.6) | recomputed from the raw data or by simulation; identical to the original run |
| Sentence embeddings (GoEmotions, MHS) | recomputed on the first 64 items: maximum absolute difference 1.2e-7 |
| CLIP ViT-L/14 image embeddings | recomputed on the first 64 images: identical |
| CLIP ViT-B/32 image embeddings | recomputed on the first 64 images: minimum cosine similarity 0.99994 with the released ones, probably from a change in the image processor of `transformers`; exact downstream reproduction needs the released embeddings |
| Section 5.3 and Appendices E.2 to E.4: CIFAR-10N (evaluation with the seven models), CIFAR-10 and ImageNet, Tables E21 and E22 | regenerated from the saved predictions of the networks (level A); identical to the outputs of the original run, up to 1e-14, except a float32 sum of 3.6e-6 errors in one bootstrap count whose interval is unchanged. Training the CIFAR-10N networks and running the pretrained CIFAR-10 and ImageNet models are not part of this release |
| Number of GoEmotions texts with four or more annotators (Section 4) | regenerated from the saved per-repetition inputs of `reversal_zone` (level A); identical to the original output |
| Third-party label files of Section 5.3 (Northcutt et al., CIFAR-10H, ReaL, ReImageNet) | downloaded from the official sources; byte-identical to those used |
| Table 6, Tables E19 and E20 and Appendix E.1 | regenerated from the saved predictions (level A); identical to the outputs of the original run. The 21 binary test sets rebuilt from the embeddings and labels (level B) are bit-identical to the saved ones |
| Tables 4 and 5 (rows of the regression estimator, of the safeguard and of the corrections kept), Tables C5 to C7, D12, D15 and D16, the reanalyses of Section 5.2 and Appendix D, the classifier that never predicts a positive (Section 5.1 and Appendix C.3) and the panel by subset of models (Appendix C.5) | regenerated from the saved test sets and the `pilot_positives` counts (level A); identical to the outputs of the original analyses. The pilot counts rebuilt from the raw labels (level B) are identical to the released ones |
| Table 3 and Appendix C.7 (models and detectors outside the panel) | regenerated from the saved test sets, the `independent_models` inputs and the released annotations (level A); identical to the outputs of the original run. The `independent_models` inputs are those of the original run; computing them from the embeddings (the `nomic-embed-text` encoder in Ollama, the CLIP text encoder and the kDN score) is not part of this release |
| Language-model annotations | re-annotated the first 3 texts with Ollama 0.34.2 and `qwen3:8b` (digest `500a1f067a9f`, Q4_K_M): the labels of 2 texts were reproduced, and one label of the third changed; the logits differ. The released annotations are those used in the paper |

### Differences from the manuscript

`known_differences.csv` lists the values that differ from the outputs for a known reason. It is empty in this version.

Appendix D.6 states that guiding the sampling of whole instances reduces the error "by at most 8%" relative to uniform instance sampling with the posterior. The outputs give a largest reduction of 7.2%, in COCO instances (`tableD15_instance_designs`), so the statement holds as a bound; it is not in `paper_values.csv`, which records rounded values.

No parameter was changed to make values agree, and no number was copied from the manuscript into the outputs. `paper_values.csv` is used only by the comparison script.

### Results of the paper not covered by this release

| Paper item | Missing input or resource |
|---|---|
| Appendix E.4, blinded judgment of ImageNet images | the answers and the blinding key are a record of a human judgment session by one of the authors and are not distributed |
| Appendix D.3, share of repetitions in which the estimated variance of the difference between two models is zero at 1% and 2% (up to 58%) | it comes from an earlier run of the coverage simulation on two pairs of models; `scripts/audit_coverage.py` does not record the estimated variance of the differences |

Numbers that are not results are not in `paper_values.csv`: design parameters (budgets, thresholds, seeds, sizes of the splits and of the pilot), counts of models and settings, the formulas and worked examples of Section 3 and Appendices A and B, and numbers quoted from the literature.

## Repository layout

```
flagged_review/core.py     configurations, loading of the saved predictions, decisions, review orders, sampling design
flagged_review/build.py    data loading, references, splits, model panel and calibrated detector (level B)
flagged_review/binary.py   loading and splits of the binary-label configurations of Appendix E.1 (level B)
scripts/                   one script per analysis, listed in the map above
data/annotations/          language-model annotations
paper_values.csv           values printed in the manuscript, with their location, for the comparison script
reproduce.sh               level A from the saved predictions
```

## Third-party data, models and licenses

The code in this repository is released under the MIT License (`LICENSE`). The data keep the licenses of their sources:

- **GoEmotions** (Demszky et al., 2020), Apache License 2.0. The test sets contain labels and identifiers derived from it.
- **Measuring Hate Speech** (Sachdeva et al., 2022), CC BY 4.0, from `ucberkeley-dlab/measuring-hate-speech` on Hugging Face.
- **COCO 2017** annotations (Lin et al., 2014), CC BY 4.0; the images remain under the Flickr terms of their owners and are not distributed. The released embeddings are computed from them.
- **COCO caption synonyms** from the repository of Rohrbach et al. (2018), "Object Hallucination in Image Captioning" (`LisaAnne/Hallucination`); the file is downloaded from its source and is not redistributed here.
- **Wikipedia Talk Labels: Personal Attacks** (Wulczyn, Thain and Dixon, 2017), Figshare 4054689, CC0 according to the Wikimedia data release page (Research:Detox/Data_Release; the Figshare record has no license field). The comments are downloaded from the source and are not redistributed; the released embeddings and binary test sets are derived from them.
- **DICES** (Aroyo et al., 2023), from `google-research-datasets/dices-dataset`, CC BY 4.0.
- **Qwen3-8B** (Qwen Team, 2025), Apache License 2.0, run as `qwen3:8b` in Ollama. **Llama 3.1 8B** (Meta), Llama 3.1 Community License, run as `llama3.1:8b` in Ollama; built with Llama.
- **Section 5.3**: CIFAR-10N labels (Wei et al., 2022), CC BY-NC 4.0, included in the test-set probabilities of `public_test_sets`; CIFAR-10H (Peterson et al., 2019), CC BY-NC-SA 4.0, and the label-error files of Northcutt et al. (2021), Apache License 2.0, both downloaded from their sources; ReaL (Beyer et al., 2020), Apache License 2.0, downloaded from its source; ReImageNet (Volkov et al., 2026), CC BY 4.0 under access terms that restrict it to research use, require citing the paper and forbid redistributing the dataset or its annotations without permission of its authors; it is downloaded from Hugging Face after accepting these terms and is not redistributed here. The ImageNet and CIFAR-10 images are not used by the scripts and are not distributed; the predictions of the pretrained models are.
- **`nomic-embed-text`** (Nomic AI, Apache License 2.0), run in Ollama; only the probabilities of a logistic regression on its embeddings are released.
- **Encoders**: `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` (Reimers and Gurevych, 2020, Apache License 2.0), `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` (MIT) and `openai/clip-vit-large-patch14` (MIT).

## Citation

If you use this code, please cite the paper:

```
Lopes, A., Brandão, H., Faria, E. R., Cerri, R. Correcting only flagged test labels can overstate classifier accuracy.
Submitted to Data Mining and Knowledge Discovery (ECML PKDD 2027 Journal Track).
```

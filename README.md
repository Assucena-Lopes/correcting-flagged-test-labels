# Correcting only flagged test labels can overstate classifier accuracy

Code and data to reproduce the experiments of the paper *Correcting only flagged test labels can overstate classifier accuracy* (Assucena Lopes, Humberto Brandão, Elaine R. Faria and Ricardo Cerri), submitted to *Data Mining and Knowledge Discovery* in the Journal Track of ECML PKDD 2027. The tag `v1.9-dami-submission` identifies the version that accompanies the submission; it supersedes the earlier tags `v1.0` to `v1.8`. It corresponds to the submitted manuscript, with Appendix D up to Table D28, the eight columns of Table D14, which compares the guided draw with the four procedures without a detector at the same total cost, and the comparison by model and split of the uniform draw with selective review (127 of the 134 cases, Section 5.2 and Appendix D).

The paper asks two questions. (Q1) How much does selective review of the flagged test labels change the measured accuracy of a fixed model, and its distance to the accuracy against the reference? (Q2) With the same review budget, how precisely does an audit by random draw estimate that accuracy, and when does it pay off to review a pilot sample of the training set to calibrate the detector that guides the draw?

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

`./reproduce.sh` regenerates every table and figure of the main text (all the values of Tables 1 to 4 and Figure 1) and most appendix tables from the saved predictions, and compares them with the values printed in the manuscript. The comparison reports how many values it checked, how many were reproduced, how many are known differences and how many were not checked because their scripts were not part of the run (the raw-data analyses and the public test sets of Section 5.3 need the commands of the sections below); it exits with an error if any other difference appears. It took about an hour on an 8-core laptop, most of it in the coverage simulation, in the reanalyses of the audit (Tables D23, D24 and D26) and in the analysis of the models independent of the panel (Section 5.1 and Table D21).

## Three levels of reproduction

| Level | Starts from | What it recomputes | Time |
|---|---|---|---|
| A | saved predictions (`data/test_sets`, `data/pilot_posteriors`) | every number derived from the fixed predictions: deviations, exact errors of the audit designs, coverage of the intervals, pilot size | minutes |
| B | frozen embeddings and labels (`data/embeddings`, `data/raw`, `data/annotations`) | the model panel, the self-confidence scores, the calibrated detector and the pilot subsamples, that is, the files of level A | about 1 hour |
| C | raw images and texts, local language models | the embeddings and the language-model annotations of level B | several hours |

Level A uses the predictions that produced the reported results. Level B rebuilds them: in the environment where this release was prepared (macOS on Apple silicon, Python 3.11.9 and the pinned versions), the 16 test sets rebuilt by `scripts/build_test_sets.py` are bit-identical to the saved ones. In another environment, floating-point differences of the linear algebra libraries can appear: in an independent rebuild of the first split of MHS, the probabilities differed by at most 2.4e-6 and no decision at the threshold 0.5 changed. Level C is documented, and its verification status is given below.

## Data

### What `scripts/fetch_data.py` downloads

| Argument | Content | Source |
|---|---|---|
| `test_sets` | per configuration and split: observed and reference labels of the test pairs, probabilities of the nine models, self-confidence, posterior of the calibrated detector, training prevalence, seed key | release asset of this repository |
| `pilot_posteriors` | posterior of the calibrated detector refitted on nested subsamples of the pilot (200, 500, 825 and 1000 instances) | release asset of this repository |
| `embeddings` | frozen sentence embeddings of GoEmotions (texts with four or more annotators, and separately those with five) and MHS, and CLIP image embeddings of the 20000 COCO images | release asset of this repository |
| `public_test_sets` | Section 5.3: test-set probabilities of the seven CIFAR-10N models per annotator draw, with the calibrated posterior; predictions of the 33 CIFAR-10 models and of the 30 ImageNet models | release asset of this repository |
| `reversal_zone` | Appendix C and D: per repetition, observed and reference labels, clean posterior, noisy posterior and noise rates of CIFAR-10N, DICES, GoEmotions, MHS and COCO, and the self-confidence scores that read the text, the other labels of the same annotator or those of another annotator | release asset of this repository |
| `binary_test_sets` | Appendix D, binary labels: the same content as `test_sets` for the hate speech item of MHS and the personal attack label of Wikipedia Talk Labels | release asset of this repository |
| `wiki_embeddings` | Appendix D, binary labels: frozen sentence embeddings of the 115864 Wikipedia comments (level B) | release asset of this repository |
| `independent_models` | Section 5.1 and Table D21: per configuration and split, the inputs of the models and detectors independent of the panel that the test sets do not hold: the kDN score of the test pairs, the out-of-fold probabilities and observed labels of the training set (thresholds of confident learning), the probabilities of a logistic regression on `nomic-embed-text` embeddings (GoEmotions), the zero-shot CLIP ViT-L/14 scores of the test images (COCO) and the ids of the GoEmotions test texts | release asset of this repository |
| `pilot_positives` | Tables 3 and D23 and Appendix D, guard of the guided draw: per configuration and split (per fold in the LLM), the number of reference positives of each label among the instances of the pilot, which the test sets do not hold; rebuilt from the raw labels by `scripts/build_pilot_positives.py` | release asset of this repository |
| `raw` | GoEmotions, Measuring Hate Speech, COCO 2017 annotations, the COCO caption synonym list and DICES | official sources, checked by SHA-256 |
| `raw_public` | Section 5.3: original labels, candidates and out-of-sample probabilities of Northcutt et al. (2021) for CIFAR-10 and ImageNet, CIFAR-10H counts, ReaL labels and ReaL rater answers | official sources, checked by SHA-256 |
| `raw_wiki` | Appendix D, binary labels: comments and annotations of Wikipedia Talk Labels: Personal Attacks (Figshare 4054689) | official source, checked by SHA-256 |
| `reimagenet` | Section 5.3: ReImageNet re-annotation, revision `b276020` of `vrg-prague/ReImageNet` | Hugging Face; requires `hf auth login` with an account that accepted the dataset terms |

Every download is checked against the SHA-256 recorded in `scripts/fetch_data.py`. The raw files delivered by the official sources were byte-identical to those used in the experiments when this release was prepared.

`data/annotations/` holds the language-model annotations of 3000 GoEmotions texts: `goemotions_qwen3_8b.jsonl` (the LLM configuration) and `goemotions_llama31_8b.jsonl`; in Section 5.1 and Table D21 the labels of both models are evaluated as predictions. Each line has the text id, the 28 binary labels, the logit difference between the tokens 1 and 0 for each emotion and the greedy token. The texts themselves are not included; they come from GoEmotions.

### The six configurations

| Configuration | Observed label | Reference | Test instances | Labels |
|---|---|---|---|---|
| `goemotions_half` | one annotator, drawn per text | half or more of the other annotators | 3861 | 28 |
| `mhs_any` | one annotator, drawn per comment | at least one of the other annotators | 1184 | 29 |
| `mhs_all` | one annotator, drawn per comment | all the other annotators | 1184 | 29 |
| `coco_captions` | categories mentioned in one of five captions | mention in at least one of the other four captions | 4000 | 80 |
| `coco_instances` | categories mentioned in one of five captions | instance annotation | 4000 | 80 |
| `llm_half` | Qwen3-8B, greedy decoding | half or more of the annotators other than one drawn with seed 1 | 3000 | 28 |

GoEmotions uses the 19306 texts with four or more annotators; MHS uses the comments with four to six annotators and the seven target groups plus the subgroups with prevalence of 2% or more; COCO uses 20000 images of `train2017` with five captions, drawn with seed 0. Each configuration has three splits (20% test, 10% validation, unused, 70% training), each with its own draw of the annotator or caption; the LLM configuration has five folds, pooled as split 0. The pilot is a reviewed sample of the training set: min(2000, 20% of the training set) instances, that is, 2000 in GoEmotions and COCO and 829 in MHS, and 500 texts per fold in the LLM configuration.

The panel has nine models: logistic regressions with C = 0.01, 0.1, 1 and 10 (M1 to M4), 25 nearest neighbours (M5), a multilayer perceptron (M6), a logistic regression trained on the reference labels (M7), a logistic regression on 64 principal components (M8) and, in COCO only, a logistic regression on CLIP ViT-L/14 (M9). All models except M7 are trained on the observed labels. The decision threshold is 0.5; the per-label threshold of the sensitivity analysis makes the predicted positives of each label equal to its observed proportion in the training set.

### Binary labels (Appendix D, Table D20)

| Configuration | Observed label | Reference | Test instances |
|---|---|---|---|
| `mhs_hatespeech_half`, `_any`, `_all` | hate speech item of one annotator, drawn per comment ("yes" positive; "no" and "unsure" negative) | half or more, at least one or all of the other annotators | 1184 |
| `mhs_hatespeech_unsure_half` | as above, with "unsure" also positive (sensitivity analysis) | half or more of the other annotators | 1184 |
| `wiki_attack_half`, `_any`, `_all` | personal attack label of one annotator, drawn per comment | half or more, at least one or all of the other annotators | 23173 |

MHS uses the same 5920 comments, annotator draws and sentence embeddings as `mhs_any` and `mhs_all`; Wikipedia uses the 115864 comments of Wulczyn, Thain and Dixon (2017), with a median of 10 annotators, and the same sentence encoder. Each has three splits (20% test, 10% validation, 70% training) and a pilot of min(2000, 20% of the training set) comments; the panel, the detectors, the budgets and the audit procedures are those of the six configurations.

## Protocol details that the code preserves

- **Deviation.** For fixed predictions, the deviation is the measured accuracy minus the accuracy against the reference, computed exactly as the number of unreviewed label errors in favor of the model minus those against it, divided by the number of pairs. `scripts/check_goemotions.py` recomputes it independently by relabelling.
- **Selective review.** Pairs are reviewed in decreasing order of self-confidence or of the calibrated posterior, with ties broken by a fixed random key; the budget is the fraction of all test pairs.
- **Audit by random draw.** The exact error of each design is computed from the design itself, without simulation (`scripts/exact_audit.py`, `scripts/audit_designs.py`); the coverage of the 95% interval is simulated with 2000 draws per split (`scripts/audit_coverage.py`).
- **Keeping the corrections.** The first half of the budget is reviewed in self-confidence order and the second half is drawn uniformly among the pairs that were not reviewed, with inclusion probability equal to the second half divided by the unreviewed fraction (`kept_corrections` in `scripts/exact_audit.py`).
- **Pilot already available versus paid.** The guided draw and the Neyman stratification take the pilot as already available. The rows `uniform_draw_same_cost` give the uniform draw the pilot pairs in addition to the 5% budget, which is the comparison in which the pilot is paid (`scripts/exact_audit.py`, `scripts/pilot_size.py`). In `scripts/pilot_size.py`, the rows `simple_mean_same_cost`, `regression_same_cost` and `instance_sample_same_cost` give the same total cost to the simple mean of the drawn pairs, to the regression estimator and to a sample of as many instances as the pilot plus the budget (Table D14); a simulation of 2000 draws per split checks their errors (`outputs/pilot_size_simulated.csv.gz`).
- **Populations.** The main population is all the test pairs. The historical mask (labels with five or more positives and negatives under both labelings) depends on the reference and is used only for sensitivity analyses (`population = mask` in the outputs).

## Map from the paper to the code

All commands run from the repository root. Level A inputs are `data/test_sets` (TS) and `data/pilot_posteriors` (PP). The paper tables are written to `outputs/tables/<name>.csv` (long format) and `.md` by `scripts/make_tables.py`, which reads the intermediate outputs listed in the third column.

| Paper item | Command | Intermediate output | Table file | Inputs |
|---|---|---|---|---|
| Table 1 (configurations) | `python scripts/exact_audit.py` | `outputs/test_set_sizes.csv` | `table1_configurations` | TS |
| Table 2 (selective review) | `python scripts/selective_review.py` | `outputs/selective_review.csv.gz`, `outputs/model_panel.csv` | `table2_selective_review` | TS |
| Figure 1 | `python scripts/make_figures.py` | `outputs/figures/figure1.pdf` | `outputs/figures/figure1_figure2_curves.csv` | outputs of `selective_review.py` |
| Table 3 (audit by random draw) | `python scripts/exact_audit.py` and `python scripts/audit_designs.py` | `outputs/exact_risk.csv.gz`, `outputs/design_risk.csv.gz` | `table3_audit` | TS |
| Table 4 (budgets, keeping corrections) | as Tables 2 and 3 | as above | `table4_budget` | TS |
| Sections 5.1 and 5.2, counts and ratios | as above | as above | `text_numbers`, `text_numbers_appendix` | TS |
| Section 5.2 and Appendix D, by model and split, the exact RMSE of the uniform draw against the absolute deviation after selective review, with 5% of the pairs (one row per configuration, split and model; the five folds of the LLM count as one split) | `python scripts/make_tables.py`, after `selective_review.py` and `exact_audit.py` | `outputs/uniform_draw_by_model.csv` | `text_uniform_draw_by_model` | outputs of `selective_review.py` and `exact_audit.py` |
| Tables 3, 4, D23, D24 and D26 (regression estimator and the two versions of the difference estimator, guard of the guided draw and its budget, Neyman stratification, corrections kept), Section 5.2 and Appendix D, reanalyses of the audit; Appendix B, pairs whose inclusion probability in the guided draw reaches one; Section 4 and the paragraph of Table D7 (the panel against a classifier that never predicts a positive) | `python scripts/reanalyses.py` | `outputs/reanalyses_exact.csv.gz`, `outputs/reanalyses_monte_carlo.csv.gz`, `outputs/reanalyses_paired_differences.csv`, `outputs/reanalyses_guard_budget.csv`, `outputs/reanalyses_info.csv`, `outputs/design_ceiling.csv`, `outputs/accuracy_vs_trivial.csv`, `outputs/regime.csv` | `table3_audit`, `table4_budget`, `tableD23_reanalyses`, `tableD24_kept`, `tableD26_uniform_draw_estimators`, `text_reanalyses`, `appendixD_panel_regime` | TS, `pilot_positives`, outputs of `selective_review.py`, `exact_audit.py` and `audit_coverage.py` |
| Section 5.1, Table D25 and Appendix D (intervals for the deviations of Table 2, by configuration and by split); also, not printed in the manuscript, the share of test instances that two splits of a corpus have in common and intervals from a resampling of the instances that is joint across the splits (columns `*_joint`) | `python scripts/table2_intervals.py` | `outputs/table2_intervals.csv`, `outputs/table2_intervals_by_split.csv`, `outputs/split_overlap.csv` | `tableD25_intervals` | TS |
| Section 5.1, Tables D27 and D28 and Appendix D (the two terms of the deviation, the review that reads only the observed label, the panel by subset of models) | `python scripts/deviation_terms.py` | `outputs/deviation_terms.csv.gz`, `outputs/observed_label_control.csv.gz`, `outputs/panel_subsets.csv` | `tableD27_deviation_terms`, `tableD28_observed_label_control`, `text_deviation_terms` | TS |
| Section 5.1, which models selective review favors, and Appendix D, what the detector reads | `python scripts/detector_reads.py` | `outputs/detector_reads/` | `section51_detector_reads` | `embeddings`, raw GoEmotions |
| Section 5.2 and Appendix D, MHS all with rare labels | `python scripts/mhs_all_rare_labels.py` | `outputs/mhs_all_rare_labels.csv` | `text_numbers_appendix` | TS |
| Section 5.2, pilot of 825 instances | `python scripts/pilot_size.py` | `outputs/pilot_size.csv.gz`, `outputs/pilot_size_degenerate_labels.csv` | `tableD14_pilot_size` | TS, PP |
| Table C1 (co-occurrence ratio) | `python scripts/cooccurrence_ratio.py` | `outputs/cooccurrence_ratio.csv` | `tableC1_cooccurrence` | raw GoEmotions, MHS, DICES, COCO |
| Table C3 (closed forms by simulation) | `python scripts/closed_forms_simulation.py` | `outputs/closed_forms_simulation.csv`, `outputs/closed_forms_review_path.csv` | `tableC3_closed_forms` | none |
| Table C4 (reversal zone under real noise), Table C2 (ratio per annotator) and Table D10 (labels of another annotator) | `python scripts/reversal_zone.py` | `outputs/reversal_zone/` | `tableC4_reversal_zone`, `tableC2_ratio_per_annotator`, `tableD10_other_annotator` | `reversal_zone`, raw GoEmotions, MHS and DICES |
| Table D6 (full evaluation with 5%) | as Tables 2 and 3 | as above | `tableD6_evaluation` | TS |
| Figure D1 | `python scripts/make_figures.py` | `outputs/figures/figure2.pdf` | `outputs/figures/figure2_guided_draw_sd.csv` | outputs of `selective_review.py` and `exact_audit.py` |
| Table D7 (prevalences and panel) | `python scripts/selective_review.py` | `outputs/model_panel.csv` | `tableD7_panel` | TS |
| Table D8 (deviation by model) | `python scripts/selective_review.py` | `outputs/selective_review.csv.gz` | `tableD8_by_model` | TS |
| Appendix D, stricter references | `python scripts/stricter_references.py` | `outputs/stricter_references.csv` | `appendixD_stricter_references` | TS, raw GoEmotions |
| Appendix D, Kendall tau and variance factor | `python scripts/exact_audit.py` | `outputs/test_set_sizes.csv`, `outputs/model_panel.csv` | `text_numbers_appendix` | TS |
| Table D9 (half-width) | `python scripts/audit_coverage.py` | `outputs/coverage.csv` | `tableD9_half_width` | TS |
| Table D11 (coverage) and the paragraphs on the difference between two models and the rule of 20 errors | `python scripts/audit_coverage.py` | `outputs/coverage.csv`, `outputs/coverage_rule20.csv`, `outputs/coverage_differences.csv`, `outputs/coverage_paired.csv` | `tableD11_coverage`, `appendixD_coverage_differences`, `appendixD_rule_of_20_errors`, `appendixD_paired_squared_error` | TS |
| Table D12 (uniform share lambda) | `python scripts/audit_designs.py` | `outputs/design_risk.csv.gz` | `tableD12_uniform_share` | TS |
| Table D13 (cost) | `python scripts/exact_audit.py` | `outputs/exact_risk.csv.gz` | `tableD13_cost` | TS |
| Table D14 (pilot size: the guided draw and the four procedures without a detector at the same total cost), Section 5.2 and Table D5 (the pilot of 200 instances against these procedures) | `python scripts/pilot_size.py` | `outputs/pilot_size.csv.gz`, `outputs/pilot_size_simulated.csv.gz` | `tableD14_pilot_size`, `text_pilot_alternatives` | TS, PP |
| Table D15 (draw by instance) | `python scripts/audit_designs.py` | `outputs/design_risk.csv.gz` | `tableD15_instance_designs` | TS |
| Section 5.3 and Appendix D, networks trained from scratch on CIFAR-10N | `python scripts/cifar10n_networks.py` | `outputs/cifar10n/` | `section53_cifar10n` | `public_test_sets` |
| Section 5.3 and Appendix D, CIFAR-10 public test set, with the deviation of the published version split into the images kept and the exclusion | `python scripts/cifar10_public_test_set.py` | `outputs/public_test_sets/cifar10_*.csv` | `section53_cifar10` | `public_test_sets`, `raw_public` |
| Section 5.1, which models selective review favors, Table D21 and Appendix D, models and detectors independent of the panel | `python scripts/independent_models.py` | `outputs/independent_models/` | `tableD21_independent`, `appendixD_independent` | TS, `independent_models`, `data/annotations` |
| Tables D20 and D22 and Appendix D, binary labels | `python scripts/binary_experiments.py` | `outputs/binary/` | `tableD20_binary`, `tableD22_binary_budgets`, `appendixD_binary` | `binary_test_sets` |
| Section 5.3, Table D16 and Table D17, ImageNet | `python scripts/imagenet_public_test_set.py` | `outputs/public_test_sets/imagenet_*.csv` | `section53_imagenet`, `tableD17_imagenet_procedures` | `public_test_sets`, `raw_public`, `reimagenet` |

Table and figure numbers follow the submitted PDF. `python scripts/check_against_paper.py` compares every table file with the values printed in the manuscript (`paper_values.csv`, transcribed from the final manuscript) at the printed precision and writes `outputs/check_against_paper.csv`.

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

### Appendices C and D from the raw data

```bash
python scripts/fetch_data.py raw embeddings reversal_zone
python scripts/cooccurrence_ratio.py
python scripts/closed_forms_simulation.py
python scripts/stricter_references.py
python scripts/detector_reads.py
python scripts/reversal_zone.py
python scripts/make_tables.py && python scripts/check_against_paper.py
```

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

The release was validated in a clean clone with the commands above. Of the 2117 values printed in the manuscript that the scripts cover, all 2117 are reproduced at the printed precision.

| Item | Status |
|---|---|
| Tables 1 to 4, Figure 1, Tables D6 to D9 and D11 to D15, Figure D1, the counts and ratios of Sections 5.1 and 5.2, the comparison by model and split of the uniform draw with selective review (Section 5.2 and Appendix D) | regenerated from the saved predictions (level A); identical to the outputs of the original run |
| Saved predictions of the six configurations | rebuilt from the embeddings and labels (level B): the 16 test sets are bit-identical in the environment of this release; elsewhere, differences of the order of 1e-6 can appear |
| Pilot-size posteriors | rebuilt from the embeddings and labels (level B); the risks they give equal the original ones exactly |
| Table C1 (co-occurrence ratio), Table C3 (closed forms), stricter references, what the detector reads (Section 5.1), Table C2 (ratio per annotator) | recomputed from the raw data or by simulation; identical to the original run |
| Sentence embeddings (GoEmotions, MHS) | recomputed on the first 64 items: maximum absolute difference 1.2e-7 |
| CLIP ViT-L/14 image embeddings | recomputed on the first 64 images: identical |
| CLIP ViT-B/32 image embeddings | recomputed on the first 64 images: minimum cosine similarity 0.99994 with the released ones, probably from a change in the image processor of `transformers`; exact downstream reproduction needs the released embeddings |
| Section 5.3: CIFAR-10N (evaluation with the seven models), CIFAR-10 and ImageNet, Tables D16 and D17 | regenerated from the saved predictions of the networks (level A); identical to the outputs of the original run, up to 1e-14, except a float32 sum of 3.6e-6 errors in one bootstrap count whose interval is unchanged. Training the CIFAR-10N networks and running the pretrained CIFAR-10 and ImageNet models are not part of this release |
| Tables C4 and D10 | regenerated from the saved per-repetition posteriors and scores of the original run (level A); identical to the original outputs. Computing these inputs from the embeddings is not part of this release |
| Third-party label files of Section 5.3 (Northcutt et al., CIFAR-10H, ReaL, ReImageNet) | downloaded from the official sources; byte-identical to those used |
| Table D20 and the binary-label paragraph of Appendix D | regenerated from the saved predictions (level A); identical to the outputs of the original run. The 21 binary test sets rebuilt from the embeddings and labels (level B) are bit-identical to the saved ones |
| Tables 3 and 4 (rows of the regression estimator, of the guard and of the corrections kept), Tables D22 to D28, the reanalyses of Section 5.2 and Appendix D, the pairs whose inclusion probability reaches one (Appendix B), the paragraphs of Section 4 and of Table D7 on the classifier that never predicts a positive, and the paragraphs of Section 5.1 and Appendix D on the two terms of the deviation and the panel by subset of models | regenerated from the saved test sets and the `pilot_positives` counts (level A); identical to the outputs of the original analyses. The pilot counts rebuilt from the raw labels (level B) are identical to the released ones |
| Section 5.1 and Table D21 (models and detectors independent of the panel) | regenerated from the saved test sets, the `independent_models` inputs and the released annotations (level A); identical to the outputs of the original run. The `independent_models` inputs are those of the original run; computing them from the embeddings (the `nomic-embed-text` encoder in Ollama, the CLIP text encoder and the kDN score) is not part of this release |
| Language-model annotations | re-annotated the first 3 texts with Ollama 0.34.2 and `qwen3:8b` (digest `500a1f067a9f`, Q4_K_M): the labels of 2 texts were reproduced, and one label of the third changed; the logits differ. The released annotations are those used in the paper |

### Differences from the manuscript

`paper_values.csv` holds the values printed in the submitted manuscript, and `known_differences.csv` the ones that differ from the outputs for a known reason. It is empty in this version. An earlier version of the manuscript printed 1.575 for the random review with the simple accuracy on the ImageNet agreement images (Table D17), a double rounding of 1.574471; the manuscript now prints 1.574.

No parameter was changed to make values agree, and no number was copied from the manuscript into the outputs. `paper_values.csv` is used only by the comparison script.

### Results of the paper not covered by this release

These analyses are in the paper but their code is not yet part of this release. For each, the input or resource that reproduction needs is listed.

| Paper item | Missing input or resource |
|---|---|
| Appendix D, network-based detectors on CIFAR-10N (per-image AUC of self-confidence, AUM and small-loss, AUC in the reversal zone) | CIFAR-10N training logits of the networks; analysis code not yet ported |
| Tables D18 and D19, blind judgment of ImageNet images | the answers and the blinding key are a record of a human judgment session by one of the authors and are not distributed |
| Appendix D, the other labels of the same annotator: losses of AUC of 0.093, 0.099, 0.040 and 0.005 with the reference of each dataset, and the values on the benchmark | the real-noise evaluation of the self-confidence that also reads the other labels (a different pipeline from the reversal zone); analysis code not yet ported |
| Appendix D, the language model as annotator (imitation trap) | Qwen3-8B and Llama 3.1 annotations (included in `data/annotations`); analysis code not yet ported |
| Figure D2 and Appendix D, ceiling and reversal zone on the benchmark with exact strata | the semi-synthetic multi-label benchmark; analysis code not yet ported |
| Appendix D, binary labels on DICES (deviation from +14.05 to +17.26 points with 5%; coverage of 76% with 3 or 4 reviews) | analysis code not ported; the raw DICES file is downloaded by `raw` |
| Table D5 (scoreboard), except the two rows on the pilot of 200 instances, which are checked in `text_pilot_alternatives` | summarizes results of the paper, including the items above |

## Repository layout

```
flagged_review/core.py     configurations, loading of the saved predictions, decisions, review orders, sampling design
flagged_review/build.py    data loading, references, splits, model panel and calibrated detector (level B)
flagged_review/binary.py   loading and splits of the binary-label configurations of Appendix D (level B)
scripts/                   one script per analysis, listed in the map above
data/annotations/          language-model annotations
paper_values.csv           values printed in the manuscript, for the comparison script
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

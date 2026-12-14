import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review import build as B
from flagged_review.core import DATA, llm_folds, load_test_set

PILOT_POSITIVES = DATA / "pilot_positives" / "pilot_positives.npz"


def pilot_positives():
    out = {}
    d, labels, texts = B.load_goemotions()
    goemotions = (d, labels, texts, "id")
    d, labels, texts = B.load_mhs()
    mhs = (d, labels, texts, "comment_id")
    for split in (1, 2, 3):
        for dataset, (d, labels, texts, key), rules in (("goemotions", goemotions, ("half",)), ("mhs", mhs, ("any", "all"))):
            observed, share = B.observed_and_others(d, labels, texts.index, split, key)
            train, _, test, pilot, _ = B.split_indices(len(observed), split, dataset)
            for rule in rules:
                reference = B.REFERENCE_RULES[rule](share).astype(int)
                out[(B.config_name(dataset, rule), split)] = (reference[train][pilot].sum(0), observed[test], reference[test])
    _, _, instance_labels, caption_labels = B.load_coco()
    n = len(instance_labels)
    for split in (1, 2, 3):
        k = np.random.default_rng(split).integers(0, 5, n)
        observed = caption_labels[np.arange(n), k]
        share = (caption_labels.sum(1) - observed) / 4
        references = {"instances": instance_labels, "captions": B.REFERENCE_RULES["any"](share).astype(int)}
        train, _, test, pilot, _ = B.split_indices(n, split, "coco")
        for rule, reference in references.items():
            out[(f"coco_{rule}", split)] = (reference[train][pilot].sum(0), observed[test], reference[test])
    _, observed, reference = B.load_llm()
    out[("llm_half", 0)] = (np.stack([reference[f["train"]][f["pilot"]].sum(0) for f in llm_folds(len(observed))]), observed, reference)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DATA / "pilot_positives_rebuilt" / "pilot_positives.npz"))
    args = parser.parse_args()
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    for (name, split), (positives, observed, reference) in pilot_positives().items():
        test = load_test_set(name, split)
        same = (observed == test["observed"]).all() and (reference == test["reference"]).all()
        print(f"{name} split {split}: test labels equal to the test set: {same}; labels with no reference positive in the pilot: "
              f"{int((np.atleast_2d(positives) == 0).any(0).sum())}", flush=True)
        if not same:
            raise SystemExit(f"{name} split {split}: the rebuilt test labels differ from the test set")
        counts[f"{name}_split{split}"] = positives.astype(np.int64)
    np.savez_compressed(out, **counts)
    if PILOT_POSITIVES.exists() and out.resolve() != PILOT_POSITIVES.resolve():
        ref = np.load(PILOT_POSITIVES)
        equal = sorted(ref.files) == sorted(counts) and all(np.array_equal(ref[k], counts[k]) for k in counts)
        print(f"equal to {PILOT_POSITIVES}: {equal}")


if __name__ == "__main__":
    main()

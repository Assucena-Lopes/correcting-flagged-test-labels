import numpy as np
import pandas as pd

from .build import (RAW, REFERENCE_RULES, calibrated_detector, load_embeddings, load_mhs, logistic, mask_labels, observed_and_others,
                    out_of_fold, panel)
from .core import DATA

WIKI_EMBEDDINGS = DATA / "wiki_embeddings"
SPLIT_INDEX = {"mhs": 1, "wiki": 6}
KEY_INDEX = {"mhs": 3, "wiki": 6}
REFERENCES = ("half", "any", "all")


def split_binary(n, split, dataset):
    p = np.random.default_rng([4400, split, SPLIT_INDEX[dataset]]).permutation(n)
    n_test, n_validation = int(round(.2 * n)), int(round(.1 * n))
    test, train = np.sort(p[:n_test]), np.sort(p[n_test + n_validation:])
    size = min(2000, int(round(.2 * len(train))))
    order = np.random.default_rng([4401, split, SPLIT_INDEX[dataset]]).permutation(len(train))
    pilot = np.zeros(len(train), bool)
    pilot[order[:size]] = True
    return train, test, pilot


def mhs_groups(split):
    """Hate speech item of MHS: "yes" as positive (three references) and, as a sensitivity, "yes" or "unsure" (half)."""
    d, _, texts = load_mhs()
    d = d.assign(hatespeech_yes=(d.hatespeech == 2).astype(int), hatespeech_unsure=(d.hatespeech >= 1).astype(int))
    observed, share = observed_and_others(d, ["hatespeech_yes"], texts.index, split, "comment_id")
    observed_u, share_u = observed_and_others(d, ["hatespeech_unsure"], texts.index, split, "comment_id")
    key = KEY_INDEX["mhs"]
    groups = [(observed, [(f"mhs_hatespeech_{r}", REFERENCE_RULES[r](share).astype(int), (split, key, i)) for i, r in enumerate(REFERENCES)]),
              (observed_u, [("mhs_hatespeech_unsure_half", REFERENCE_RULES["half"](share_u).astype(int), (split, key, 3))])]
    return load_embeddings("mhs_mpnet", texts.index), groups


def load_wiki():
    folder = RAW / "wiki_attacks"
    c = pd.read_csv(folder / "attack_annotated_comments.tsv", sep="\t").sort_values("rev_id").set_index("rev_id")
    a = pd.read_csv(folder / "attack_annotations.tsv", sep="\t").sort_values(["rev_id", "worker_id"]).reset_index(drop=True)
    a["attack"] = a["attack"].astype(int)
    return a, c.comment.str.replace("NEWLINE_TOKEN", " ").str.replace("TAB_TOKEN", " ")


def wiki_groups(split):
    """Personal attack label of Wikipedia Talk Labels (Wulczyn, Thain and Dixon, 2017), three references."""
    a, text = load_wiki()
    z = np.load(WIKI_EMBEDDINGS / "wiki_mpnet.npz", allow_pickle=False)
    assert list(z["ids"]) == [str(i) for i in text.index]
    observed, share = observed_and_others(a, ["attack"], text.index, split, "rev_id")
    key = KEY_INDEX["wiki"]
    return z["X"], [(observed, [(f"wiki_attack_{r}", REFERENCE_RULES[r](share).astype(int), (split, key, i)) for i, r in enumerate(REFERENCES)])]


def build_binary(split, datasets=("mhs", "wiki"), log=print):
    out = {}
    for dataset in datasets:
        x, groups = (mhs_groups if dataset == "mhs" else wiki_groups)(split)
        for observed, configs in groups:
            train, test, pilot = split_binary(len(observed), split, dataset)
            xt, xe, yo_t, yo_e = x[train], x[test], observed[train], observed[test]
            u_train = out_of_fold(xt, yo_t, split)
            base = panel(xt, yo_t, xe)
            for name, y, key in configs:
                probs = dict(base, M7=logistic(xt, y[train], xe, 1.))
                q = calibrated_detector(xt, yo_t, y[train], pilot, u_train, xe, yo_e, base["M3"], split)
                out[name] = dict(observed=yo_e, reference=y[test], probs=probs, posterior_q=q,
                                 self_confidence=np.where(yo_e == 1, 1 - base["M3"], base["M3"]),
                                 mask_labels=mask_labels(yo_e, y[test]), seed_key=key, train_prevalence=yo_t.mean(0))
                log(f"{name} split {split}: {len(test)} test instances, {len(train)} training, pilot {int(pilot.sum())}")
    return out

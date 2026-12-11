from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TEST_SETS = DATA / "test_sets"
BINARY_TEST_SETS = DATA / "binary_test_sets"
OUTPUTS = ROOT / "outputs"

CONFIGS = (
    ("goemotions_half", (1, 2, 3)),
    ("mhs_any", (1, 2, 3)),
    ("mhs_all", (1, 2, 3)),
    ("coco_captions", (1, 2, 3)),
    ("coco_instances", (1, 2, 3)),
    ("llm_half", (0,)),
)
CONFIG_NAMES = tuple(name for name, _ in CONFIGS)
DISPLAY = {
    "goemotions_half": "GoEmotions half",
    "mhs_any": "MHS any",
    "mhs_all": "MHS all",
    "coco_captions": "COCO captions",
    "coco_instances": "COCO instances",
    "llm_half": "LLM half",
}
BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.20)
REVIEW_BUDGETS = (0.0,) + BUDGETS
RANDOM_ORDERS = 50
UNIFORM_SHARE = 0.2
Z95 = 1.959963984540054


def splits():
    for name, draws in CONFIGS:
        for split in draws:
            yield name, split


def load_test_set(name, split):
    folder = BINARY_TEST_SETS if name in BINARY_CONFIG_NAMES else TEST_SETS
    z = np.load(folder / f"{name}_split{split}.npz")
    observed = z["observed"].astype(int)
    q = z["posterior_q"]
    test = {
        "name": name,
        "split": split,
        "observed": observed,
        "reference": z["reference"].astype(int),
        "posterior_q": q,
        "posterior_clean": observed + (1 - 2 * observed) * q,
        "self_confidence": z["self_confidence"],
        "mask_labels": z["mask_labels"],
        "seed_key": tuple(int(v) for v in z["seed_key"]),
        "train_prevalence": z["train_prevalence"],
        "fold": z["fold"] if "fold" in z.files else None,
        "probs": {k[5:]: z[k] for k in z.files if k.startswith("prob_")},
    }
    return test


def model_names(test):
    return sorted(test["probs"])


def columns(test, population):
    n_labels = test["observed"].shape[1]
    return np.arange(n_labels) if population == "all" else np.asarray(test["mask_labels"])


def hard_predictions(test, rule):
    probs = test["probs"]
    if rule == "threshold_0.5":
        return {m: (s >= 0.5).astype(int) for m, s in probs.items()}
    prevalence = test["train_prevalence"]
    fold = test["fold"]
    out = {}
    for m, s in probs.items():
        y = np.zeros(s.shape, int)
        groups = [None] if fold is None else range(prevalence.shape[0])
        for g in groups:
            rows = np.arange(len(s)) if g is None else np.flatnonzero(fold == g)
            p = prevalence if g is None else prevalence[g]
            for j in range(s.shape[1]):
                k = int(round(p[j] * len(rows)))
                top = rows[np.argsort(-s[rows, j], kind="stable")[:k]]
                y[top, j] = 1
        out[m] = y
    return out


def detector_order(score, seed_key):
    n_pairs = score.size
    tie_break = np.random.default_rng([4901, *seed_key]).random(n_pairs)
    return np.lexsort((tie_break, -score.ravel()))


def random_order(n_pairs, seed_key, repetition):
    return np.random.default_rng([4902, *seed_key, repetition]).permutation(n_pairs)


def review_orders(test, random_orders=RANDOM_ORDERS):
    key = test["seed_key"]
    yield "self_confidence", 0, detector_order(test["self_confidence"], key)
    yield "calibrated_detector", 0, detector_order(test["posterior_q"], key)
    n_pairs = test["observed"].size
    for r in range(random_orders):
        yield "random", r, random_order(n_pairs, key, r)


def design(g, budget, uniform_share=UNIFORM_SHARE):
    g = np.asarray(g, float)
    target = budget * g.size
    pi = budget * ((1 - uniform_share) * g / g.mean() + uniform_share)
    for _ in range(100):
        over = pi > 1
        if not over.any():
            break
        pi[over] = 1
        free = ~over & (pi < 1)
        pi[free] *= (target - pi[~free].sum()) / pi[free].sum()
    return np.minimum(pi, 1)


def correctness(test, population, rule="threshold_0.5"):
    cols = columns(test, population)
    preds = hard_predictions(test, rule)
    names = sorted(preds)
    yo = test["observed"][:, cols]
    yr = test["reference"][:, cols]
    zz = test["posterior_clean"][:, cols]
    yh = np.stack([preds[m][:, cols] for m in names], -1).astype(float)
    h = (yh == yr[..., None]).astype(float)
    g = (yh == yo[..., None]).astype(float)
    hq = yh * zz[..., None] + (1 - yh) * (1 - zz[..., None])
    return dict(names=names, cols=cols, yo=yo, yr=yr, zz=zz, h=h, g=g, hq=hq,
                n=yo.shape[0], l=len(cols), n_pairs=yo.size)


def rms_then_mean(frame, value, by):
    inner = frame.groupby(list(by) + ["split"])[value].apply(lambda s: float(np.sqrt(np.mean(np.square(s)))))
    return inner.groupby(list(by)).mean()


DATASET_SIZES = {"goemotions": 19306, "mhs": 5920, "coco": 20000}
LLM_TEXTS, LLM_FOLDS, LLM_VALIDATION, LLM_PILOT = 3000, 5, 300, 500


def dataset_of(name):
    return name.split("_")[0]


def split_sizes(n):
    n_test, n_validation = int(round(0.2 * n)), int(round(0.1 * n))
    n_train = n - n_test - n_validation
    return n_train, n_validation, n_test, min(2000, int(round(0.2 * n_train)))


def llm_folds(n=LLM_TEXTS):
    from sklearn.model_selection import KFold
    out = []
    for k, (rest, test) in enumerate(KFold(LLM_FOLDS, shuffle=True, random_state=48).split(np.arange(n))):
        p = np.random.default_rng([4804, k]).permutation(rest)
        train = np.sort(p[LLM_VALIDATION:])
        pilot = np.zeros(len(train), bool)
        pilot[np.random.default_rng([4805, k]).permutation(len(train))[:LLM_PILOT]] = True
        out.append(dict(train=train, test=test, pilot=pilot))
    return out


def pilot_instances(name):
    if name == "llm_half":
        return LLM_FOLDS * LLM_PILOT
    return split_sizes(DATASET_SIZES[dataset_of(name)])[3]


def pilot_instances_distinct(name):
    if name == "llm_half":
        return len(np.unique(np.concatenate([f["train"][f["pilot"]] for f in llm_folds()])))
    return pilot_instances(name)


DATASET_SIZES["wiki"] = 115864
BINARY_CONFIGS = (
    ("mhs_hatespeech_half", (1, 2, 3)),
    ("mhs_hatespeech_any", (1, 2, 3)),
    ("mhs_hatespeech_all", (1, 2, 3)),
    ("mhs_hatespeech_unsure_half", (1, 2, 3)),
    ("wiki_attack_half", (1, 2, 3)),
    ("wiki_attack_any", (1, 2, 3)),
    ("wiki_attack_all", (1, 2, 3)),
)
BINARY_CONFIG_NAMES = tuple(name for name, _ in BINARY_CONFIGS)

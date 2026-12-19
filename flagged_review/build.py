import json
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from scipy.special import logit
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import SplineTransformer

from .core import DATA, LLM_TEXTS, llm_folds

RAW = DATA / "raw"
EMBEDDINGS = DATA / "embeddings"
ANNOTATIONS = DATA / "annotations"
JOBS = 4
EPS = 1e-6
DATASET_INDEX = {"goemotions": 0, "mhs": 1, "coco": 2}
REFERENCE_RULES = {"any": lambda s: s > 0, "half": lambda s: s >= 0.5, "all": lambda s: s >= 1}
SPLINE_QUANTILES = np.r_[0, .002, .005, .01, .02, .05, .2, .4, .6, .8, .95, .98, .99, .995, .998, 1]
PENALTIES = {"M1": .01, "M2": .1, "M3": 1., "M4": 10.}
LLM_SEED = 2026
IRREGULAR = {"man": "men", "woman": "women", "child": "children", "person": "people", "mouse": "mice",
             "knife": "knives", "foot": "feet", "policeman": "policemen", "gentleman": "gentlemen",
             "serviceman": "servicemen", "sheep": "sheep", "fish": "fish", "glass": "glasses"}
ANIMALS = {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"}
NOT_PERSON_BEFORE_ANIMAL = {"baby", "adult", "young", "male", "female", "mother", "father", "little"}


def load_goemotions(min_raters=4):
    frames = [pd.read_csv(f) for f in sorted((RAW / "goemotions").glob("goemotions_*.csv"))]
    d = pd.concat(frames)
    emotions = list(d.columns[9:])
    d = d[~d.example_very_unclear]
    d = d[d.groupby("id").rater_id.transform("nunique") >= min_raters].sort_values(["id", "rater_id"])
    texts = d.groupby("id").text.first()
    return d, emotions, texts


def load_mhs(min_annotators=4, max_annotators=6, min_prevalence=.02):
    d = pd.read_parquet(RAW / "mhs" / "measuring-hate-speech.parquet")
    targets = [c for c in d.columns if c.startswith("target_")]
    groups = [c for c in targets if c.count("_") == 1]
    subgroups = [c for c in targets if c not in groups and d[c].mean() >= min_prevalence]
    labels = groups + subgroups
    n = d.groupby("comment_id").annotator_id.transform("nunique")
    d = d[(n >= min_annotators) & (n <= max_annotators)].sort_values(["comment_id", "annotator_id"])
    d[labels] = d[labels].astype(int)
    texts = d.groupby("comment_id").text.first()
    return d, labels, texts


def observed_and_others(d, labels, ids, seed, key):
    r = np.random.default_rng(seed).random(len(d))
    pick = pd.Series(r, index=d.index).groupby(d[key]).rank(method="first").values == 1
    observed = d[pick].set_index(key)[labels].reindex(ids).values.astype(int)
    return observed, d[~pick].groupby(key)[labels].mean().reindex(ids).values


def plural_forms(word):
    forms = {word, word + "s", word + "es"}
    if word in IRREGULAR:
        forms.add(IRREGULAR[word])
    if word.endswith("y"):
        forms.add(word[:-1] + "ies")
    return forms


def caption_matcher(path, categories):
    matcher = {}
    for line in open(path):
        tokens = [t.strip() for t in line.split(",") if t.strip()]
        if not tokens:
            continue
        category = tokens[0]
        assert category in categories, category
        for synonym in set(tokens):
            words = synonym.split()
            for last in plural_forms(words[-1]):
                matcher[tuple(words[:-1] + [last])] = category
    return matcher


def mentions(caption, matcher, index):
    tokens = re.findall(r"[a-z]+", caption.lower())
    out, i = set(), 0
    while i < len(tokens):
        for size in (3, 2, 1):
            gram = tuple(tokens[i:i + size])
            if len(gram) == size and gram in matcher:
                category = matcher[gram]
                following = matcher.get(tuple(tokens[i + size:i + size + 1]))
                if not (category == "person" and size == 1 and tokens[i] in NOT_PERSON_BEFORE_ANIMAL and following in ANIMALS):
                    out.add(index[category])
                i += size
                break
        else:
            i += 1
    return out


def load_coco(n_images=20000):
    root = RAW / "coco"
    instances = json.load(open(root / "annotations" / "instances_train2017.json"))
    captions = json.load(open(root / "annotations" / "captions_train2017.json"))
    categories = sorted(instances["categories"], key=lambda c: c["id"])
    names = [c["name"] for c in categories]
    index = {c: j for j, c in enumerate(names)}
    category_column = {c["id"]: j for j, c in enumerate(categories)}
    by_image = pd.DataFrame(captions["annotations"]).sort_values(["image_id", "id"]).groupby("image_id").caption.apply(list)
    by_image = by_image[by_image.str.len() >= 5].apply(lambda c: c[:5])
    ids = np.sort(np.random.default_rng(0).choice(by_image.index.values, n_images, replace=False))
    row = {image: r for r, image in enumerate(ids)}
    n, n_labels = len(ids), len(names)
    instance_labels = np.zeros((n, n_labels), int)
    for a in instances["annotations"]:
        r = row.get(a["image_id"])
        if r is not None:
            instance_labels[r, category_column[a["category_id"]]] = 1
    matcher = caption_matcher(root / "synonyms.txt", set(names))
    caption_labels = np.zeros((n, 5, n_labels), int)
    for r, image in enumerate(ids):
        for k, caption in enumerate(by_image[image]):
            for j in mentions(caption, matcher, index):
                caption_labels[r, k, j] = 1
    return ids, names, instance_labels, caption_labels


def load_embeddings(name, ids=None):
    z = np.load(EMBEDDINGS / f"{name}.npz", allow_pickle=False)
    if ids is not None:
        assert list(z["ids"]) == [str(i) for i in ids]
    return z["X"]


def datasets(split, only=("goemotions", "mhs", "coco")):
    for dataset in [d for d in ("goemotions", "mhs") if d in only]:
        if dataset == "goemotions":
            d, labels, texts = load_goemotions()
            key = "id"
        else:
            d, labels, texts = load_mhs()
            key = "comment_id"
        x = load_embeddings(f"{dataset}_mpnet", texts.index)
        observed, share = observed_and_others(d, labels, texts.index, split, key)
        yield dataset, x, observed, {r: f(share).astype(int) for r, f in REFERENCE_RULES.items()}, None
    if "coco" not in only:
        return
    ids, names, instance_labels, caption_labels = load_coco()
    n = len(ids)
    k = np.random.default_rng(split).integers(0, 5, n)
    observed = caption_labels[np.arange(n), k]
    share = (caption_labels.sum(1) - observed) / 4
    refs = {"instances": instance_labels, "captions": REFERENCE_RULES["any"](share).astype(int)}
    yield "coco", load_embeddings("coco_clip_b32", ids), observed, refs, load_embeddings("coco_clip_l14", ids)


def load_llm():
    d, labels, texts = load_goemotions()
    x = load_embeddings("goemotions_mpnet", texts.index)
    _, share = observed_and_others(d, labels, texts.index, 1, "id")
    idx = np.sort(np.random.default_rng(LLM_SEED).choice(len(texts), LLM_TEXTS, replace=False))
    ids = [str(i) for i in texts.index[idx]]
    with open(ANNOTATIONS / "goemotions_qwen3_8b.jsonl") as f:
        records = {r["id"]: r for r in map(json.loads, f)}
    observed = np.array([records[i]["labels"] for i in ids], int)
    return x[idx], observed, REFERENCE_RULES["half"](share[idx]).astype(int)


def split_indices(n, split, dataset):
    p = np.random.default_rng([4400, split, DATASET_INDEX[dataset]]).permutation(n)
    n_test, n_validation = int(round(.2 * n)), int(round(.1 * n))
    test, validation, train = np.sort(p[:n_test]), np.sort(p[n_test:n_test + n_validation]), np.sort(p[n_test + n_validation:])
    size = min(2000, int(round(.2 * len(train))))
    order = np.random.default_rng([4401, split, DATASET_INDEX[dataset]]).permutation(len(train))
    pilot = np.zeros(len(train), bool)
    pilot[order[:size]] = True
    return train, validation, test, pilot, order


def logistic(x, y, x_test, c):
    def one(j):
        t = y[:, j]
        if t.min() == t.max():
            return np.full(len(x_test), float(t.mean()))
        return LogisticRegression(C=c, max_iter=2000).fit(x, t).predict_proba(x_test)[:, 1]
    return np.column_stack(Parallel(n_jobs=JOBS)(delayed(one)(j) for j in range(y.shape[1])))


def out_of_fold(x, y, seed):
    n, n_labels = y.shape
    p = np.zeros((n, n_labels))

    def fit(train, valid, j):
        t = y[train, j]
        if t.min() == t.max():
            return np.full(len(valid), t.mean())
        return LogisticRegression(C=1.0, max_iter=2000).fit(x[train], t).predict_proba(x[valid])[:, 1]
    for train, valid in KFold(5, shuffle=True, random_state=seed).split(x):
        cols = Parallel(n_jobs=JOBS)(delayed(fit)(train, valid, j) for j in range(n_labels))
        for j in range(n_labels):
            p[valid, j] = cols[j]
    return p


def panel(x_train, y_train, x_test, x_large_train=None, x_large_test=None):
    from sklearn.neighbors import NearestNeighbors
    probs = {k: logistic(x_train, y_train, x_test, c) for k, c in PENALTIES.items()}
    neighbors = NearestNeighbors(n_neighbors=25, metric="cosine", algorithm="brute").fit(x_train).kneighbors(x_test)[1]
    probs["M5"] = y_train[neighbors].mean(1)
    varying = y_train.min(0) < y_train.max(0)
    q = np.tile(y_train.mean(0).astype(float), (len(x_test), 1))
    mlp = MLPClassifier((256,), early_stopping=True, random_state=4906, max_iter=500).fit(x_train, y_train[:, varying])
    q[:, varying] = mlp.predict_proba(x_test).reshape(len(x_test), -1)[:, -int(varying.sum()):]
    probs["M6"] = q
    pca = PCA(64, random_state=4908).fit(x_train)
    probs["M8"] = logistic(pca.transform(x_train), y_train, pca.transform(x_test), 1.)
    if x_large_train is not None:
        probs["M9"] = logistic(x_large_train, y_train, x_large_test, 1.)
    return probs


def clean_posterior(x, y, train, test):
    def one(j):
        t = y[train, j]
        if t.sum() < 2 or t.sum() > len(t) - 2:
            return np.full(len(test), (t.sum() + .5) / (len(t) + 1))
        return LogisticRegression(max_iter=2000).fit(x[train], t).predict_proba(x[test])[:, 1]
    return np.column_stack(Parallel(n_jobs=JOBS)(delayed(one)(j) for j in range(y.shape[1])))


def spline_knots(values, min_spacing=0.0):
    knots = np.unique(np.quantile(values, SPLINE_QUANTILES))
    kept = [knots[0]]
    for z in knots[1:]:
        if z - kept[-1] >= min_spacing:
            kept.append(z)
    return np.array(kept), len(knots) - len(kept)


def spline_blocks(t, observed, fit_rows, min_spacing=0.0):
    n, blocks, removed = len(t), [], 0
    for c in (0, 1):
        idx = np.flatnonzero(observed == c)
        knots, dropped = spline_knots(t[idx[fit_rows[idx]]], min_spacing)
        removed += dropped
        st = SplineTransformer(knots=knots[:, None], degree=3, extrapolation="linear", sparse_output=True).fit(t[idx[fit_rows[idx]], None])
        b = st.transform(t[idx, None]).tocoo()
        blocks.append(sp.csr_matrix((b.data, (idx[b.row], b.col)), shape=(n, b.shape[1])))
    return blocks, removed


def one_hot(cell, n_cells, value=None):
    n = len(cell)
    return sp.csr_matrix((np.ones(n) if value is None else value, (np.arange(n), cell)), shape=(n, n_cells))


def calibrated_detector(x_train, y_train_observed, y_train_reference, pilot, u_train, x_test, y_test_observed, u_test, seed,
                        min_spacing=0.0, with_knots_removed=False):
    n, n_labels = y_train_observed.shape
    m = len(x_test)
    n_train_pairs = n * n_labels
    audited, rest = np.flatnonzero(pilot), np.flatnonzero(~pilot)
    x_all = np.vstack([x_train, x_test])
    y_all = np.vstack([y_train_reference, np.zeros((m, n_labels), y_train_reference.dtype)])
    eta = np.zeros((n + m, n_labels))
    outside = np.r_[rest, n + np.arange(m)]
    eta[outside] = clean_posterior(x_all, y_all, audited, outside)
    for a, b in KFold(5, shuffle=True, random_state=seed).split(audited):
        eta[audited[b]] = clean_posterior(x_train, y_train_reference, audited[a], audited[b])
    eta = np.clip(eta, 1e-4, 1 - 1e-4)
    v = logit(np.clip(np.vstack([u_train, u_test]), EPS, 1 - EPS)).ravel()
    w = logit(eta).ravel()
    vz = (v - v[:n_train_pairs].mean()) / v[:n_train_pairs].std()
    wz = (w - w[:n_train_pairs].mean()) / w[:n_train_pairs].std()
    yn = np.vstack([y_train_observed, y_test_observed]).ravel()
    cell = np.tile(np.arange(n_labels), n + m) * 2 + yn
    fit_rows = np.r_[np.repeat(pilot, n_labels), np.zeros(m * n_labels, bool)]
    f = np.r_[(y_train_observed != y_train_reference).astype(int).ravel(), np.zeros(m * n_labels, int)]
    blocks_v, removed_v = spline_blocks(v, yn, fit_rows, min_spacing)
    blocks_w, removed_w = spline_blocks(w, yn, fit_rows, min_spacing)
    design = sp.hstack([*blocks_v, one_hot(cell, 2 * n_labels), one_hot(cell, 2 * n_labels, vz),
                        *blocks_w, one_hot(cell, 2 * n_labels, wz), one_hot(yn, 2, vz * wz)]).tocsr()
    test_rows = np.r_[np.zeros(n_train_pairs, bool), np.ones(m * n_labels, bool)]
    if f[fit_rows].min() == f[fit_rows].max():
        q = np.full(int(test_rows.sum()), f[fit_rows].mean())
    else:
        q = LogisticRegression(C=1.0, max_iter=2000).fit(design[fit_rows], f[fit_rows]).predict_proba(design[test_rows])[:, 1]
    return (q.reshape(m, n_labels), removed_v + removed_w) if with_knots_removed else q.reshape(m, n_labels)


def mask_labels(observed, reference, minimum=5):
    n = len(observed)
    ok = lambda y: (y.sum(0) >= minimum) & (n - y.sum(0) >= minimum)
    return np.flatnonzero(ok(observed) & ok(reference))


def config_name(dataset, reference):
    return {"goemotions": "goemotions_half"}.get(dataset) or f"{dataset}_{reference}"


CONFIG_REFERENCES = {"goemotions": ("half",), "mhs": ("any", "all"), "coco": ("instances", "captions")}


def build_split(split, pilot_sizes=(), only=("goemotions", "mhs", "coco"), log=print):
    out = {}
    for dataset, x, observed, refs, x_large in datasets(split, only):
        n = len(observed)
        train, _, test, pilot, order = split_indices(n, split, dataset)
        xt, xe, yo_t, yo_e = x[train], x[test], observed[train], observed[test]
        u_train = out_of_fold(xt, yo_t, split).astype(np.float32).astype(float)
        base = panel(xt, yo_t, xe, *((x_large[train], x_large[test]) if x_large is not None else (None, None)))
        u_test = base["M3"]
        for ri, ref in enumerate(CONFIG_REFERENCES[dataset]):
            y = refs[ref]
            probs = dict(base, M7=logistic(xt, y[train], xe, 1.))
            q = calibrated_detector(xt, yo_t, y[train], pilot, u_train, xe, yo_e, u_test, split)
            extra = {}
            for size in pilot_sizes:
                if size < pilot.sum():
                    sub = np.zeros(len(train), bool)
                    sub[order[:size]] = True
                    extra[size] = calibrated_detector(xt, yo_t, y[train], sub, u_train, xe, yo_e, u_test, split)
            name = config_name(dataset, ref)
            out[name] = dict(observed=yo_e, reference=y[test], probs=probs, posterior_q=q,
                             self_confidence=np.where(yo_e == 1, 1 - u_test, u_test),
                             mask_labels=mask_labels(yo_e, y[test]), seed_key=(split, DATASET_INDEX[dataset], ri),
                             train_prevalence=yo_t.mean(0), pilot_posteriors=extra, u_train=u_train)
            log(f"{name} split {split}")
    return out


def build_llm(pilot_sizes=(), log=print):
    x, observed, reference = load_llm()
    n, n_labels = reference.shape
    folds = llm_folds(n)
    probs, q, sc = {}, np.zeros((n, n_labels)), np.zeros((n, n_labels))
    extra = {s: np.zeros((n, n_labels)) for s in pilot_sizes}
    prevalence, fold_id = [], np.zeros(n, int)
    for k, f in enumerate(folds):
        train, test, pilot = f["train"], f["test"], f["pilot"]
        xt, xe, yo_t, yo_e = x[train], x[test], observed[train], observed[test]
        u_train = out_of_fold(xt, yo_t, k + 1)
        p = panel(xt, yo_t, xe)
        p["M7"] = logistic(xt, reference[train], xe, 1.)
        for m, v in p.items():
            probs.setdefault(m, np.zeros((n, n_labels)))[test] = v
        q[test] = calibrated_detector(xt, yo_t, reference[train], pilot, u_train, xe, yo_e, p["M3"], k + 1)
        order = np.random.default_rng([4805, k]).permutation(len(train))
        for size in pilot_sizes:
            sub = np.zeros(len(train), bool)
            sub[order[:size]] = True
            extra[size][test] = calibrated_detector(xt, yo_t, reference[train], sub, u_train, xe, yo_e, p["M3"], k + 1)
        sc[test] = np.where(yo_e == 1, 1 - p["M3"], p["M3"])
        prevalence.append(yo_t.mean(0))
        fold_id[test] = k
        log(f"llm_half fold {k + 1}")
    return dict(observed=observed, reference=reference, probs=probs, posterior_q=q, self_confidence=sc,
                mask_labels=mask_labels(observed, reference), seed_key=(9, 9, 9), train_prevalence=np.array(prevalence),
                fold=fold_id, pilot_posteriors=extra)

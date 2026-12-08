import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.build import build_llm, build_split
from flagged_review.core import DATA, TEST_SETS

PILOT_SIZES = (200, 500, 825, 1000)


def save(name, split, t, out_dir, pilot_dir):
    arrays = dict(observed=t["observed"].astype(np.int8), reference=t["reference"].astype(np.int8), posterior_q=t["posterior_q"],
                  self_confidence=t["self_confidence"], mask_labels=t["mask_labels"], seed_key=np.array(t["seed_key"]),
                  train_prevalence=t["train_prevalence"], **{f"prob_{m}": v for m, v in t["probs"].items()})
    if "fold" in t:
        arrays["fold"] = t["fold"]
    np.savez_compressed(out_dir / f"{name}_split{split}.npz", **arrays)
    for size, q in t["pilot_posteriors"].items():
        np.savez_compressed(pilot_dir / f"{name}_split{split}_pilot{size}.npz", posterior_q=q)


def compare(name, split, out_dir):
    ref = TEST_SETS / f"{name}_split{split}.npz"
    if not ref.exists():
        return
    a, b = np.load(out_dir / f"{name}_split{split}.npz"), np.load(ref)
    diffs = {k: float(np.max(np.abs(a[k].astype(float) - b[k].astype(float)))) for k in b.files if k in a.files}
    worst = max(diffs.items(), key=lambda kv: kv[1])
    print(f"{name} split {split}: max |difference| against {ref.name}: {worst[1]:.2e} ({worst[0]})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--datasets", nargs="+", default=["goemotions", "mhs", "coco", "llm"])
    parser.add_argument("--output", default=str(DATA / "test_sets_rebuilt"))
    args = parser.parse_args()
    out_dir = Path(args.output)
    pilot_dir = DATA / "pilot_posteriors"
    out_dir.mkdir(parents=True, exist_ok=True)
    pilot_dir.mkdir(parents=True, exist_ok=True)
    real = tuple(d for d in args.datasets if d != "llm")
    for split in args.splits:
        if real:
            for name, t in build_split(split, PILOT_SIZES, real).items():
                save(name, split, t, out_dir, pilot_dir)
                compare(name, split, out_dir)
    if "llm" in args.datasets:
        t = build_llm((200,))
        save("llm_half", 0, t, out_dir, pilot_dir)
        compare("llm_half", 0, out_dir)


if __name__ == "__main__":
    main()

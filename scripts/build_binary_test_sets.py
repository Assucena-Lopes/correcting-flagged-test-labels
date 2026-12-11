import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.binary import build_binary
from flagged_review.core import BINARY_TEST_SETS, DATA


def compare(name, split, out_dir):
    ref = BINARY_TEST_SETS / f"{name}_split{split}.npz"
    if not ref.exists():
        return
    a, b = np.load(out_dir / f"{name}_split{split}.npz"), np.load(ref)
    diffs = {k: float(np.max(np.abs(a[k].astype(float) - b[k].astype(float)))) for k in b.files if k in a.files}
    worst = max(diffs.items(), key=lambda kv: kv[1])
    print(f"{name} split {split}: max |difference| against {ref.name}: {worst[1]:.2e} ({worst[0]})", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--datasets", nargs="+", default=["mhs", "wiki"], choices=["mhs", "wiki"])
    parser.add_argument("--output", default=str(DATA / "binary_test_sets_rebuilt"))
    args = parser.parse_args()
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        for name, t in build_binary(split, args.datasets).items():
            np.savez_compressed(out_dir / f"{name}_split{split}.npz", observed=t["observed"].astype(np.int8),
                                reference=t["reference"].astype(np.int8), posterior_q=t["posterior_q"], self_confidence=t["self_confidence"],
                                mask_labels=t["mask_labels"], seed_key=np.array(t["seed_key"]), train_prevalence=t["train_prevalence"],
                                **{f"prob_{m}": v for m, v in t["probs"].items()})
            compare(name, split, out_dir)


if __name__ == "__main__":
    main()

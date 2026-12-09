import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import OUTPUTS, correctness, design, load_test_set


def main():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in (1, 2, 3):
        test = load_test_set("mhs_all", split)
        c = correctness(test, "all")
        n, l = c["n"], c["l"]
        N = n * l
        d3 = (c["h"] - c["hq"])[..., 0]
        d1 = (c["h"] - c["g"])[..., 0]
        gw = np.sqrt(c["zz"] * (1 - c["zz"]))
        pi = design(gw, .05)
        contribution = (1 - pi) / pi * d3 ** 2
        rare = c["yr"].sum(0) < 10
        z = c["zz"]
        degenerate = np.flatnonzero(((z < 1e-6) | (z > 1 - 1e-6)).all(0))
        top = int(np.argmax(contribution.sum(0)))
        keep = ~rare
        b = .05
        rows.append(dict(
            split=split,
            rare_labels=" ".join(map(str, np.flatnonzero(rare))),
            share_rare=float(contribution[:, rare].sum() / contribution.sum()),
            top_label=top,
            share_top_label=float(contribution[:, top].sum() / contribution.sum()),
            top_label_wrong_pairs=int((np.abs(z[:, top] - c["yr"][:, top]) > .5).sum()),
            top_label_pairs=n,
            top_label_errors=int((c["yo"][:, top] != c["yr"][:, top]).sum()),
            top_label_pi_min=float(pi[:, top].min()), top_label_pi_max=float(pi[:, top].max()),
            degenerate_labels=" ".join(map(str, degenerate)),
            guided_over_uniform_posterior_without_rare=float(np.sqrt(contribution[:, keep].sum() / ((1 - b) / b * (d3[:, keep] ** 2).sum()))),
            guided_over_uniform_without_rare=float(np.sqrt(contribution[:, keep].sum() / ((1 - b) / b * (d1[:, keep] ** 2).sum()))),
        ))
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUTS / "mhs_all_rare_labels.csv", index=False)
    print(out.T.to_string())


if __name__ == "__main__":
    main()

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import OUTPUTS, REVIEW_BUDGETS

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
TEXT_WIDTH_PT, FONT = 372.0, 8
PANELS = (("goemotions_half", "GoEmotions half"), ("mhs_any", "MHS any"), ("mhs_all", "MHS all"),
          ("coco_captions", "COCO captions"), ("coco_instances", "COCO instances"), ("llm_half", "LLM (Qwen3-8B)"))
plt.rcParams.update({"font.size": FONT, "font.family": "serif", "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": .6, "pdf.fonttype": 42,
                     "xtick.labelsize": FONT, "ytick.labelsize": FONT, "axes.labelsize": FONT, "axes.titlesize": FONT,
                     "legend.fontsize": FONT})


def curves():
    s = pd.read_csv(OUTPUTS / "selective_review.csv.gz")
    s = s[(s.rule == "threshold_0.5") & (s.population == "all")]
    per_order = s.groupby(["config", "detector", "repetition", "split", "budget"]).deviation.mean().reset_index()
    return per_order.groupby(["config", "detector", "budget"]).deviation.mean().mul(100)


def guided_sd():
    r = pd.read_csv(OUTPUTS / "exact_risk.csv.gz")
    r = r[(r.population == "all") & (r.procedure == "guided_draw")]
    return r.groupby(["config", "budget"]).rmse_pp.mean()


def marker(color, shape, size=3.6, dashed=False):
    return dict(color=color, lw=1.0, marker=shape, ms=size, mec="white", mew=.4, ls=(0, (3, 1.6)) if dashed else "-")


def figure(full):
    dev = curves()
    sd = guided_sd()
    x = np.arange(len(REVIEW_BUDGETS))
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_PT / 72, 3.55), sharex=True, sharey=True)
    for k, (ax, (config, title)) in enumerate(zip(axes.ravel(), PANELS)):
        ax.axhline(0, color=MUTED, lw=.6, zorder=1)
        if full:
            band = sd.loc[config].reindex(REVIEW_BUDGETS[1:]).values
            ax.fill_between(x[1:], -band, band, color=BLUE, alpha=.14, lw=0, zorder=2)
        ax.plot(x, dev.loc[config, "random"].reindex(REVIEW_BUDGETS), zorder=3, **marker(AQUA, "^"))
        if full:
            ax.plot(x, dev.loc[config, "calibrated_detector"].reindex(REVIEW_BUDGETS), zorder=4, **marker(ORANGE, "s", 3.3, True))
        ax.plot(x, dev.loc[config, "self_confidence"].reindex(REVIEW_BUDGETS), zorder=5, **marker(ORANGE, "o"))
        if full:
            ax.plot(x[1:], np.zeros(len(REVIEW_BUDGETS) - 1), zorder=6, **marker(BLUE, "D", 3.1))
        ax.set_title(title, fontsize=FONT, color=INK, pad=3)
        ax.set_xticks(x)
        ax.set_xticklabels(["0", "1", "2", "5", "10", "20"])
        ax.set_xlim(-.3, len(REVIEW_BUDGETS) - .7)
        ax.yaxis.grid(True, color=GRID, lw=.4, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2, width=.5)
        if k >= 3:
            ax.set_xlabel("pairs reviewed (%)")
        if k % 3 == 0:
            ax.set_ylabel("accuracy deviation\n(points)")
    axes[0, 0].set_ylim(-3.3, 5.3)
    axes[0, 0].set_yticks([-2, 0, 2, 4])
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{'+' if v > 0 else ('−' if v < 0 else '')}{abs(int(v))}"))
    handles = [Line2D([], [], **marker(ORANGE, "o"))]
    labels = ["most suspicious (self-confidence)"]
    if full:
        handles.append(Line2D([], [], **marker(ORANGE, "s", 3.3, True)))
        labels.append("most suspicious (calibrated detector)")
    handles.append(Line2D([], [], **marker(AQUA, "^")))
    labels.append("random review")
    if full:
        handles.append((Patch(color=BLUE, alpha=.14, lw=0), Line2D([], [], **marker(BLUE, "D", 3.1))))
        labels.append("guided draw (± 1 exact sd)")
    fig.legend(handles=handles, labels=labels, loc="upper center", ncol=2, frameon=False, fontsize=FONT, handlelength=2.4,
               labelcolor=INK, bbox_to_anchor=(.5, 1.0), columnspacing=1.6, handletextpad=.5)
    fig.tight_layout(pad=.3, w_pad=.6, h_pad=.6, rect=(0, 0, 1, .86 if full else .93))
    return fig, dev, sd


def main():
    out = OUTPUTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    for full, name in ((False, "figure1"), (True, "figure2")):
        fig, dev, sd = figure(full)
        fig.savefig(out / f"{name}.pdf")
        fig.savefig(out / f"{name}.png", dpi=220)
        plt.close(fig)
    rows = dev.unstack("budget").reset_index()
    rows.to_csv(out / "figure1_figure2_curves.csv", index=False)
    sd.unstack("budget").reset_index().to_csv(out / "figure2_guided_draw_sd.csv", index=False)


if __name__ == "__main__":
    main()

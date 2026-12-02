"""
make_figures.py  --  the paper's four figures

*** RUNS IN ibl_env ***

    python make_figures.py --prior results_region_v2.csv \
                           --control positive_control_region.csv \
                           --out figures/

Writes each figure as PDF (vector, for submission) and PNG (300 dpi, for
drafts and slides).

DESIGN CHOICES, AND WHY
  Colours are the Okabe-Ito set, designed for colour-vision deficiency and
  standard in journals.  Checked with a palette validator: worst adjacent
  pair separates by dE 18.0 under protanopia, 18.7 under normal vision.
  No figure relies on colour alone -- every series is also direct-labelled
  or hatched.

  Sizes follow journal column widths: 89 mm single column, 183 mm double.
  Sans-serif, 7-8 pt, no top/right spines, no heavy gridlines, no dual
  axes anywhere.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Okabe-Ito, validated: vermillion / blue / bluish-green
C_NAIVE, C_SHIFT, C_PSEUDO = "#D55E00", "#0072B2", "#009E73"
C_REAL = "#000000"
INK, MUTED, GRID = "#1a1a1a", "#595959", "#d9d9d9"
MM = 1 / 25.4

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 7.5, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False, "axes.labelcolor": INK,
    "text.color": INK,
})

NULLS = [("naive_permutation", "Naive\npermutation", C_NAIVE),
         ("circular_shift", "Circular\nshift", C_SHIFT),
         ("pseudosession", "Pseudosession", C_PSEUDO)]
A = 0.05


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


# ----------------------------------------------------------------------
def fig1_detection(pr, out):
    """THE MAIN RESULT. Detection rate by null model and fold scheme."""
    n = len(pr)
    fig, ax = plt.subplots(figsize=(89 * MM, 62 * MM))
    x = np.arange(3)
    w = 0.36

    cont = [100 * (pr[f"p_{k}_contiguous"] <= A).mean() for k, _, _ in NULLS]
    shuf = [100 * (pr[f"p_{k}_shuffled"] <= A).mean() for k, _, _ in NULLS]
    cols = [c for _, _, c in NULLS]

    ax.axhline(5, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(0.5, 5.8, "", ha="center", va="bottom",
            fontsize=6.5, color=MUTED)

    for i, c in enumerate(cols):
        ax.bar(x[i] - w / 2, cont[i], w, color=c, edgecolor="white",
               linewidth=0.8, zorder=2)
        ax.bar(x[i] + w / 2, shuf[i], w, color=c, edgecolor="white",
               linewidth=0.8, hatch="////", alpha=0.95, zorder=2)
        ax.text(x[i] - w / 2, cont[i] + 1.6, f"{cont[i]:.1f}", ha="center",
                fontsize=6.8, color=INK)
        ax.text(x[i] + w / 2, shuf[i] + 1.6, f"{shuf[i]:.1f}", ha="center",
                fontsize=6.8, color=INK, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab, _ in NULLS])
    ax.set_ylabel("Region-sessions significant (%)")
    ax.set_ylim(0, 85)
    ax.set_yticks([0, 20, 40, 60, 80])

    h = [plt.Rectangle((0, 0), 1, 1, fc=MUTED, ec="white"),
         plt.Rectangle((0, 0), 1, 1, fc=MUTED, ec="white", hatch="////")]
    ax.legend(h, ["Time-respecting folds", "Interleaved folds"],
              loc="upper right", bbox_to_anchor=(1.0, 1.0), handlelength=1.3)
    ax.set_title(f"The null model decides whether interleaving matters  "
                 f"(n = {n})", loc="left", pad=8, fontsize=8)
    save(fig, out, "fig1_detection_rates")


def fig2_inflation(pr, out):
    """Paired change in R2 per region.

    A scatter of the two schemes against each other would waste most of
    its area: R2 under time-respecting folds reaches -12.7 while under
    interleaved folds it never falls below -0.11.  The paired difference
    is what the figure is about, so plot that directly.
    """
    fig, ax = plt.subplots(figsize=(89 * MM, 60 * MM))
    d = pr.r2_shuffled - pr.r2_contiguous
    above = int((d > 0).sum())
    hi = 0.9
    n_over = int((d > hi).sum())
    bins = np.linspace(-0.05, hi, 39)

    ax.hist(d.clip(None, hi), bins=bins, color=C_PSEUDO, edgecolor="white",
            linewidth=0.5, zorder=2)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=3)
    ax.axvline(d.median(), color=INK, lw=1.2, ls=(0, (3, 2)), zorder=4)
    ax.text(d.median() + 0.015, ax.get_ylim()[1] * 0.93,
            f"median\n+{d.median():.3f}", fontsize=6.8, color=INK, va="top")
    ax.set_xlabel("Increase in $R^2$ under interleaved folds")
    ax.set_ylabel("Region-sessions")
    ax.set_xlim(-0.06, hi + 0.02)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.text(0.86, 0.97, f"{above} of {len(pr)}\nregion-sessions increased",
            transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
            color=INK)
    if n_over:
        ax.annotate(f"{n_over} region-sessions\nexceed {hi:+.1f}", xy=(hi - 0.015, n_over),
                    xytext=(hi - 0.20, n_over - 3.5), fontsize=6.2,
                    color=MUTED, ha="right", va="top",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5))
    ax.set_title("Interleaving inflates raw scores", loc="left", pad=8,
                 fontsize=8)
    save(fig, out, "fig2_inflation")


def fig3_mechanism(pr, out):
    """THE MECHANISM. How much of the real inflation each surrogate reproduces."""
    fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 66 * MM))
    d_real = (pr.r2_shuffled - pr.r2_contiguous).median()

    gains, pcts, ratios = [], [], []
    s = pr.drop_duplicates("pid")
    real_mb = s.median_block.median()
    for key, _, _ in NULLS:
        g = (pr[f"nullmean_{key}_shuffled"] - pr[f"nullmean_{key}_contiguous"]).median()
        gains.append(g); pcts.append(100 * g / d_real)
    for col in ("surromb_naive", "surromb_shift", "surromb_pseudo"):
        ratios.append(s[col].median() / real_mb)

    # ---- A: gain, against the real labels' gain ----
    ax = axes[0]
    y = np.arange(3)[::-1]
    ax.axvline(d_real, color=C_REAL, lw=1.0, zorder=1)
    ax.text(d_real + 0.007, 2.0, f"real labels\n+{d_real:.3f}", ha="left",
            va="center", fontsize=6.8, color=C_REAL)
    for i, (key, lab, c) in enumerate(NULLS):
        ax.barh(y[i], gains[i], 0.5, color=c, edgecolor="white", linewidth=0.8)
        ax.text(gains[i] + 0.006, y[i], (f"+{gains[i]:.4f}  (<1%)" if pcts[i] < 1 else f"+{gains[i]:.3f}  ({pcts[i]:.0f}%)"),
                va="center", fontsize=6.8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([lab.replace("\n", " ") for _, lab, _ in NULLS])
    ax.set_xlabel("Median gain in $R^2$ from interleaving")
    ax.set_xlim(0, 0.30)
    ax.set_title("a   Who gains from interleaving", loc="left", pad=8,
                 fontsize=8)

    # ---- B: dose-response ----
    ax = axes[1]
    ax.axhline(100, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.text(-0.04, 103, "complete cancellation", ha="left", va="bottom",
            fontsize=6.5, color=MUTED)
    ax.plot(ratios, pcts, color=GRID, lw=0.8, zorder=2)
    # the two structure-preserving points nearly coincide, so their labels
    # go to opposite sides rather than both above
    place = [(0, -15, "center"), (-10, -4, "right"), (10, 4, "left")]
    for i, (key, lab, c) in enumerate(NULLS):
        ax.scatter(ratios[i], pcts[i], s=70, color=c, edgecolor="white",
                   linewidth=1.0, zorder=3)
        dx, dy, ha = place[i]
        ax.annotate(lab.replace("\n", " "), (ratios[i], pcts[i]),
                    textcoords="offset points", xytext=(dx, dy),
                    ha=ha, fontsize=7, color=INK)
    ax.set_xlabel("Surrogate block length ÷ real block length")
    ax.set_ylabel("% of the real inflation reproduced")
    ax.set_xlim(-0.10, 1.45); ax.set_ylim(-22, 132)
    ax.set_title("b   Cancellation tracks retained structure", loc="left",
                 pad=8, fontsize=8)
    fig.subplots_adjust(wspace=0.30)
    save(fig, out, "fig3_mechanism")


def fig4_control(pr, pc, out):
    """THE CONTROL. The pipeline works; and inflation needs an autocorrelated target."""
    fig, axes = plt.subplots(1, 2, figsize=(183 * MM, 66 * MM))
    j = pr.merge(pc, on=["pid", "region"], suffixes=("_prior", "_stim"))

    # ---- A: stimulus vs prior detection ----
    ax = axes[0]
    x = np.arange(2); w = 0.36
    stim = [100 * (pc[f"p_{s}"] <= A).mean() for s in ("contiguous", "shuffled")]
    prior = [100 * (pr[f"p_pseudosession_{s}"] <= A).mean()
             for s in ("contiguous", "shuffled")]
    ax.axhline(5, color=MUTED, lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.bar(x - w / 2, stim, w, color=C_SHIFT, edgecolor="white", linewidth=0.8,
           label="Stimulus (positive control)", zorder=2)
    ax.bar(x + w / 2, prior, w, color=C_PSEUDO, edgecolor="white", linewidth=0.8,
           label="Prior (pseudosession null)", zorder=2)
    for i in range(2):
        ax.text(x[i] - w / 2, stim[i] + 1.5, f"{stim[i]:.1f}", ha="center",
                fontsize=6.8)
        ax.text(x[i] + w / 2, prior[i] + 1.5, f"{prior[i]:.1f}", ha="center",
                fontsize=6.8)
    ax.set_xticks(x); ax.set_xticklabels(["Time-respecting", "Interleaved"])
    ax.set_ylabel("Region-sessions detected (%)")
    ax.set_ylim(0, 78)
    ax.legend(loc="upper left", handlelength=1.3, bbox_to_anchor=(0.0, 1.0))
    ax.set_title("a   Stimulus vs prior detection", loc="left", pad=8,
                 fontsize=8)

    # ---- B: inflation by target autocorrelation ----
    ax = axes[1]
    dp = j.r2_shuffled_prior - j.r2_contiguous_prior
    ds = j.r2_shuffled_stim - j.r2_contiguous_stim
    parts = ax.violinplot([ds.clip(-0.3, 0.8), dp.clip(-0.3, 0.8)],
                          positions=[0, 1], widths=0.7, showextrema=False,
                          showmedians=False)
    for b, c in zip(parts["bodies"], [C_SHIFT, C_PSEUDO]):
        b.set_facecolor(c); b.set_edgecolor("white"); b.set_alpha(0.8)
    for i, (d, c) in enumerate(((ds, C_SHIFT), (dp, C_PSEUDO))):
        ax.plot([i - 0.17, i + 0.17], [d.median()] * 2, color=INK, lw=1.4,
                zorder=3, solid_capstyle="butt")
        ax.text(i + 0.23, d.median(), f"+{d.median():.3f}", va="center",
                fontsize=6.8, color=INK)
    ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Stimulus\n(weakly autocorrelated)",
                        "Prior\n(blocks of 20–100 trials)"])
    ax.set_ylabel("Gain in $R^2$ from interleaving")
    ax.text(0.5, 0.97, f"7.3× more inflation\nWilcoxon $p$ = 3 × 10$^{{-27}}$",
            transform=ax.transAxes, ha="center", va="top", fontsize=7)
    ax.set_title("b   Inflation is larger for the prior", loc="left", pad=8,
                 fontsize=8)
    fig.subplots_adjust(wspace=0.28)
    save(fig, out, "fig4_control")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", default="results/results_region_v2.csv")
    ap.add_argument("--control", default="results/positive_control_region.csv")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()

    pr = pd.read_csv(a.prior)
    pc = pd.read_csv(a.control)
    out = Path(a.out)
    print(f"prior {len(pr)} rows, control {len(pc)} rows -> {out}")
    fig1_detection(pr, out)
    fig2_inflation(pr, out)
    fig3_mechanism(pr, out)
    fig4_control(pr, pc, out)
    print("done")


if __name__ == "__main__":
    main()

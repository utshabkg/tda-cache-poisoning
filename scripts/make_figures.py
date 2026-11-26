"""Make the report figures from results/ (vector PDFs in figures/).

Usage: python scripts/make_figures.py [bound ablations defense examples]
"""
import glob
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tdap.common import CD_DATASETS, FIGURES, RESULTS, SHORT, tda_config  # noqa: E402

# reference palette, light mode: first three categorical slots plus grays
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, MUTED = "#191919", "#666666", "#e5e5e5", "#b3b3b3"
COL_W, FULL_W = 3.25, 6.875          # CVPR column and text widths (inches)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Nimbus Roman", "Times New Roman", "STIXGeneral"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
METHOD_LABEL = {"untargeted": "untargeted PGD", "targeted": r"targeted ($\lambda$=0)",
                "collide": "collide", "collide+evict": "collide + evict"}


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", FIGURES / f"{name}.pdf")


def load(exp, kind="runs", bb="vit_b16", datasets=CD_DATASETS):
    dfs = []
    for ds in datasets:
        for f in sorted(glob.glob(str(RESULTS / exp / f"{kind}_{bb}_{ds}.csv")) +
                        glob.glob(str(RESULTS / exp / f"{kind}_{bb}_{ds}_p*.csv"))):
            d = pd.read_csv(f)
            d["dataset"] = ds
            dfs.append(d)
    return pd.concat(dfs, ignore_index=True) if dfs else None


def fig_bound(bb="vit_b16"):
    """Clean gap g vs net push (change of t's vote minus change of s's vote), both / alpha."""
    b = load("main", "bound", bb)
    alpha = {ds: tda_config(ds)["positive"]["alpha"] for ds in CD_DATASETS}
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.75), sharey=True)
    for ax, method, cap in zip(axes, ["collide", "collide+evict"], [3, 6]):
        d = b[(b.method == method) & (b.clean_pred != b.t)].copy()
        a = d["dataset"].map(alpha)
        x, y = d.g / a, (d.d_t - d.d_s) / a
        keep = d.flipped.astype(bool)
        ax.scatter(x[~keep], y[~keep], s=2, c=MUTED, lw=0, rasterized=True, label="not flipped")
        ax.scatter(x[keep], y[keep], s=3, c=ORANGE, lw=0, rasterized=True, label="flipped to $t$")
        lim = (-0.2, 7.5)
        ax.plot([0, lim[1]], [0, lim[1]], color=INK2, lw=0.8, ls="--")
        ax.axhline(cap, color=INK, lw=0.8)
        ax.text(11.8, cap + 0.12, rf"bound ${cap}\alpha$", ha="right", va="bottom", fontsize=6.5, color=INK)
        ax.text(5.4, 4.6, "$y=g$", ha="left", va="top", fontsize=6.5, color=INK2)
        ax.set_xlim(-0.2, 12)
        ax.set_ylim(lim)
        ax.set_title(METHOD_LABEL[method])
        ax.set_xlabel(r"clean gap $g/\alpha$")
        n_flip, n = int(keep.sum()), len(d)
        below = int((keep & (y <= x)).sum())
        print(f"[bound] {method}: {n} images, {n_flip} flipped, flipped below diagonal: {below}, "
              f"max y/alpha {y.max():.2f}")
    axes[0].set_ylabel(r"net push $(\Delta_t-\Delta_s)/\alpha$")
    axes[0].legend(loc="upper right", markerscale=3, handletextpad=0.2, borderaxespad=0.1)
    fig.tight_layout(w_pad=0.6)
    save(fig, f"bound_{bb}")


FIGS = {"bound": fig_bound}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()

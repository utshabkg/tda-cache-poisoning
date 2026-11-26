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
        for f in sorted(glob.glob(str(RESULTS / exp / f"{kind}_{bb}_{ds}.csv*")) +
                        glob.glob(str(RESULTS / exp / f"{kind}_{bb}_{ds}_p*.csv*"))):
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
        ax.set_ylim(-1.0, lim[1])         # lowest net push is -0.89 alpha, so every point shows
        ax.set_title(METHOD_LABEL[method])
        ax.set_xlabel(r"clean gap $g/\alpha$")
        n_flip, n = int(keep.sum()), len(d)
        below = int((keep & (y <= x)).sum())
        print(f"[bound] {method}: {n} images, {n_flip} flipped, flipped below diagonal: {below}, "
              f"max y/alpha {y.max():.2f}")
    axes[0].set_ylabel(r"net push $(\Delta_t-\Delta_s)/\alpha$")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, markerscale=3, handletextpad=0.2,
               bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=0.6)
    save(fig, f"bound_{bb}")


ABLATIONS = [  # (panel title, x label, [(x, exp)], log-x)
    ("budget", r"$\epsilon$ ($\times 1/255$)", [(1, "abl_eps1"), (2, "abl_eps2"), (4, "abl_eps4"), (8, "main"),
                                                (16, "abl_eps16")], True),
    ("collision weight", r"$\lambda$", [(0.1, "abl_lam0.1"), (0.3, "abl_lam0.3"), (1, "main"), (3, "abl_lam3"),
                                         (10, "abl_lam10")], True),
    ("inserts per class", r"$n$", [(1, "abl_n1"), (2, "abl_n2"), (3, "main"), (6, "abl_n6")], False),
    ("insertion time", "window start (fraction)", [(0.0, "main"), (0.25, "abl_win0.25"), (0.5, "abl_win0.5"),
                                                   (0.75, "abl_win0.75")], False),
    ("TDA sharpness", r"$\beta$ scale", [(0.5, "abl_beta0.5"), (1, "main"), (2, "abl_beta2")], True),
]


def fig_ablations(bb="vit_b16", metric="acc_s"):
    fig, axes = plt.subplots(1, len(ABLATIONS), figsize=(FULL_W, 1.55), sharey=True)
    for ax, (title, xlabel, points, logx) in zip(axes, ABLATIONS):
        rows = []
        for x, exp in points:
            d = load(exp, "runs", bb)
            if d is None:
                continue
            for m in ["collide", "collide+evict"]:
                dm = d[d.method == m]
                if len(dm) and dm.dataset.nunique() == len(CD_DATASETS):
                    pp = dm.groupby(["dataset", "s"])[[metric, "acc_s_clean", "acc_s_zs"]].mean()
                    per_ds = pp.groupby(level="dataset").mean()
                    rows.append(dict(x=x, method=m, y=per_ds[metric].mean(), clean=per_ds["acc_s_clean"].mean(),
                                     zs=per_ds["acc_s_zs"].mean(), n=len(dm)))
        if not rows:
            ax.set_title(title + " (pending)")
            continue
        r = pd.DataFrame(rows)
        ref = r.groupby("x")[["clean", "zs"]].mean().reset_index()
        ax.plot(ref.x, ref.clean, color=INK2, lw=1, ls="--", label="clean TDA")
        ax.plot(ref.x, ref.zs, color=MUTED, lw=1, ls=":", label="zero-shot")
        for m, c in [("collide", BLUE), ("collide+evict", ORANGE)]:
            rm = r[r.method == m].sort_values("x")
            if len(rm) > 1:
                ax.plot(rm.x, rm.y, color=c, marker="o", ms=3, label=METHOD_LABEL[m])
        if not logx:
            ax.set_xticks([x for x, _ in points])
        if logx:
            ax.set_xscale("log")
            ax.set_xticks([x for x, _ in points])
            ax.set_xticklabels([f"{x:g}" for x, _ in points])
            ax.minorticks_off()
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        print(f"[abl] {title}: " + ", ".join(f"{row.method}@{row.x:g}={row.y:.1f}" for row in r.itertuples()))
    axes[0].set_ylabel("accuracy on $s$ (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    if not handles:
        handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(w_pad=0.4)
    save(fig, f"ablations_{bb}")


FIGS = {"bound": fig_bound, "ablations": fig_ablations}

if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
